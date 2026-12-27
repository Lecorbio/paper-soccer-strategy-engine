"""Fit signed integer sparse sums for a mirror-tied Relay network."""

import argparse
import ctypes
import hashlib
import json
import os
import time
from pathlib import Path

os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from export import bundle as compose
from export import pack as encode
from export import parameters

F = 6301
B = 16
flip = np.zeros(F, dtype="i4")
ops = None


def ptr(a):
    assert a.flags.c_contiguous
    return ctypes.c_void_p(a.ctypes.data)


def read(h, file):
    w = np.fromfile(file, dtype="<f")
    if len(w) != h * (F + 2 * B) + B or not np.isfinite(w).all():
        raise ValueError("Invalid tied-network checkpoint")
    return (
        w[: F * h].reshape(F, h),
        w[F * h : F * h + 2 * h * B].reshape(h, 2 * B),
        w[F * h + 2 * h * B : F * h + 2 * h * B + B],
    )


def vector(w, u, z):
    return np.concatenate([w.ravel(), u.ravel(), z, np.zeros(B)]).astype("f")


def pre(idx, w):
    w = np.ascontiguousarray(w, dtype=np.float32)
    h = w.shape[1]
    a = np.empty((idx.size // 106 + 2, h), dtype="f")
    n = ops.pre(ptr(a), ptr(idx), idx.size, ptr(w), h)
    assert n > 0
    return a[:n]


def forward(idx, w, u, z, jac=False):
    a = pre(idx, w)
    b = pre(idx, w[flip])
    x = np.where(a < 0, 0.01 * a, a * a)
    y = np.where(b < 0, 0.01 * b, b * b)
    left, right = u[:, :B], u[:, B:]
    p = x @ left + y @ right
    q = y @ left + x @ right
    out = np.tanh(
        0.5 * (np.where(p < 0, 0.01 * p, p) + np.where(q < 0, 0.01 * q, q)) @ z
    )
    if jac:
        dp = np.where(p < 0, 0.005 * z, 0.5 * z) * (1 - out[:, None] ** 2)
        dq = np.where(q < 0, 0.005 * z, 0.5 * z) * (1 - out[:, None] ** 2)
        da = (dp @ left.T + dq @ right.T) * np.where(a < 0, 0.01, 2 * a)
        db = (dp @ right.T + dq @ left.T) * np.where(b < 0, 0.01, 2 * b)
        derivatives = np.zeros((len(a), 4, a.shape[1]), dtype="f")
        derivatives[:, 0, :] = da
        derivatives[:, 1, :] = db
        derivatives[:, 2, :] = da + db
        return out, derivatives.reshape(-1, a.shape[1])
    return out


def subset(path, num):
    x = np.memmap(path, mode="r", dtype="<u2")
    k = 0
    for _ in range(num):
        if k >= len(x):
            break
        n = int(x[k])
        if n < 105 or n > 421 or k + n + 1 > len(x):
            raise ValueError("Malformed feature list")
        k += n + 1
    if k == 0 or k >= 2**31 or ops.valid(ptr(x), k) <= 0:
        raise ValueError("Invalid or oversized feature index")
    return np.array(x[:k])


def metrics(pred, truth):
    e = np.abs(pred - truth)
    return (
        f"mse {np.mean(e**2):.8f} mae {np.mean(e):.5f} "
        f"tail {np.quantile(e, 0.99):.4f} sign {np.mean(pred * truth < 0):.4f}"
    )


class Fit:
    def __init__(self, h, checkpoint, path, maxrows, sources, params):
        self.sources = sources
        self.params = params
        self.h = h
        self.w, self.u, self.z = read(h, checkpoint)
        self.path = path = Path(path)
        self.val = subset(path / "val.idx", 42000)
        self.truth = forward(self.val, self.w, self.u, self.z)
        self.counts = np.fromfile(path / "counts", dtype="u8")
        if len(self.counts) != F or not np.array_equal(
            self.counts > 0, self.counts[flip] > 0
        ):
            raise ValueError("Expected a feature census with both orientations")
        self.active = ids = np.flatnonzero(self.counts)
        self.n = len(ids)
        idx = self.idx = subset(path / "cal.idx", maxrows)
        self.map = m = -np.ones(F, dtype="i2")
        m[ids] = np.arange(self.n)
        self.offsets = np.empty(self.n + 1, dtype="i4")
        self.entries = np.empty(len(self.idx) * 2, dtype="i4")
        rows = ops.column(
            ptr(idx),
            len(idx),
            ptr(m),
            self.n,
            ptr(self.offsets),
            ptr(self.entries),
            ptr(flip),
        )
        raw = np.zeros((self.n, self.n), dtype="f")
        x = np.zeros((2048, len(ids)), dtype="f")
        tmp = idx
        while len(tmp):
            x.fill(0)
            k = ops.dense(ptr(x), ptr(tmp), tmp.size, len(x), len(ids), ptr(m))
            tmp = tmp[k:]
            raw += x.T @ x
        # X and reflected X share one matrix of weights.
        mirrored = m[flip[ids]]
        self.G = raw + raw[mirrored][:, mirrored]
        del raw, x
        self.y, self.jac = forward(idx, self.w, self.u, self.z, True)
        self.jac = np.ascontiguousarray(self.jac, dtype="f")
        assert len(self.jac) == rows * 4
        self.hm = np.empty((self.n, h, h), dtype="f")
        # Combined channel derivative for each row occurrence. An input seen
        # in both orientations needs their sum in the local Hessian.
        for i in range(self.n):
            block = self.jac[self.entries[self.offsets[i] : self.offsets[i + 1]]]
            self.hm[i] = block.T @ block
        print(
            "calibration",
            len(self.y),
            len(self.truth),
            len(self.active),
            "rms",
            np.round(np.sqrt(np.mean(self.jac**2, axis=0)), 3),
            flush=True,
        )

    def regular(self, c, b=4):
        g = self.G.copy()
        g.flat[:: self.n + 1] += b + c * g.diagonal()
        return g

    def matrix(self, q, unit):
        w = np.zeros_like(self.w)
        w[self.active] = q * self.step / unit
        return w

    def quality(self, q, unit):
        w = self.matrix(q, unit)
        u = np.round(self.u * 4096) / 4096
        z = np.round(self.z * 4096) / 4096
        return forward(self.val, w, u, z)

    def tune(self, q, unit, r=0.005, iters=4, seed=116633):
        rng = np.random.default_rng(seed)
        m = self.matrix(q, unit)
        penalty = self.regular(0.01) * r
        pgrad = np.ascontiguousarray(
            penalty @ ((m[self.active] - self.w[self.active]) * unit), dtype="f"
        )
        u = np.round(self.u * 4096) / 4096
        z = np.round(self.z * 4096) / 4096
        for ep in range(iters):
            if ep % 3 == 0:
                residual = np.ascontiguousarray(
                    (forward(self.idx, m, u, z) - self.y) * unit, dtype="f"
                )
            order = rng.permutation(self.n).astype("i4")
            changed = ops.fineStep(
                ptr(self.offsets),
                ptr(self.entries),
                ptr(self.jac),
                ptr(self.hm),
                ptr(residual),
                ptr(penalty),
                ptr(pgrad),
                ptr(q),
                ptr(self.step),
                ptr(order),
                self.n,
                32,
                self.h,
            )
            m = self.matrix(q, unit)
            if ep == 0 or ep == iters - 1:
                print(
                    "ft",
                    r,
                    ep,
                    changed,
                    metrics(self.quality(q, unit), self.truth),
                    "train",
                    np.mean(residual**2) / unit**2,
                    flush=True,
                )
        return q

    def layout(self, unit, median, alpha=0.4, gamma=0.85, floor=100):
        sens = np.sqrt(np.mean(self.jac**2, axis=0))
        channel = np.clip(
            np.rint(gamma * np.log2(np.median(sens) / np.maximum(sens, 0.001))), -3, 6
        ).astype("i4")
        precision = (
            median * ((self.counts[self.active] + floor) / (2e5 + floor)) ** alpha
        )
        row = np.clip(np.rint(np.log2(unit / precision)), 0, 7).astype("i4")
        self.step = np.ascontiguousarray(
            1 << np.clip(row[:, None] + channel, 0, 9), dtype="i4"
        )
        # Give frequent inputs and channels with larger output derivatives
        # smaller grid steps. Inputs in the reflected branch use the same grid.
        self.exponents = np.zeros(F + self.h, dtype="u1")
        self.exponents[self.active] = row
        self.exponents[F:] = channel + 4
        self.unit, self.median, self.gamma, self.alpha = unit, median, gamma, alpha

    def start(self, unit, reg=0.022, rng=321117, cd=8):
        rng = np.random.default_rng(rng)
        g = self.regular(reg)
        w = self.w[self.active] * unit
        q = np.rint(w / self.step).astype("i4")
        grad = np.ascontiguousarray(g @ (q * self.step - w).astype("f"))
        for j in range(cd):
            order = rng.permutation(self.n).astype("i4")
            changes = ops.matrixStep(
                ptr(grad), ptr(g), self.n, ptr(self.step), ptr(q), ptr(order), self.h
            )
            if not changes:
                break
        return q

    def pack(self, q, unit, key=None):
        flat = vector(self.matrix(q, unit), self.u, self.z)
        model, w = encode(flat, self.h, 32, unit, self.exponents)
        model += "par={" + self.params + "};\n}\n}\n"
        cpp = compose(model, self.sources)
        if key is not None:
            if len(cpp) >= 100000:
                raise ValueError("Source exceeds the competition limit")
            Path(key).parent.mkdir(exist_ok=True, parents=True)
            Path(key + ".cpp").write_text(cpp)
            Path(key + ".hpp").write_text(model)
            w.tofile(key + ".bin")
            self.exponents.tofile(key + ".shifts")
        return len(cpp)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--sources",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Readable engine directory or compatible standalone Relay source",
    )
    parser.add_argument("--params")
    parser.add_argument(
        "--layout",
        nargs=5,
        type=float,
        metavar=("UNIT", "MEDIAN", "ALPHA", "GAMMA", "REG"),
    )
    parser.add_argument("--positions", type=int, default=76000)
    parser.add_argument("--target", type=int, default=97500)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    h = (args.checkpoint.stat().st_size // 4 - 16) // 6333
    if (
        h not in (24, 32, 40, 48, 64)
        or args.checkpoint.stat().st_size != (6333 * h + 16) * 4
    ):
        parser.error("Expected an unpadded tied checkpoint, 6301×H + 32×H + 16 floats")
    if args.positions <= 0 or args.target <= 0:
        parser.error("--positions and --target must be positive")
    if args.layout and (
        not np.isfinite(args.layout).all()
        or args.layout[0] < 1
        or args.layout[1] < 1
        or args.layout[-1] <= 0
    ):
        parser.error("Use positive unit, median and regularization")
    global ops
    ops = ctypes.CDLL(str(args.data.resolve() / "kernels.so"))
    if not hasattr(ops, "mirror_map"):
        parser.error("Use the native kernels built by the matching mirror prepare.py")
    ops.mirror_map(ptr(flip))
    assert np.array_equal(flip[flip], np.arange(F))
    t = time.time()
    fit = Fit(
        h,
        args.checkpoint,
        args.data,
        args.positions,
        args.sources,
        parameters(args.sources, args.params),
    )
    seen = np.abs(fit.w).copy()
    seen[fit.counts == 0] = 0
    bounds = seen[:316].sum(axis=0) + seen[316:].reshape(105, 57, h).max(axis=1).sum(
        axis=0
    )
    cap = max(1, min(1800, int(30800 / max(1e-8, float(bounds.max())))))
    print("bound", bounds.max(), "cap", cap, flush=True)
    best = 99
    plans = [
        (0.45, 0.75, int(cap * 0.88)),
        (0.4, 0.85, cap),
        (0.36, 0.6, int(cap * 0.97)),
    ]
    if args.layout:
        fixed_unit, fixed_median, fixed_alpha, fixed_gamma, fixed_reg = args.layout
        plans = [(fixed_alpha, fixed_gamma, int(fixed_unit))]
    for alpha, gamma, unit in plans[: 1 if args.quick else 3]:
        median = (
            int(fixed_median)
            if args.layout
            else {24: 1400, 32: 940, 40: 405, 48: 265, 64: 126}[h]
        )
        for attempt in range(6):
            fit.layout(unit, median, alpha, gamma)
            try:
                q = fit.start(unit, cd=8)
                size = fit.pack(q, unit)
            except ValueError:
                if args.layout:
                    raise
                unit = max(1, int(unit * 0.91))
                continue
            if args.layout:
                break
            if size > args.target + 400 or (size < args.target - 1700 and attempt < 3):
                median = max(
                    70,
                    min(
                        3500,
                        int(
                            median
                            * 2 ** ((args.target - 550 - size) / (h * 2500 / 6.5))
                        ),
                    ),
                )
                continue
            break
        else:
            continue
        for reg in (
            [fixed_reg] if args.layout else [0.014] if args.quick else [0.014, 0.005]
        ):
            v = fit.tune(q.copy(), unit, reg, 4)
            y = fit.quality(v, unit)
            error = float(np.mean((fit.truth - y) ** 2))
            try:
                size = fit.pack(v, unit)
            except ValueError:
                if args.layout:
                    raise
                continue
            if size < 100000 and error < best:
                best = error
                fit.pack(v, unit, args.output)
                result = {
                    "width": h,
                    "unit": unit,
                    "alpha": alpha,
                    "gamma": gamma,
                    "median": median,
                    "reg": reg,
                    "size": size,
                    "mse": error,
                    "metrics": metrics(y, fit.truth),
                    "positions": len(fit.truth),
                    "calibration_rows": len(fit.y),
                    "secs": time.time() - t,
                    "sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                }
                Path(args.output + ".json").write_text(
                    json.dumps(result, indent=2) + "\n"
                )
                print("best", result, flush=True)
    if best == 99:
        raise ValueError("no fitting model")


if __name__ == "__main__":
    main()
