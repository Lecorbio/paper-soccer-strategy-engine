"""Pack a trained Relay value function and produce a single C++20 bot."""

import argparse
import re
import struct
from pathlib import Path

import numpy as np

ENGINE = Path(__file__).resolve().parents[1] / "src"
FEATURES = 6301
ALPHABET = "".join(chr(i) for i in range(33, 127) if i not in (34, 63, 92))


def printable(data):
    # Map 13 data bits to two printable characters. Excluding double
    # quote, question mark and backslash makes each string a safe literal.
    assert len(ALPHABET) == 91
    code = []
    word = bits = 0
    for byte in data:
        word |= byte << bits
        bits += 8
        if bits >= 13:
            low = word & 8191
            code.extend([ALPHABET[low // 91], ALPHABET[low % 91]])
            word >>= 13
            bits -= 13
    if bits:
        code.extend([ALPHABET[word // 91], ALPHABET[word % 91]])
    return "".join(code)


def frequencies(hist):
    ideal = hist * (4096 - np.count_nonzero(hist)) / hist.sum()
    freq = ideal.astype(int) + (hist > 0)
    extra = 4096 - int(freq.sum())
    freq[np.argsort(-(ideal - np.floor(ideal)), kind="stable")[:extra]] += 1
    assert freq.sum() == 4096
    return freq


def rans(data, contexts):
    freq = [
        frequencies(np.bincount(data[contexts == k], minlength=256)) for k in range(2)
    ]
    header = bytearray()
    for codes in freq:
        low = max(np.flatnonzero(codes[:128]) + 1, default=0)
        high = max(np.flatnonzero(codes[128:][::-1]) + 1, default=0)
        header.extend((int(low), int(high)))
        for f in np.concatenate([codes[:low], codes[256 - high :]]):
            if f < 255:
                header.append(int(f))
            else:
                header.extend(struct.pack("<BH", 255, f))
    pos = [(np.cumsum(x) - x).tolist() for x in freq]
    table = [x.tolist() for x in freq]
    state = 1 << 23
    tail = bytearray()
    for symbol, k in zip(reversed(data.tobytes()), reversed(contexts.tobytes())):
        f = table[k][symbol]
        while state >= f << 19:
            tail.append(state & 255)
            state >>= 8
        state = (state // f << 12) + (state % f) + pos[k][symbol]
    return bytes(header) + struct.pack("<I", state) + tail[::-1]


def residuals(q, mask):
    """Predict integer rows from earlier channels and earlier feature rows."""
    ids = np.flatnonzero(mask)
    point = (ids - 316) // 57
    x = point % 9
    # Same degree in the preceding distance band, adjacent vertices to
    # the left and above, and the horizontal reflection if it is earlier.
    lags = np.stack([ids - 8, ids - 57, ids - 513, ids - (2 * x - 8) * 57], axis=1)
    valid = (point[:, None] >= 0) & (lags >= 316) & (lags < ids[:, None])
    near = np.where(valid[:, :, None], q[np.where(valid, lags, 0)], 0)
    rows = q[ids]
    out = np.empty_like(rows)
    coefficients = bytearray()
    for j in range(rows.shape[1]):
        basis = np.concatenate([near[:, :, j], rows[:, :j]], axis=1).astype(np.int64)
        gram = basis.T @ basis
        cross = basis.T @ rows[:, j]
        estimate = np.linalg.solve(gram + 1.0e-6 * np.eye(gram.shape[0]), cross)
        factors = np.clip(np.rint(64 * estimate), -127, 127).astype(np.int32)
        coefficients.extend(factors.astype("i1").tobytes())
        out[:, j] = rows[:, j] - ((32 + basis @ factors) >> 6)
    return bytes(coefficients), out.astype("i1").tobytes()


def pack(weights, hidden, second, unit, counts):
    expected = FEATURES * hidden + (hidden + 1) * second
    if (
        hidden <= 0
        or second <= 0
        or weights.shape != (expected,)
        or not np.isfinite(weights).all()
    ):
        raise ValueError("Checkpoint dimensions or weights invalid")
    if not np.isfinite(unit) or unit <= 0:
        raise ValueError("Unit must be positive and finite")
    if counts is not None and counts.shape != (FEATURES,):
        raise ValueError("Feature census has incorrect length")
    top = weights[: FEATURES * hidden].reshape(FEATURES, hidden)
    dense = weights[FEATURES * hidden :]
    rounded = np.rint(top * unit)
    if counts is not None:
        rounded[counts == 0] = 0
    if np.max(np.abs(rounded)) > 127:
        raise ValueError(f"first layer exceeds int8 at scale {unit}")
    q = rounded.astype("int32")
    bounds = abs(q[:316]).sum(0) + abs(q[316:]).reshape(105, 57, hidden).max(1).sum(0)
    if max(bounds) > 32767:
        raise ValueError("first-layer accumulator could overflow")
    mask = np.any(q != 0, axis=1)
    coefs, delta = residuals(q, mask)
    dense_unit = 4096
    u = np.rint(dense * dense_unit)
    if np.abs(u).max() >= 32768:
        raise ValueError("Dense weight exceeds int16")
    # Each board vertex contributes 57 rows. Their activation masks repeat,
    # so keep a compact dictionary and one byte per vertex.
    chunks = np.packbits(mask[316:].reshape(105, 57), axis=1, bitorder="little")
    dictionary, index = np.unique(chunks, axis=0, return_inverse=True)
    enabled = np.packbits(mask[:316], bitorder="little").tobytes()
    enabled += (
        bytes([len(dictionary)]) + index.astype("u1").tobytes() + dictionary.tobytes()
    )
    scales = (
        np.std(np.frombuffer(delta, "i1").reshape(-1, hidden), axis=0)
        if delta
        else np.zeros(hidden)
    )
    narrow = (scales < 0.52 * np.median(scales)).astype("u1")
    # rANS table 0 codes predictor coefficients and typical residuals.
    # Table 1 covers quieter channels and signed high bytes of dense weights.
    dense_hi = ((u.astype("i4") + 128) >> 8).astype("i1").tobytes()
    data = np.frombuffer(coefs + delta + dense_hi, "u1")
    groups = (
        bytes(len(coefs)) + narrow.tobytes() * int(mask.sum()) + bytes([1]) * len(u)
    )
    raw = enabled + narrow.tobytes() + u.astype("i4").astype("u1").tobytes()
    raw += rans(data, np.frombuffer(groups, "u1"))
    code = printable(raw)
    model = f"namespace relay {{\nusing Model=Packed<{hidden},{second}>;\nvoid init(Model& model,Parameters& par){{\nmodel.load(\n"

    # Keep every joined string literal below the portable C++ limit.
    def literal(text):
        return "".join(
            '"' + text[i : i + 2048] + '"\n' for i in range(0, len(text), 2048)
        )

    model += "std::string(\n" + literal(code[:48000]) + ")"
    if len(code) > 48000:
        model += "+\n" + literal(code[48000:])
    model += f",1.f/{unit},1.f/{dense_unit});\n"
    return model, np.concatenate([q.flatten() / unit, u / dense_unit]).astype("<f4")


def bundle(model):
    source = "// Relay | Paper soccer | C++20\n"
    source += '#if defined(__GNUC__) && !defined(__clang__)\n#pragma GCC optimize("O3","fast-math")\n#endif\n'
    for name in [
        "board.hpp",
        "value.hpp",
        "search.hpp",
        "plain_packed.hpp",
        "weights.hpp",
        "main.cpp",
    ]:
        contents = model if name == "weights.hpp" else (ENGINE / name).read_text()
        if name == "value.hpp":
            contents = (
                re.split(
                    r"template\s*<\s*int\s+H\s*,\s*int\s+K\s*>\s*struct\s+Net\b",
                    contents,
                    maxsplit=1,
                )[0]
                + "}\n"
            )
        for line in contents.splitlines():
            line = line.strip()
            if line and not line.startswith(('#include "', "#pragma once", "//")):
                source += line + "\n"
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dims", nargs=2, type=int, default=[40, 32])
    parser.add_argument("--unit", type=int, default=192)
    parser.add_argument("--counts", type=Path)
    parser.add_argument("--copy", type=Path)
    parser.add_argument("--params", default="0.22f,0.23f,0.11f,512,1500")
    args = parser.parse_args()
    w = np.fromfile(args.model, dtype="<f4")
    counts = np.fromfile(args.counts, dtype="<u8") if args.counts else None
    model, decoded = pack(w, *args.dims, args.unit, counts)
    model += "par={" + args.params + "};\n}\n}\n"
    result = bundle(model).encode("ascii")
    print(args.model, "->", args.output, len(result), "bytes")
    if len(result) > 99999:
        raise ValueError("too large for CodinGame")
    args.output.write_bytes(result)
    if args.copy:
        decoded.tofile(args.copy)


if __name__ == "__main__":
    main()
