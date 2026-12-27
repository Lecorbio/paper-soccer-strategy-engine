"""Pack a trained Relay value function and produce a single C++20 bot."""

import argparse
import re
import struct
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FEATURES = 6301
DEFAULT_PARAMS = "0.22f,0.23f,0.11f,512,1500"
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
    if not hist.sum():
        hist[0] = 1
    ideal = hist * (4096 - np.count_nonzero(hist)) / hist.sum()
    freq = ideal.astype(int) + (hist > 0)
    extra = 4096 - int(freq.sum())
    freq[np.argsort(-(ideal - np.floor(ideal)), kind="stable")[:extra]] += 1
    assert freq.sum() == 4096
    return freq


def rans(data, contexts):
    freq = [
        frequencies(np.bincount(data[contexts == k], minlength=256)) for k in range(8)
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


def residuals(q, mask, shifts):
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
    bits = shifts[ids]
    scale = 1 << bits
    narrow = np.sqrt(scale.astype(float))

    out = np.empty_like(rows)
    coefficients = bytearray()
    for j in range(rows.shape[1]):
        basis = np.concatenate([near[:, :, j], rows[:, :j]], axis=1).astype(np.int64)
        normalized = basis / narrow[:, j, None]
        gram = normalized.T @ normalized
        cross = normalized.T @ (rows[:, j] / narrow[:, j])
        estimate = np.linalg.solve(gram + 1.0e-6 * np.eye(gram.shape[0]), cross)
        factors = np.clip(np.rint(64 * estimate), -127, 127).astype(np.int32)
        coefficients.extend(factors.astype("i1").tobytes())
        out[:, j] = (rows[:, j] >> bits[:, j]) - (
            (32 * scale[:, j] + basis @ factors) >> (6 + bits[:, j])
        )
    return bytes(coefficients), out


def pack(weights, hidden, second, unit, shifts):
    if (
        hidden <= 0
        or second <= 0
        or weights.shape != (FEATURES * hidden + (hidden + 1) * second,)
        or not np.isfinite(weights).all()
    ):
        raise ValueError("Checkpoint dimensions or weights invalid")
    if not np.isfinite(unit) or unit <= 0:
        raise ValueError("Unit must be positive")
    top = weights[: FEATURES * hidden].reshape(FEATURES, hidden)
    dense = weights[FEATURES * hidden :]
    shifts = np.asarray(shifts, dtype=np.int32)
    row_exp = shifts[:FEATURES].astype("i4")
    col_exp = shifts[FEATURES:].astype("i4") - 4
    if (
        shifts.shape != (FEATURES + hidden,)
        or row_exp.min() < 0
        or row_exp.max() > 7
        or col_exp.min() < -4
        or col_exp.max() > 11
    ):
        raise ValueError("Invalid quantization exponents")
    shifts = np.clip(row_exp[:, None] + col_exp, 0, 9)
    bins = 1 << shifts
    rounded = np.rint(top * unit / bins)
    if np.max(np.abs(rounded)) > 32767:
        raise ValueError("first-layer accumulator could overflow")
    rawq = rounded.astype("int32")
    q = rawq * bins
    bounds = abs(q[:316]).sum(0) + abs(q[316:]).reshape(105, 57, hidden).max(1).sum(0)
    if max(bounds) > 32767:
        raise ValueError("first-layer accumulator could overflow")
    mask = np.any(q != 0, axis=1)
    coefs, delta = residuals(q, mask, shifts)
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
    dense_hi = ((u.astype("i4") + 128) >> 8).astype("i1").tobytes()
    levels = row_exp[mask].astype("u1").reshape(-1, 1)
    bits = shifts[mask]
    scales = np.std(delta * (1 << bits), axis=0) if delta.size else np.zeros(hidden)
    narrow = np.clip(
        np.rint(np.log2((np.median(scales) + 0.05) / (scales + 0.05))), 0, 4
    ).astype("u1")
    meta = ((col_exp + 4) * 8 + narrow).astype("u1")
    stream = np.concatenate([levels, delta], axis=1).reshape(-1)
    contexts = (
        np.concatenate([np.full_like(levels, 5), np.minimum(bits + narrow, 7)], axis=1)
        .astype("u1")
        .reshape(-1)
    )
    # Most residuals are signed bytes. Reserve -128 for a signed
    # little-endian 16-bit residual, for outliers on the finest grid.
    if np.max(np.abs(stream), initial=0) > 32767:
        raise ValueError("residual out of range")
    escape = np.abs(stream) > 127
    if np.any(escape):
        starts = np.arange(len(stream)) + 2 * np.cumsum(escape) - 2 * escape
        values = np.empty(len(stream) + 2 * escape.sum(), dtype="i1")
        groups = np.zeros(len(values), dtype="u1")
        values[starts] = np.where(escape, -128, stream)
        groups[starts] = contexts
        values[1 + starts[escape]] = stream[escape]
        values[2 + starts[escape]] = stream[escape] >> 8
    else:
        values, groups = stream.astype("i1"), contexts
    data = np.frombuffer(coefs + values.tobytes() + dense_hi, "u1")
    groups = bytes([2]) * len(coefs) + groups.tobytes() + bytes([3]) * len(u)
    raw = enabled + meta.tobytes() + u.astype("i4").astype("u1").tobytes()
    raw += rans(data, np.frombuffer(groups, "u1"))
    code = printable(raw)
    model = f"namespace relay {{\nusing Model=Packed<{hidden},{second}>;\nvoid init(Model& model,Parameters& par){{\nmodel.load(\n"

    # Keep every joined string literal below the portable C++ limit.
    def literal(text):
        return "".join(
            '"' + text[i : i + 2048] + '"\n' for i in range(0, len(text), 2048)
        )

    model += "std::string(\n" + literal(code[:48000]) + ")"
    for pos in range(48000, len(code), 48000):
        model += "+\n" + literal(code[pos : pos + 48000])
    model += f",1.f/{unit},1.f/{dense_unit});\n"
    return model, np.concatenate([q.flatten() / unit, u / dense_unit]).astype("<f4")


_PART = re.compile(r""""(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|//.*|[ \t]+""")


def _line(text):
    if text.startswith(("#", "//")) or text == "namespace relay {":
        return text

    def replace(token):
        match = token[0]
        if match.startswith("//"):
            return ""
        if match[0] not in " \t":
            return match
        if not token.start() or token.end() == len(text):
            return ""
        left, right = text[token.start() - 1], text[token.end()]
        # Keep names and numeric tokens apart, and never merge operators.
        if left in "()[]{};," or right in "()[]{};,":
            return ""
        operators = "+-*/%=<>!?:&|^~"
        if (left in operators and (right.isalnum() or right == "_")) or (
            right in operators and (left.isalnum() or left == "_")
        ):
            return ""
        return " "

    return _PART.sub(replace, text).rstrip()


def model_limits(source):
    start = source.index("namespace relay {\nusing Model=Packed<")
    # Extra headers from main.cpp may follow init. Leave them in the engine
    # when replacing the model, even if they precede the next namespace.
    end = re.search(r"^par=\{[^{}]+\};\n\}\n\}\n", source[start:], re.MULTILINE)
    if end is None:
        raise ValueError("Incomplete embedded Relay model")
    return start, start + end.end()


def parameters(sources, override=None):
    """Keep the original search settings when repacking a standalone file."""
    if override is not None:
        return override
    if sources.is_dir():
        return DEFAULT_PARAMS
    source = sources.read_text(encoding="ascii")
    start, end = model_limits(source)
    match = re.search(r"^par=\{([^{}]+)\};$", source[start:end], re.MULTILINE)
    if not match:
        raise ValueError("Missing search settings in standalone source")
    return match[1]


def compact(source):
    """Remove redundant engine whitespace while preserving the weight literals."""
    start, end = model_limits(source)

    def engine(text):
        return "".join(_line(line) + "\n" for line in text.splitlines())

    return engine(source[:start]) + source[start:end] + engine(source[end:])


def bundle(model, sources=HERE.parent):
    if sources.is_file():
        source = sources.read_text(encoding="ascii")
        start, end = model_limits(source)
        if "fold[H][K]" not in source[:start]:
            raise ValueError("Expected the mirror-tied decoder")
        if not model.startswith(source[start:].split(";", 1)[0] + ";"):
            raise ValueError("Standalone source and model dimensions differ")
        return source[:start] + model + source[end:]
    source = "// Relay | Paper soccer | C++20\n"
    source += '#if defined(__GNUC__) && !defined(__clang__)\n#pragma GCC optimize("O3","fast-math")\n#endif\n'
    for name in [
        "board.hpp",
        "value.hpp",
        "search.hpp",
        "packed.hpp",
        "weights.hpp",
        "main.cpp",
    ]:
        root = HERE if name == "packed.hpp" else sources
        contents = model if name == "weights.hpp" else (root / name).read_text()
        if name == "value.hpp":
            # Keep only common activations and feature mapping from value.hpp.
            split = re.split(
                r"template\s*<\s*int\s+H\s*,\s*int\s+K\s*>\s*struct\s+Net\b",
                contents,
                maxsplit=1,
            )
            if len(split) == 2:
                contents = split[0] + "}\n"
        for line in contents.splitlines():
            line = line.strip()
            if line and not line.startswith(('#include "', "#pragma once", "//")):
                source += line + "\n"
    return compact(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dims", nargs=2, type=int, default=[32, 32])
    parser.add_argument("--unit", type=int, default=192)
    parser.add_argument("--shifts", type=Path, required=True)
    parser.add_argument(
        "--sources",
        type=Path,
        default=HERE.parent,
        help="Readable engine directory or compatible standalone Relay source",
    )
    parser.add_argument("--copy", type=Path)
    parser.add_argument("--params")
    args = parser.parse_args()
    w = np.fromfile(args.model, dtype="<f4")
    shifts = np.fromfile(args.shifts, dtype="u1").astype("i4")
    model, decoded = pack(w, *args.dims, args.unit, shifts)
    model += "par={" + parameters(args.sources, args.params) + "};\n}\n}\n"
    result = bundle(model, args.sources).encode("ascii")
    print(args.model, "->", args.output, len(result), "bytes")
    if len(result) > 99999:
        raise ValueError("too large for CodinGame")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_bytes(result)
    if args.copy:
        args.copy.parent.mkdir(exist_ok=True, parents=True)
        decoded.tofile(args.copy)


if __name__ == "__main__":
    main()
