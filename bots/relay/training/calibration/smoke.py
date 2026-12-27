"""Round-trip synthetic Relay weights through the standalone C++ decoder."""

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from export import DEFAULT_PARAMS, ENGINE, FEATURES, bundle, pack

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", default="clang++")
    parser.add_argument("--sources", type=Path, default=ENGINE)
    args = parser.parse_args()
    rng = np.random.default_rng(128462)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        for width in (32, 40, 48, 64):
            # Leave most rows unused. Include both narrow residuals and
            # outliers that have to take the wide escape path.
            top = np.zeros((FEATURES, width), dtype="f")
            rows = rng.choice(FEATURES, 1120, replace=False)
            top[rows] = rng.normal(0, 0.026, size=(len(rows), width))
            top[0, :4] = [0.30, -0.31, 0.32, -0.33]
            dense = rng.normal(0, 0.12, size=(width + 1) * 32).astype("f")
            dense[:2] = [32767 / 4096, -32767 / 4096]
            shifts = rng.integers(0, 4, size=FEATURES + width, dtype="i4")
            shifts[FEATURES:] += 3
            shifts[0] = 0
            shifts[FEATURES : FEATURES + 4] = 4
            model, flat = pack(
                np.concatenate([top.ravel(), dense]), width, 32, 1024, shifts
            )
            model += "par={" + DEFAULT_PARAMS + "};\n}\n}\n"
            cpp = path / "model.cpp"
            cpp.write_text(bundle(model, args.sources), encoding="ascii")
            weights = path / "decoded.bin"
            flat.tofile(weights)
            subprocess.run(
                [
                    args.compiler,
                    "-O2",
                    "-std=c++20",
                    f'-DCOMPILED="{cpp}"',
                    HERE / "verify.cpp",
                    "-o",
                    path / "verify",
                ],
                check=True,
            )
            subprocess.run([path / "verify", weights], check=True)
            print(f"{width} channels passed, {len(model)} encoded characters")
        top[:316] = 0.5
        try:
            pack(np.concatenate([top.ravel(), dense]), width, 32, 1024, shifts)
        except ValueError as exc:
            if "accumulator" not in str(exc):
                raise
        else:
            raise AssertionError("an unsafe accumulator was accepted")


if __name__ == "__main__":
    main()
