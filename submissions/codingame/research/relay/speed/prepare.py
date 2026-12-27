"""Compile the native helpers and index mirror calibration positions."""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument(
        "--sources", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--train", nargs="+", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=24)
    parser.add_argument("--compiler", default="clang++")
    args = parser.parse_args()
    files = args.train + [args.validation]
    if len({f.resolve() for f in files}) != len(files):
        parser.error("Use separate calibration and validation streams")
    if args.stride < 1 or any(
        f.stat().st_size == 0 or f.stat().st_size % 56 for f in files
    ):
        parser.error("Invalid stride or stream size")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    common = [
        args.compiler,
        "-std=c++20",
        "-O3",
        "-march=native",
        "-ffast-math",
        "-I",
        args.sources,
    ]
    shared = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    subprocess.run(
        common + ["-fPIC", shared, HERE / "kernels.cpp", "-o", work / "kernels.so"],
        check=True,
    )
    subprocess.run(
        common + [HERE / "features.cpp", "-o", work / "features"], check=True
    )
    subprocess.run(
        [
            work / "features",
            work / "cal.idx",
            str(args.stride),
            work / "counts",
            *args.train,
        ],
        check=True,
    )
    subprocess.run(
        [work / "features", work / "val.idx", "1", "-", args.validation], check=True
    )


if __name__ == "__main__":
    main()
