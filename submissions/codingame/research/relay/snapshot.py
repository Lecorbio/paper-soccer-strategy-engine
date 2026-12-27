"""Extract a release's exact network for experiments, without a model download."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parents[1] / "bots" / "relay"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for weights.hpp")
    parser.add_argument("--release", type=Path, default=RELEASE)
    args = parser.parse_args()
    source = (args.release / "submission.cpp").read_bytes()
    manifest = json.loads((args.release / "submission.json").read_text())
    digest = hashlib.sha256(source).hexdigest()
    if digest != manifest["source_sha256"]:
        parser.error("release digest does not match submission.json")
    text = source.decode("ascii")
    first = text.index("namespace relay {\nusing Model=Packed<")
    last = text.index("namespace relay {\nstatic Model network;", first)
    decoder = "speed/packed.hpp" if "fold[H][K]" in text else "packed.hpp"
    model = text[first:last]
    args.output.mkdir(parents=True, exist_ok=True)
    file = args.output / "weights.hpp"
    file.write_text(
        '#pragma once\n#include "' + decoder + '"\n' + model, encoding="ascii"
    )
    print(f"{file} extracted from {digest}")


if __name__ == "__main__":
    main()
