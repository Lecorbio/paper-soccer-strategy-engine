"""Check the readable Relay engine against the frozen C++20 submission."""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

TESTS = Path(__file__).resolve().parent
RELEASE = TESTS.parent
SOURCE = RELEASE / "src"


def opening_book(path):
    # The compressed model can contain ordinary punctuation and digits.
    # Limit extraction to the opening function and check unique histories.
    text = path.read_text(encoding="utf-8")
    opening = text[
        text.index("std::string opening(") : text.index("std::string decide(")
    ]
    entries = re.findall(r",([0-7]*)=([0-7]+)", opening)
    book = dict(entries)
    if len(entries) != 70 or len(book) != 70:
        raise SystemExit(f"{path} must have 70 distinct opening entries")
    return book


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default=os.environ.get("CXX", "c++"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="relay-parity-") as work:
        subprocess.run([sys.executable, SOURCE / "snapshot.py", work], check=True)
        book = opening_book(RELEASE / "submission.cpp")
        if book != opening_book(SOURCE / "main.cpp"):
            raise SystemExit(
                "Readable opening table differs from the frozen submission"
            )

        binary = Path(work) / "parity"
        command = [args.cxx, "-std=c++20", "-O2", "-ffp-contract=off"]
        command.extend(["-I", SOURCE, "-I", work, TESTS / "parity.cpp", "-o", binary])
        subprocess.run(command, check=True)
        cases = "".join(f"{trail}={move}\n" for trail, move in book.items())
        subprocess.run([binary], input=cases, text=True, check=True)


if __name__ == "__main__":
    main()
