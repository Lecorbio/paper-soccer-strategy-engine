"""Run the immutable promotion checks against the current contest sources.

The manifest records both repository paths and the checksums of the builder
and gate themselves. Recreate just their input layout in a temporary directory.
Keep the original programs intact and allow only their read-only checks.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONTEST = Path("submissions/codingame")


def check(bot: str | None) -> int:
    with tempfile.TemporaryDirectory(prefix="paper-soccer-promotion-") as directory:
        root = Path(directory)
        contest = root / CONTEST
        # Both validators use their __file__ location to find the project.
        # Copying the programs keeps their relative paths local to this run.
        shutil.copytree(ROOT / CONTEST / "promotion", contest / "promotion")
        shutil.copytree(ROOT / CONTEST / "tools", contest / "tools")
        manifest = json.loads((contest / "promotion/manifest.json").read_text())
        bot_root = CONTEST / "bots"
        inputs = {
            Path(key).relative_to(bot_root)
            for key in manifest["sources"]
            if Path(key).is_relative_to(bot_root)
        }
        # The builder also discovers every arena batch, including unexpected
        # additions. Never narrow that scan to the published manifest.
        current = ROOT / "bots"
        inputs.update(
            p.relative_to(current) for p in current.glob("*/arena_batch_*.json")
        )
        for relative in inputs:
            if ".." in relative.parts:
                raise ValueError(f"unsafe source: {relative}")
            target = root / bot_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(current / relative, target)
        if bot is None:
            args = [contest / "promotion/build_goal_shell_banks.py", "--check"]
        else:
            args = [contest / "tools/promotion_gate.py", "validate", "--bot", bot]
        return subprocess.run([sys.executable, *args], cwd=root, check=False).returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bot", help="also validate this bot against the manifest")
    sys.exit(check(parser.parse_args().bot))
