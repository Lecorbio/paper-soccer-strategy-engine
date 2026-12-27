"""Verify that the checked-in Relay player and its calibration agree."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CG = Path(__file__).resolve().parents[2] / "submissions" / "codingame"
BOT = CG / "bots" / "relay"
PUBLIC_RECORD = CG.parents[1] / "results" / "relay" / "2026-12-27"


class RelayRelease(unittest.TestCase):
    def test_artifacts(self):
        source = (BOT / "submission.cpp").read_bytes()
        descriptor = json.loads((BOT / "submission.json").read_text())
        arena = json.loads((PUBLIC_RECORD / "arena.json").read_text())
        self.assertEqual(arena["observed_at_utc"], "2026-12-27T02:57:09+00:00")
        self.assertEqual(arena["submission_id"], 42121201)
        self.assertTrue(source.isascii())
        self.assertEqual(len(source), arena["source_ascii_bytes"])
        self.assertLessEqual(len(source), descriptor["source_limit"])
        for record in (descriptor, arena):
            self.assertEqual(
                hashlib.sha256(source).hexdigest(), record["source_sha256"]
            )
        for name in ("leaderboard", "standings"):
            image = (PUBLIC_RECORD / f"{name}.jpg").read_bytes()
            self.assertTrue(image.startswith(b"\xff\xd8\xff"))
            self.assertEqual(
                hashlib.sha256(image).hexdigest(), arena[f"{name}_jpeg_sha256"]
            )

    def test_calibration(self):
        result = json.loads((PUBLIC_RECORD / "arena.json").read_text())
        # Additional games can take the platform's counter past 100.
        self.assertGreaterEqual(result["progress_percent"], 100)
        self.assertFalse(result.get("in_progress", False))
        self.assertGreater(result["games"], 0)
        self.assertEqual((result["rank"], result["players"]), (1, 263))
        self.assertGreater(result["rating"], result["runner_up"]["rating"])
        for field in ("wins", "games"):
            self.assertEqual(
                result["as_first"][field] + result["as_second"][field], result[field]
            )
        self.assertEqual(result["wins"] + result["losses"], result["games"])
        outcomes = result["winning_outcomes"]
        self.assertEqual(sum(outcomes.values()), result["wins"])
        self.assertEqual(
            outcomes["opponent_invalid_turn"] + outcomes["opponent_timeout"],
            result["opponent_forfeits"],
        )
        self.assertLessEqual(result["opponent_forfeits"], result["wins"])
        self.assertLessEqual(result["own_forfeits"], result["losses"])
        self.assertEqual(
            result["rule_terminals"]
            + result["opponent_forfeits"]
            + result["own_forfeits"],
            result["games"],
        )

    def test_research_model(self):
        script = CG / "research" / "relay" / "snapshot.py"
        with tempfile.TemporaryDirectory() as output:
            subprocess.run(
                [sys.executable, script, output], check=True, capture_output=True
            )
            weights = (Path(output) / "weights.hpp").read_text()
        self.assertIn('#include "speed/packed.hpp"', weights)
        payload = weights[weights.index("namespace relay {") :]
        self.assertIn("void init(", payload)
        self.assertIn(payload, (BOT / "submission.cpp").read_text())


if __name__ == "__main__":
    unittest.main()
