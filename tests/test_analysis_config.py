import json
import tempfile
import unittest
from pathlib import Path

import pytest

from analysis import config

# The raw runs and session records are not distributed with the repository.
needs_runs = pytest.mark.skipif(not (config.RUNS / "editing").exists(), reason="runs/ absent (not distributed)")


class ConfigTests(unittest.TestCase):
    @needs_runs
    def test_sessions_complete(self):
        self.assertEqual(len(config.SESSIONS), 6)
        for s in config.SESSIONS:
            for run in ("s0", "s1000"):
                self.assertIsNotNone(s.eval[run], (s.name, run))
                self.assertTrue((s.eval[run] / "grades" / "summary.json").exists())
            self.assertTrue(s.record.exists())

    def test_missing_eval_is_none(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.json"
            p.write_text(json.dumps([{"name": "x", "editor": "opus", "domain": "math", "repeat": 2,
                                      "eval": {"s0": "runs/eval/s0/nope", "s1000": None}}]))
            s = config.load_sessions(p)[0]
            self.assertIsNone(s.eval["s0"])
            self.assertIsNone(s.eval["s1000"])

    @needs_runs
    def test_base_model_present(self):
        self.assertTrue((config.base_model_dir() / "config.json").exists())


if __name__ == "__main__":
    unittest.main()
