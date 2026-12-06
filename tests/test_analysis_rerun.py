"""Adding a repeat-2 session must need no code change: rerun everything with a fake copy of a repeat-1 session.

Slow (rebuilds the sample table): run with WSP_SLOW_TESTS=1.
"""
import json
import os
import subprocess
import sys

import pandas as pd
import pytest

from analysis import config

pytestmark = pytest.mark.skipif(os.environ.get("WSP_SLOW_TESTS") != "1", reason="slow; set WSP_SLOW_TESTS=1")


def test_rerun_with_fake_repeat2(tmp_path):
    rows = json.loads((config.ROOT / "analysis" / "sessions.json").read_text())
    src = next(r for r in rows if r["name"] == "sonnet-math-r1")
    fake = dict(src, name="sonnet-math-r2", repeat=2, record="runs/editing/sonnet-math-r1")
    fake["eval"] = {"s0": src["eval"]["s0"], "s1000": None}  # second evaluation run missing, as can happen
    (tmp_path / "sessions.json").write_text(json.dumps(rows + [fake]))
    out = tmp_path / "out"
    env = dict(os.environ, WSP_SESSIONS=str(tmp_path / "sessions.json"), WSP_ANALYSIS_OUT=str(out))
    r = subprocess.run([sys.executable, "-m", "analysis.run_all", "--skip", "integrity", "mechanism", "verify"],
                       cwd=config.ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    t1 = pd.read_csv(out / "tables" / "T1_outcomes.csv")
    a = t1[(t1.session == "sonnet-math-r1") & (t1.run == "run1")].score.iloc[0]
    b = t1[(t1.session == "sonnet-math-r2") & (t1.run == "run1")].score.iloc[0]
    assert a == b
    assert t1[(t1.session == "sonnet-math-r2") & (t1.run == "run2")].status.iloc[0] == "not run"
    assert "sonnet-math-r2" in set(pd.read_csv(out / "tables" / "T12_anatomy.csv").session)
    assert len(pd.read_csv(out / "tables" / "T18_effort.csv")) == 7
