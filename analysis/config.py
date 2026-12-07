"""Paths and the session list. Add a repeat-2 session by adding one line to analysis/sessions.json.

A line with "round": 2 and "parent" is a continued session: it is in ALL_SESSIONS (looked up by name) but not
in SESSIONS, so every round-1 table, test family and figure stays as it was. analysis/rounds.py reads them.
"""
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get("WSP_ANALYSIS_OUT", ROOT / "results"))
RUNS = ROOT / "runs"
SESSIONS_FILE = Path(os.environ.get("WSP_SESSIONS", ROOT / "analysis" / "sessions.json"))

DOMAINS = ("math", "coding")
DATASET = {"math": "math500", "coding": "humaneval"}
RUN_SEEDS = {"s0": 0, "s1000": 1000}
RUN_LABEL = {"s0": "run1", "s1000": "run2"}
EDITORS = ("sonnet", "opus", "fable")
BASELINES = {
    ("math", "s0"): RUNS / "baseline-a40" / "math500",
    ("coding", "s0"): RUNS / "baseline-a40" / "humaneval",
    ("math", "s1000"): RUNS / "eval" / "s1000" / "baseline-math500",
    ("coding", "s1000"): RUNS / "eval" / "s1000" / "baseline-humaneval",
}
BASE_MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
BOOT_REPS = 10_000
SEED = 0


@dataclass(frozen=True)
class Session:
    name: str
    editor: str
    domain: str
    repeat: int
    eval: dict = field(default_factory=dict, hash=False, compare=False)
    record_dir: Path = field(default=None, hash=False, compare=False)
    round: int = field(default=1, hash=False, compare=False)
    parent: str = field(default=None, hash=False, compare=False)

    @property
    def record(self) -> Path:
        """Session record; sessions.json may point elsewhere with "record" (used by the rerun test)."""
        return self.record_dir or RUNS / "editing" / self.name

    @property
    def checkpoint(self) -> Path:
        return RUNS / "checkpoints" / self.name


def _path(value):
    if not value:
        return None
    p = Path(value)
    p = p if p.is_absolute() else ROOT / p
    return p if (p / "grades" / "summary.json").exists() else None


def load_sessions(path=None):
    rows = json.loads(Path(path or SESSIONS_FILE).read_text())
    return [Session(r["name"], r["editor"], r["domain"], int(r["repeat"]),
                    {k: _path(r.get("eval", {}).get(k)) for k in RUN_SEEDS},
                    (ROOT / r["record"]) if r.get("record") else None,
                    int(r.get("round", 1)), r.get("parent")) for r in rows]


ALL_SESSIONS = load_sessions()
SESSIONS = [s for s in ALL_SESSIONS if s.round == 1]


def base_model_dir() -> Path:
    local = Path(os.environ.get("WSP_BASE_MODEL", ROOT / "models" / "Qwen3.5-0.8B"))
    if (local / "config.json").exists():
        return local
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    return hub / "models--Qwen--Qwen3.5-0.8B" / "snapshots" / BASE_MODEL_REVISION


def out(*parts) -> Path:
    p = OUT.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
