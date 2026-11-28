"""Use canonical solutions and hand-written controls without model generation."""
import sys
from pathlib import Path

from evalplus.data import get_human_eval_plus_hash

from wsp.data import human_tasks
from wsp.io import PROTOCOL, write

root = Path(sys.argv[1])
rows = [{"id": key, "entry_point": task["entry_point"], "status": "candidate",
         "source": task["prompt"] + task["canonical_solution"]} for key, task in human_tasks().items()]
bad, missing = rows[:2]
bad["source"] = f'def {bad["entry_point"]}(*args, **kwargs): raise ValueError'
missing.update(status="no_code", source="")
write(root / "humaneval" / "bundle.json", {"dataset": "humaneval", "rows": rows,
      "test_hash": get_human_eval_plus_hash(version=PROTOCOL["humaneval_version"])})
write(root / "mbpp" / "bundle.json", {"dataset": "mbpp", "rows": [
    {"id": key, "status": "candidate", "source": source, "setup": "", "tests": ["assert f() == 2"]}
    for key, source in [("pass", "def f(): return 2"), ("fail", "def f(): return 3"),
                        ("timeout", "def f():\n while True: pass")]]})
