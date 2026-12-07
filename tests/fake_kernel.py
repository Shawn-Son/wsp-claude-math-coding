"""Stand-in for wsp.kernel: runs cells in a plain namespace; save_edit(name) just creates the edit file.

Usage: python tests/fake_kernel.py SESSION_DIR
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wsp.kernel import run_cell  # noqa: E402
from wsp.wire import serve  # noqa: E402

edits = Path(sys.argv[1]) / "work" / "edits"
edits.mkdir(parents=True, exist_ok=True)
namespace = {"save_edit": lambda name: (edits / name).touch(), "WORK": edits.parent}
serve({"ready": lambda: {"names": 1, "weights_sha256": "fake-base"}, "run": lambda code: run_cell(namespace, code),
       "edited": lambda: sorted(path.name for path in edits.iterdir())}, sys.stdin, sys.stdout)
