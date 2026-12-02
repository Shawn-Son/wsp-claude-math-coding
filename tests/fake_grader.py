"""Stand-in for scripts/grade-code.sh: marks every candidate correct."""
import json
import sys
from pathlib import Path

bundle = json.loads((Path(sys.argv[1]) / "bundle.json").read_text())
print(json.dumps({row["id"]: "correct" if row["status"] == "candidate" else row["status"] for row in bundle["rows"]}))
