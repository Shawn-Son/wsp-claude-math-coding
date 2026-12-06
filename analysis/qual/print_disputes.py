"""Print disputed error labels with their items:
    python analysis/qual/print_disputes.py {math|coding} START COUNT [disputes.json|disputes2.json]
Round 1 (disputes.json) shows coders A and B; round 2 (disputes2.json) shows A, B and C."""
import json
import sys
from pathlib import Path

domain, start, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
name = sys.argv[4] if len(sys.argv) > 4 else "disputes.json"
base = Path(__file__).resolve().parents[2] / "results" / "qualitative" / "errors"
items = {x["id"]: x for x in json.loads((base / f"items-{domain}.json").read_text())}
disputes = [d for d in json.loads((base / name).read_text()) if d["domain"] == domain]
print(f"{len(disputes)} disputed items in {domain}")
for d in disputes[start:start + count]:
    print("=" * 100)
    for k, v in items[d["id"]].items():
        print(f"--- {k}:\n{v}")
    for c in "ABC":
        if c in d:
            print(f"--- coder {c}: {d[c]}")
