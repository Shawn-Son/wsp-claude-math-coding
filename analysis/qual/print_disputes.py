"""Print disputed error labels with their items: python analysis/qual/print_disputes.py {math|coding} START COUNT"""
import json
import sys
from pathlib import Path

domain, start, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
base = Path(__file__).resolve().parents[1] / "out" / "qualitative" / "errors"
items = {x["id"]: x for x in json.loads((base / f"items-{domain}.json").read_text())}
disputes = [d for d in json.loads((base / "disputes.json").read_text()) if d["domain"] == domain]
print(f"{len(disputes)} disputed items in {domain}")
for d in disputes[start:start + count]:
    print("=" * 100)
    for k, v in items[d["id"]].items():
        print(f"--- {k}:\n{v}")
    print(f"--- coder A: {d['A']}\n--- coder B: {d['B']}")
