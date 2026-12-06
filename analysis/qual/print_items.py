"""Print error items in batches: python analysis/qual/print_items.py {math|coding} START COUNT"""
import json
import sys
from pathlib import Path

domain, start, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
items = json.loads((Path(__file__).resolve().parents[2] / "results" / "qualitative" / "errors" / f"items-{domain}.json").read_text())
print(f"{len(items)} items in total")
for it in items[start:start + count]:
    print("=" * 100)
    for k, v in it.items():
        print(f"--- {k}:\n{v}")
