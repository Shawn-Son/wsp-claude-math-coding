"""Check every location and quote in a reader's JSON against the session record."""
import json
import re
import sys
from pathlib import Path

from . import records

LOC = re.compile(r"^(msg|cell|pass):\d+$|^notes$|^final_report$")


def _items(obj, path="$"):
    if isinstance(obj, dict):
        if "where" in obj:
            yield path, obj
        for k, v in obj.items():
            yield from _items(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _items(v, f"{path}[{i}]")


def check(reading, session):
    known = {e["loc"] for e in records.stream(session)}
    errs = []
    for path, item in _items(reading):
        where = item.get("where") or []
        if isinstance(where, str):
            where = [where]
        if not where:
            errs.append(f"{path}: no location")
            continue
        bad = [w for w in where if not LOC.match(str(w)) or w not in known]
        if bad:
            errs.append(f"{path}: unknown location {bad}")
            continue
        quote = item.get("quote")
        if quote:
            hay = records.norm("\n".join(records.location_text(session, w) for w in where))
            if records.norm(quote) not in hay:
                errs.append(f"{path}: quote not found at {where}: {quote[:80]!r}")
    return errs


if __name__ == "__main__":
    f = Path(sys.argv[1])
    session = sys.argv[2] if len(sys.argv) > 2 else f.name.split(".")[0]
    e = check(json.loads(f.read_text()), session)
    print("\n".join(e) if e else f"{f.name}: all citations verified")
    sys.exit(1 if e else 0)
