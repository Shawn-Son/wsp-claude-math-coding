"""One chronological stream per editing session with stable locations: msg:N, cell:N, pass:N, notes."""
import json
import re
from functools import lru_cache

from . import config, load


def _content(e):
    c = e["message"]["content"]
    return [{"type": "text", "text": c}] if isinstance(c, str) else c


def _result_text(block):
    c = block.get("content")
    if isinstance(c, list):
        return "\n".join(x.get("text", "") for x in c if isinstance(x, dict))
    return str(c or "")


@lru_cache(maxsize=None)
def stream(name):
    """List of entries: {loc, kind, time, text, extra}. Locations are what readers cite."""
    s = next(x for x in config.ALL_SESSIONS if x.name == name) if isinstance(name, str) else name
    events = load.jsonl(s.record / "transcript.jsonl")
    cells = {c["index"]: c for c in load.jsonl(s.record / "cells.jsonl")}
    by_code = {}
    for c in cells.values():
        by_code.setdefault(c["code"], []).append(c["index"])
    calls = json.loads((s.record / "passes.json").read_text())["calls"]
    pass_of = {rid: c.get("result", {}).get("pass") for rid, c in calls.items()}
    used_cells = set()
    entries = []
    pending = {}
    n = 0
    for e in events:
        if e.get("type") not in ("assistant", "user"):
            continue
        n += 1
        for b in _content(e):
            t = b.get("type")
            if t == "thinking" and b.get("thinking", "").strip():
                entries.append({"loc": f"msg:{n}", "kind": "thinking", "text": b["thinking"]})
            elif t == "text" and b.get("text", "").strip():
                entries.append({"loc": f"msg:{n}", "kind": "text", "text": b["text"]})
            elif t == "tool_use":
                name_ = b["name"].split("__")[-1]
                inp = b.get("input", {})
                if name_ == "run_python":
                    idx = next((i for i in by_code.get(inp.get("code", ""), []) if i not in used_cells), None)
                    if idx is not None:
                        used_cells.add(idx)
                        pending[b["id"]] = f"cell:{idx}"
                        entries.append({"loc": f"cell:{idx}", "kind": "code", "text": cells[idx]["code"],
                                        "output": str(cells[idx].get("output", "")), "msg": n})
                        continue
                    pending[b["id"]] = f"msg:{n}"
                    entries.append({"loc": f"msg:{n}", "kind": "code_rejected", "text": inp.get("code", "")})
                elif name_ == "forward_pass":
                    rid = inp.get("request_id")
                    k = pass_of.get(rid)
                    loc = f"pass:{k}" if k else f"msg:{n}"
                    pending[b["id"]] = loc
                    entries.append({"loc": loc, "kind": "pass_request", "text": json.dumps(inp)[:200000],
                                    "request_id": rid})
                else:
                    pending[b["id"]] = f"msg:{n}"
                    entries.append({"loc": f"msg:{n}", "kind": f"tool:{name_}", "text": json.dumps(inp)})
            elif t == "tool_result":
                loc = pending.get(b.get("tool_use_id"), f"msg:{n}")
                if loc.startswith("cell:"):
                    continue  # the cell entry already holds the output
                entries.append({"loc": loc if loc.startswith("pass:") else f"msg:{n}", "kind": "tool_result",
                                "text": _result_text(b)})
    for rid, c in calls.items():
        k = c.get("result", {}).get("pass")
        if k:
            entries.append({"loc": f"pass:{k}", "kind": "pass_result",
                            "text": json.dumps(c.get("result", {}), indent=1)})
    notes = s.record / "gl-work" / "notes.md"
    if notes.exists():
        entries.append({"loc": "notes", "kind": "notes", "text": notes.read_text()})
    for e in load.jsonl(s.record / "transcript.jsonl"):
        if e.get("type") == "result":
            entries.append({"loc": "final_report", "kind": "final_report", "text": e.get("result", "")})
    return entries


def location_text(name, loc):
    """All text recorded at one location (code and output for cells)."""
    parts = []
    for e in stream(name):
        if e["loc"] == loc:
            parts.append(e["text"])
            if "output" in e:
                parts.append(e["output"])
    if loc.startswith("pass:"):
        s = next(x for x in config.ALL_SESSIONS if x.name == name)
        k = int(loc.split(":")[1])
        for d in (s.record / "passes").glob(f"{k:02d}-*"):
            for f in d.glob("*.json"):
                parts.append(f.read_text()[:2_000_000])
    return "\n".join(parts)


_WS = re.compile(r"\s+")


def norm(t):
    t = t.replace("\\n", "\n").replace('\\"', '"')
    return _WS.sub(" ", t).strip().lower()
