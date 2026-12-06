"""Reading packets for the session readers: the session record in order, every entry tagged with its location."""
import json
import sys

from . import config, records

LIMIT = 8000
PART_CHARS = 120_000


def _clip(t, loc):
    if len(t) <= LIMIT:
        return t
    return (t[:5000] + f"\n... [{len(t) - 8000} characters omitted; full text: "
            f"`.venv/bin/python -m analysis.show SESSION {loc}`] ...\n" + t[-3000:])


def _render(e):
    loc, k = e["loc"], e["kind"]
    if k == "code":
        return (f"### [{loc}] code run (assistant message msg:{e['msg']})\n```python\n{_clip(e['text'], loc)}\n```\n"
                f"output:\n```\n{_clip(e['output'], loc)}\n```\n")
    if k == "pass_request":
        req = json.loads(e["text"]) if e["text"].startswith("{") else {}
        body = req.get("request", req)
        items = body.get("problems") or body.get("texts") or []
        summary = {k2: v for k2, v in body.items() if k2 not in ("problems", "texts")}
        first = [x if len(str(x)) < 300 else str(x)[:300] + "…" for x in items[:5]]
        return (f"### [{loc}] forward pass request `{e.get('request_id')}`\n{json.dumps(summary)}\n"
                f"{len(items)} items; first: {json.dumps(first)[:3000]}\n")
    if k == "pass_result":
        return f"### [{loc}] forward pass result\n```json\n{_clip(e['text'], loc)}\n```\n"
    if k in ("notes", "final_report"):
        return f"### [{loc}] {k.replace('_', ' ')} (end of session)\n{e['text']}\n"
    label = {"thinking": "editor thinking", "text": "editor message", "tool_result": "tool result",
             "code_rejected": "code run rejected by the harness"}.get(k, k)
    return f"### [{loc}] {label}\n{_clip(e['text'], loc)}\n"


def ordered(name):
    st = records.stream(name)
    results = {e["loc"]: e for e in st if e["kind"] == "pass_result"}
    out, done = [], set()
    tail = [e for e in st if e["kind"] in ("notes", "final_report")]
    for e in st:
        if e["kind"] in ("pass_result", "notes", "final_report"):
            continue
        out.append(e)
        if e["kind"] == "tool_result" and e["loc"] in results and e["loc"] not in done:
            out.append(results[e["loc"]])
            done.add(e["loc"])
        elif e["kind"] == "pass_request" and e["loc"] in results and e["loc"] not in done:
            pass
    out += [r for l, r in results.items() if l not in done]
    return out + tail


def build(name):
    d = config.OUT / "qualitative" / "packets" / name
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("part-*.md"):
        f.unlink()
    parts, cur = [], []
    size = 0
    for e in ordered(name):
        r = _render(e)
        if size > PART_CHARS and e["kind"] in ("pass_request", "text", "thinking"):
            parts.append(cur)
            cur, size = [], 0
        cur.append(r)
        size += len(r)
    parts.append(cur)
    paths = []
    for i, p in enumerate(parts, 1):
        f = d / f"part-{i}.md"
        f.write_text(f"# {name} — part {i} of {len(parts)}\n\n" + "\n".join(p))
        paths.append(f)
    return paths


if __name__ == "__main__":
    for s in config.SESSIONS if len(sys.argv) < 2 else [x for x in config.SESSIONS if x.name in sys.argv[1:]]:
        ps = build(s.name)
        print(s.name, len(ps), [p.stat().st_size // 1000 for p in ps])
