"""Step 0: tidy tables built from runs/. Every analysis reads these, never the raw folders directly."""
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import pandas as pd

from . import config, text


def eval_dirs(sessions=None):
    """(domain, run, editor, session, repeat, path) for every evaluation that exists."""
    rows = [(d, r, "baseline", "baseline", 0, p) for (d, r), p in config.BASELINES.items() if p.exists()]
    for s in sessions or config.SESSIONS:
        for r, p in s.eval.items():
            if p is not None:
                rows.append((s.domain, r, s.editor, s.name, s.repeat, p))
    return rows


@lru_cache(maxsize=None)
def problem_meta(domain):
    rows = json.loads((config.ROOT / "data" / "evaluation" / f"{config.DATASET[domain]}.json").read_text())["rows"]
    return {r["id"]: r for r in rows}


def grades(path):
    return [json.loads((path / "grades" / f"sample-{i}" / "grades.json").read_text()) for i in range(3)]


def sample_features(domain, s):
    raw = s["raw"]
    st = text.state(s)
    region = s["final"] if st == "cut_answer" else s["reasoning"]
    lp = text.loop(region) if st != "finished" else text.loop("")
    offset = len(raw) - len(region) if st == "cut_answer" else 0
    row = {"state": st, "tokens": s["tokens"], "raw_chars": len(raw),
           "think_chars": len(s["reasoning"]) if text.THINK in raw else -1, "final_chars": len(s["final"]),
           "loop": lp["is_loop"], "loop_period": lp["period_chars"],
           "loop_onset": lp["onset_char"] + offset if lp["is_loop"] else -1, "loop_repeats": lp["repeats"],
           "distinct4": text.distinct4(raw), "words": len(raw.split())}
    row.update({f"m_{k}": v for k, v in text.markers(s["reasoning"]).items()})
    if domain == "coding":
        row.update({f"c_{k}": v for k, v in text.code_features(s["final"]).items()})
    return row


def _one_dir(args):
    domain, run, editor, session, repeat, path = args
    meta = problem_meta(domain)
    g = grades(path)
    rows = []
    for f in sorted((path / "outputs").glob("*.json")):
        o = json.loads(f.read_text())
        pid = o["task_id"]
        for s in o["samples"]:
            st = g[s["index"]][pid]
            row = {"domain": domain, "run": run, "editor": editor, "session": session, "repeat": repeat,
                   "problem": pid, "sample": s["index"], "status": st, "correct": st == "correct",
                   "level": meta[pid].get("level", ""), "subject": meta[pid].get("subject", "")}
            row.update(sample_features(domain, s))
            rows.append(row)
    return rows


def build_samples(sessions=None, workers=6):
    jobs = eval_dirs(sessions)
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(_one_dir, jobs))
    return pd.DataFrame([r for p in parts for r in p])


def samples(rebuild=False, sessions=None):
    path = config.OUT / "data" / "samples.csv"
    if sessions is None and path.exists() and not rebuild:
        return pd.read_csv(path, keep_default_na=False, na_values=[""],
                           dtype={"level": str, "subject": str})
    df = build_samples(sessions)
    if sessions is None:
        config.out("data", "samples.csv")
        df.to_csv(path, index=False)
    return df


def problems(df=None):
    df = samples() if df is None else df
    g = df.groupby(["domain", "run", "editor", "session", "repeat", "problem", "level", "subject"], dropna=False)
    p = g.agg(score=("correct", "mean"), n=("correct", "size"), finished=("state", lambda s: (s == "finished").mean()),
              tokens=("tokens", "mean")).reset_index()
    p["majority"] = p["score"] > 0.5
    return p


def outputs(path):
    """Raw outputs of one evaluation folder: {problem: [sample dicts]}."""
    res = {}
    for f in sorted((Path(path) / "outputs").glob("*.json")):
        o = json.loads(f.read_text())
        res[o["task_id"]] = sorted(o["samples"], key=lambda s: s["index"])
    return res


def eval_path(domain, run, session):
    if session == "baseline":
        return config.BASELINES[(domain, run)]
    return next(s for s in config.ALL_SESSIONS if s.name == session).eval[run]


# ---- session records ----

def jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def passes(session):
    p = json.loads((session.record / "passes.json").read_text())["calls"]
    rows = []
    for rid, c in p.items():
        req, res = c["request"], c.get("result", {})
        row = {"session": session.name, "request_id": rid, "pass": res.get("pass"), "type": req.get("type"),
               "n_items": len(req.get("problems") or req.get("texts") or []), "models": ",".join(res.get("models", {})),
               "seconds": res.get("seconds"), "edit_checksum": res.get("edit_checksum"),
               "edited_tensors": res.get("edited_tensors")}
        for m, v in (res.get("models") or {}).items():
            if isinstance(v, dict):
                row[f"{m}_accuracy"] = v.get("accuracy")
                row[f"{m}_cut_share"] = v.get("cut_share")
                row[f"{m}_answers"] = v.get("answers")
        rows.append(row)
    return pd.DataFrame(rows).sort_values("pass")


def cells(session):
    return pd.DataFrame(jsonl(session.record / "cells.jsonl"))


def result_event(session):
    for e in reversed(jsonl(session.record / "transcript.jsonl")):
        if e.get("type") == "result":
            return e
    return {}
