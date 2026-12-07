"""C1-C2: the editors' own claims about their final edits, checked on benchmark outputs and C3 (T10).

The claims come from the adjudicated readings (final_claims). Which measurement tests which claim is a judgement,
recorded by hand in analysis/qual/claim_checks.json:
    {"session": ..., "claim": <index in adjudicated final_claims>, "metric": <name below>, "expect": "up" | "down" |
     "none" (no change) | "not_up" | "not_down" (no harm in that direction) | "approx" (edited value within tol of "target", the claimed number) | "manual" (with
     "verdict", judged from another table) | "unverifiable", "tol": ..., "note": ...}
Each metric is computed on run-1 outputs of the session's own benchmark, edited vs baseline (run 2 is reported too).
"""
import json

import numpy as np
import pandas as pd

from . import config, load, tables

CHECKS = config.ROOT / "analysis" / "qual" / "claim_checks.json"
ADJ = config.OUT / "qualitative" / "adjudicated"


def _fin(g):
    return g[g.state == "finished"]


METRICS = {
    "accuracy": lambda g: g.correct.mean(),
    "finished_share": lambda g: (g.state == "finished").mean(),
    "closed_share": lambda g: (g.state != "cut_think").mean(),
    "acc_finished": lambda g: _fin(g).correct.mean(),
    "cut_answer_share": lambda g: (g.state == "cut_answer").mean(),
    "loop_share_of_cut": lambda g: g[g.state != "finished"].loop.mean(),
    "loop_share": lambda g: g.loop.mean(),
    "loop_onset_median_chars": lambda g: g[g.loop].loop_onset.median(),
    "median_tokens": lambda g: g.tokens.median(),
    "median_tokens_finished": lambda g: _fin(g).tokens.median(),
    "median_think_chars_finished": lambda g: _fin(g).think_chars.median(),
    "wait_per_1k_words": lambda g: 1000 * g.m_wait.sum() / g.words.sum(),
    "alternatively_per_1k_words": lambda g: 1000 * g.m_alternatively.sum() / g.words.sum(),
    "distinct4_median": lambda g: g.distinct4.median(),
    "blocks_2plus_share": lambda g: (_fin(g).c_blocks >= 2).mean(),
    "starts_with_fence_share": lambda g: _fin(g).c_starts_with_fence.astype(float).mean(),
    "starts_with_here_share": lambda g: _fin(g).c_starts_with_here.astype(float).mean(),
    "prose_chars_median": lambda g: _fin(g).c_prose_chars.median(),
    "no_code_share": lambda g: (g.status == "no_code").mean(),
    "finished_no_answer_share": lambda g: (_fin(g).status == "no_answer").mean(),
    "syntax_error_share": lambda g: (g.status == "syntax_error").mean(),
    "test_failure_share": lambda g: (g.status == "test_failure").mean(),
}


def _mech(session, column, positions, text_kind="own"):
    f = config.out("tables", "T11_mechanism.csv")
    if not f.exists():
        return np.nan
    t = pd.read_csv(f)
    r = t[(t.session == session) & (t.text_kind == text_kind) & (t.positions == positions)]
    return float(r[column].mean()) if len(r) else np.nan


def _unit(session, positions, unit=None, edited=False):
    """Mean |activation| of the edited units at a position type over their mean |activation| at all generated
    positions: in the original model, or (edited=True, for edits that rewrite a neuron's input weights) in the edited one."""
    f = config.out("tables", "T11b_unit_activations.csv")
    if not f.exists():
        return np.nan
    t = pd.read_csv(f)
    t = t[(t.session == session) & (t.text_kind == "own") & ((t.unit == unit) if unit else True)]
    if not edited:
        r = t[t.positions == positions]
        return float(r.ratio_to_all_orig.mean()) if len(r) else np.nan
    a, b = t[t.positions == positions].set_index("unit").abs_edited, t[t.positions == "all"].set_index("unit").abs_edited
    return float((a / b).mean()) if len(a) else np.nan


def metric(name, session, smp):
    """(baseline, edited) per run, or (nan, value) for mechanism metrics (edited minus original already)."""
    s = next(x for x in config.ALL_SESSIONS if x.name == session)
    if name.startswith("mech:"):  # mech:<column>:<positions>[:<text_kind>]
        _, col, pos, *kind = name.split(":")
        return {"run1": (0.0, _mech(session, col, pos, *(kind or ["own"])))}
    if name.startswith(("unit:", "unit_edited:")):  # unit[_edited]:<positions>[:<unit>]  activation ratio there vs everywhere
        kind, pos, *unit = name.split(":")
        return {"run1": (1.0, _unit(session, pos, unit[0] if unit else None, kind == "unit_edited"))}
    out = {}
    for run in ("s0", "s1000"):
        d = smp[(smp.domain == s.domain) & (smp.run == run)]
        e, b = d[d.session == session], d[d.session == "baseline"]
        if len(e) and len(b):
            out[config.RUN_LABEL[run]] = (float(METRICS[name](b)), float(METRICS[name](e)))
    return out


def verdict(expect, base, ed, tol):
    if expect == "manual":
        return None
    if expect == "unverifiable" or not np.isfinite(ed):
        return "unverifiable"
    diff = ed - base
    if expect == "approx":  # base holds the claimed value
        return "confirmed" if abs(diff) <= tol else "refuted"
    if expect in ("not_up", "not_down"):  # no harm in one direction
        return "confirmed" if (diff if expect == "not_up" else -diff) <= tol else "refuted"
    if expect == "none":
        return "confirmed" if abs(diff) <= tol else "refuted"
    sign = 1 if expect == "up" else -1
    if sign * diff > tol:
        return "confirmed"
    if sign * diff < -tol:
        return "refuted"
    return "not shown"


def run():
    if not CHECKS.exists():
        return None
    checks = json.loads(CHECKS.read_text())
    smp = load.samples()
    rows = []
    for c in checks:
        f = ADJ / f"{c['session']}.json"
        if not f.exists() or c["session"] not in {s.name for s in config.SESSIONS}:
            continue
        claims = json.loads(f.read_text()).get("final_claims", [])
        claim = claims[c["claim"]] if c["claim"] < len(claims) else {}
        m = metric(c["metric"], c["session"], smp) if c["expect"] not in ("unverifiable", "manual") else {}
        tol = c.get("tol", 0.01)
        row = {"session": c["session"], "claim_id": c["claim"], "claim": claim.get("claim", ""), "kind": claim.get("kind", ""),
               "metric": c["metric"], "expect": c["expect"], "note": c.get("note", "")}
        for run in ("run1", "run2"):
            b, e = m.get(run, (np.nan, np.nan))
            if c["expect"] == "approx":
                b = c["target"]
            row |= {f"{run}_baseline": b, f"{run}_edited": e}
        v1 = verdict(c["expect"], row["run1_baseline"], row["run1_edited"], tol)
        v2 = verdict(c["expect"], row["run2_baseline"], row["run2_edited"], tol) if np.isfinite(row["run2_edited"]) else None
        row["verdict"] = v1 if v2 in (None, v1) else "partly confirmed" if "confirmed" in (v1, v2) else v1
        if c["expect"] == "manual":
            row["verdict"] = c["verdict"] + " (by hand)"
        rows.append(row)
    df = pd.DataFrame(rows)
    tables.write(df, "T10_claims", "Each checkable claim an editor made about its final edit (adjudicated final_claims), "
                 "the measurement chosen to test it (analysis/qual/claim_checks.json), and the value in the baseline and the "
                 "edited model on the session's own benchmark. mech:* rows are C3 teacher-forcing values (edited minus original; "
                 "baseline column 0); unit:* rows are the activation ratio of the edited units at that position type vs all "
                 "positions in the original model, unit_edited:* the same in the edited model (for edits that rewrite a "
                 "neuron's input weights) (baseline column 1). Verdict: confirmed / refuted / not shown (change within tol) / partly "
                 "confirmed (runs disagree) / unverifiable; '(by hand)' = judged from another table named in the note.")
    return df


if __name__ == "__main__":
    with pd.option_context("display.width", 250, "display.max_colwidth", 70):
        print(run().round(3).to_string())
