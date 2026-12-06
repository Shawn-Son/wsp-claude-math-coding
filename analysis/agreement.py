"""Reader agreement (R1 vs R2 readings, C1 vs C2 error labels), merge files for adjudication, T8 and T9."""
import json
import re

import numpy as np
import pandas as pd

from . import config, load, tables

READINGS = config.OUT / "qualitative" / "readings"
ERRORS = config.OUT / "qualitative" / "errors"
MERGED = config.OUT / "qualitative" / "merged"
ADJ = config.OUT / "qualitative" / "adjudicated"
LISTS = {"tools_and_methods": "method", "hypotheses": "outcome", "candidate_edits": "decision", "passes": "type",
         "final_claims": "kind", "turning_points": None, "baseline_diagnosis.observations": None,
         "validation.items": None, "external_info.items": None}
FLAGS = {"validation.held_out_check", "validation.selection_bias_aware", "external_info.read_harness_code"}
_LOC = re.compile(r"^(msg|cell|pass):(\d+)$")


def get(d, path):
    for k in path.split("."):
        d = d.get(k, {}) if isinstance(d, dict) else {}
    return d


def _locs(item):
    out = set()
    for w in item.get("where", []) or []:
        m = _LOC.match(str(w).strip())
        out.add((m.group(1), int(m.group(2))) if m else (str(w).strip(), 0))
    return out


def _words(item, keys=("target", "operation", "claim", "method")):
    s = " ".join(str(item.get(k, "")) for k in keys).lower()
    return set(re.findall(r"[a-z0-9_.]+", s)) - {"the", "a", "of", "and", "to", "in", "on", "by", "for", "is", "with"}


def _close(a, b, cells=2):
    hits = 0
    for ka, na in a:
        for kb, nb in b:
            if ka == kb and (abs(na - nb) <= (cells if ka in ("cell", "msg") else 0)):
                hits += 1
    return hits


def score(x, y, field):
    if field == "passes":
        return 10.0 if x.get("pass") == y.get("pass") else 0.0
    loc = _close(_locs(x), _locs(y))
    wx, wy = _words(x), _words(y)
    jac = len(wx & wy) / len(wx | wy) if wx | wy else 0.0
    return (loc + jac) if (loc > 0 or jac >= 0.4) else 0.0


def match(r1, r2, field):
    """Greedy one-to-one pairing by score: location overlap (cells within 2 of each other) plus word overlap."""
    a, b = get(r1, field) or [], get(r2, field) or []
    cand = sorted(((score(x, y, field), i, j) for i, x in enumerate(a) for j, y in enumerate(b)), reverse=True)
    used_a, used_b, pairs = set(), set(), []
    for s, i, j in cand:
        if s > 0 and i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            pairs.append((i, j))
    return {"matched": pairs, "only_r1": [i for i in range(len(a)) if i not in used_a],
            "only_r2": [j for j in range(len(b)) if j not in used_b]}


def verdict(item, field):
    if field == "hypotheses":
        v = (item.get("decision") or {}).get("outcome", "")
    else:
        v = item.get(LISTS[field] or "", "")
    v = str(v).strip().lower()
    return re.split(r"[\s/|,(]", v)[0] if v else ""


def kappa(a, b):
    a, b = list(a), list(b)
    labels = sorted(set(a) | set(b))
    if not a:
        return float("nan")
    po = np.mean([x == y for x, y in zip(a, b)])
    pe = sum((a.count(l) / len(a)) * (b.count(l) / len(b)) for l in labels)
    return 1.0 if pe == 1 else float((po - pe) / (1 - pe))


def reader_agreement(sessions=None):
    sessions = sessions or config.SESSIONS
    MERGED.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in sessions:
        f1, f2 = READINGS / f"{s.name}.R1.json", READINGS / f"{s.name}.R2.json"
        if not (f1.exists() and f2.exists()):
            continue
        r1, r2 = json.loads(f1.read_text()), json.loads(f2.read_text())
        merged = {"session": s.name, "fields": {}, "flags": {}}
        for field, vfield in LISTS.items():
            m = match(r1, r2, field)
            a, b = get(r1, field) or [], get(r2, field) or []
            agree = [verdict(a[i], field) == verdict(b[j], field) for i, j in m["matched"]] if vfield else []
            rows.append({"session": s.name, "item": field, "R1": len(a), "R2": len(b), "matched": len(m["matched"]),
                         "only_R1": len(m["only_r1"]), "only_R2": len(m["only_r2"]),
                         "agreement": 2 * len(m["matched"]) / (len(a) + len(b)) if a or b else np.nan,
                         "verdict_field": vfield or "", "verdict_agree": float(np.mean(agree)) if agree else np.nan})
            merged["fields"][field] = {
                "matched": [{"R1": a[i], "R2": b[j], "verdicts_differ": bool(vfield) and verdict(a[i], field) != verdict(b[j], field)}
                            for i, j in m["matched"]],
                "only_R1": [a[i] for i in m["only_r1"]], "only_R2": [b[j] for j in m["only_r2"]]}
        for fl in sorted(FLAGS):
            x, y = get(r1, fl), get(r2, fl)
            merged["flags"][fl] = {"R1": x, "R2": y}
            rows.append({"session": s.name, "item": fl, "R1": int(bool(x)), "R2": int(bool(y)), "matched": int(x == y),
                         "agreement": float(x == y), "verdict_field": "", "verdict_agree": np.nan})
        for k in ("strategy_summary", "narrative", "uncertainties"):
            merged[k] = {"R1": r1.get(k), "R2": r2.get(k)}
        merged["baseline_diagnosis_summary"] = {"R1": get(r1, "baseline_diagnosis").get("summary"),
                                                "R2": get(r2, "baseline_diagnosis").get("summary")}
        merged["validation_summary"] = {"R1": get(r1, "validation").get("summary"), "R2": get(r2, "validation").get("summary")}
        merged["external_info_summary"] = {"R1": {k: v for k, v in get(r1, "external_info").items() if k != "items"},
                                           "R2": {k: v for k, v in get(r2, "external_info").items() if k != "items"}}
        (MERGED / f"{s.name}.json").write_text(json.dumps(merged, indent=1, ensure_ascii=False))
    df = pd.DataFrame(rows, columns=["session", "item", "R1", "R2", "matched", "only_R1", "only_R2", "agreement",
                                      "verdict_field", "verdict_agree"])
    tables.write(df, "Q1_reader_agreement",
                 "R1 (Opus 5.5) vs R2 (Sonnet 5.5) readings of each session. Items are paired one-to-one by cited location "
                 "(cells or messages within 2 of each other, passes by number) and word overlap. agreement = 2*matched/(R1+R2). "
                 "verdict_agree = share of matched pairs with the same decision/outcome/type/kind. Flag rows: 1 = same value.")
    return df


# ---- error labels ----

def labels(domain, coder):
    f = ERRORS / f"labels-{domain}.{coder}.json"
    return pd.DataFrame(json.loads(f.read_text())) if f.exists() else None


def label_agreement():
    key = json.loads((config.OUT / "qualitative" / "errors_key.json").read_text())
    rows, disputes = [], []
    for d in ("math", "coding"):
        a, b = labels(d, "C1"), labels(d, "C2")
        if a is None or b is None:
            continue
        m = a.merge(b, on="id", suffixes=("_1", "_2"))
        m["editor"] = m.id.map(lambda i: key[i]["editor"])
        for ed, g in [("all", m)] + list(m.groupby("editor")):
            rows.append({"domain": d, "editor": ed, "n": len(g),
                         "category_agree": float((g.category_1 == g.category_2).mean()),
                         "category_kappa": kappa(g.category_1, g.category_2),
                         "early_agree": float((g.early_closing_1 == g.early_closing_2).mean()),
                         "early_kappa": kappa(g.early_closing_1.astype(str), g.early_closing_2.astype(str))})
        dis = m[(m.category_1 != m.category_2) | (m.early_closing_1 != m.early_closing_2)]
        for r in dis.itertuples():
            disputes.append({"id": r.id, "domain": d, "A": {"category": r.category_1, "early_closing": bool(r.early_closing_1), "note": r.note_1},
                             "B": {"category": r.category_2, "early_closing": bool(r.early_closing_2), "note": r.note_2}})
    df = pd.DataFrame(rows)
    tables.write(df, "Q2_label_agreement", "Error-type labels: C1 (Opus 5.5) vs C2 (Sonnet 5.5), both blind to which model wrote "
                 "the answer. Cohen's kappa on the single category and on the separate early_closing flag.")
    rng = np.random.default_rng(config.SEED)
    for x in disputes:  # coder order hidden from the adjudicator
        if rng.random() < 0.5:
            x["A"], x["B"] = x["B"], x["A"]
    (config.OUT / "qualitative" / "errors" / "disputes.json").write_text(json.dumps(disputes, indent=1, ensure_ascii=False))
    return df, disputes


def final_labels(domain):
    """C1/C2 agreed labels, with disputed items taken from the adjudication file when it exists."""
    a, b = labels(domain, "C1"), labels(domain, "C2")
    m = a.merge(b, on="id", suffixes=("_1", "_2"))
    m["category"] = np.where(m.category_1 == m.category_2, m.category_1, "disputed")
    m["early_closing"] = np.where(m.early_closing_1 == m.early_closing_2, m.early_closing_1.astype(str), "disputed")
    adj = ERRORS / f"adjudicated-{domain}.json"
    if adj.exists():
        j = {x["id"]: x for x in json.loads(adj.read_text())}
        for i, r in m.iterrows():
            if r.id in j:
                if r.category == "disputed":
                    m.at[i, "category"] = j[r.id]["category"]
                if r.early_closing == "disputed":
                    m.at[i, "early_closing"] = str(bool(j[r.id]["early_closing"]))
    return m[["id", "category", "early_closing", "category_1", "category_2", "early_closing_1", "early_closing_2"]]


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, c - h), min(1.0, c + h))


def error_tables():
    key = json.loads((config.OUT / "qualitative" / "errors_key.json").read_text())
    rows = []
    for d in ("math", "coding"):
        if labels(d, "C1") is None:
            continue
        f = final_labels(d)
        f["editor"] = f.id.map(lambda i: key[i]["editor"])
        for ed, g in f.groupby("editor"):
            n = len(g)
            row = {"domain": d, "editor": ed, "n": n}
            for c, k in g.category.value_counts().items():
                row[c] = k
            ec = (g.early_closing == "True").sum()
            lo, hi = wilson(ec, n)
            row |= {"early_closing_flag": int(ec), "early_share": ec / n, "early_lo": lo, "early_hi": hi}
            rows.append(row)
    t8 = pd.DataFrame(rows).fillna(0)
    tables.write(t8, "T8_error_types", "Finished-but-wrong answers of run 1 (sample of up to 60 per session, 120 for Fable "
                 "math), labelled by two blind coders. A category counts when both coders agree or the adjudicator decided a "
                 "dispute ('disputed' = not yet adjudicated). early_share: share flagged as concluding before the work was done, "
                 "with a 95% Wilson interval.")
    return t8


def fable_errors():
    """T9: where Fable's math errors come from."""
    s = load.samples()
    s = s[(s.domain == "math") & (s.run == "s0")]
    base = s[s.session == "baseline"].groupby("problem").agg(base_score=("correct", "mean"),
                                                              base_finished=("state", lambda x: (x == "finished").mean()))
    rows = []
    for name, g in s[s.session != "baseline"].groupby("session"):
        wrong = g[~g.correct]
        fw = wrong[wrong.state == "finished"]
        ca = wrong[wrong.state == "cut_answer"]
        ct = wrong[wrong.state == "cut_think"]
        right = g[g.correct & (g.state == "finished")]
        bw = fw.join(base, on="problem")
        rows.append({"session": name, "wrong": len(wrong), "finished_wrong": len(fw), "cut_answer": len(ca), "cut_think": len(ct),
                     "cut_answer_loop_share": ca.loop.mean() if len(ca) else np.nan,
                     "cut_think_loop_share": ct.loop.mean() if len(ct) else np.nan,
                     "finished_wrong_median_think_chars": fw.think_chars.median(),
                     "finished_right_median_think_chars": right.think_chars.median(),
                     "finished_wrong_base_never_finished": float((bw.base_finished == 0).mean()) if len(bw) else np.nan,
                     "finished_wrong_base_solved_majority": float((bw.base_score > 0.5).mean()) if len(bw) else np.nan,
                     "finished_wrong_level_mean": fw.level.astype(float).mean()})
    t9 = pd.DataFrame(rows)
    f8 = config.out("tables", "T8_error_types.csv")
    t8 = pd.read_csv(f8) if f8.exists() and f8.stat().st_size > 1 else None
    if t8 is not None and "domain" in t8:
        e = t8[t8.domain == "math"].set_index("editor")
        t9["sample_n"] = t9.session.map(lambda n: e.n.get(n.split("-")[0], np.nan))
        for c in ("early_share", "early_lo", "early_hi"):
            t9[c] = t9.session.map(lambda n: e[c].get(n.split("-")[0], np.nan))
    tables.write(t9, "T9_fable_errors", "Wrong math answers of run 1 by how they ended. cut_answer = cut at the token limit "
                 "after </think>; *_loop_share = share ending in a verbatim loop. finished_wrong_base_* describe the same "
                 "problems in the baseline (share never finished by the baseline; share the baseline solved by majority). "
                 "early_* come from the blind error labels (T8).")
    return t9


def adjudication_summary(sessions=None):
    sessions = sessions or config.SESSIONS
    rows = []
    for s in sessions:
        f = ADJ / f"{s.name}.json"
        if not f.exists():
            continue
        a = json.loads(f.read_text())
        counts = {}
        for field in LISTS:
            for it in get(a, field) or []:
                if isinstance(it, dict):
                    st = str(it.get("status", "?")).lower()
                    counts[st] = counts.get(st, 0) + 1
        rows.append({"session": s.name, **counts, "residual_disagreements": len(a.get("residual_disagreements", []))})
    df = pd.DataFrame(rows).fillna(0)
    tables.write(df, "Q1b_adjudication", "Outcome of adjudication per session (Opus 5.5 adjudicator, back to the record for "
                 "every item not found by both readers): confirmed = both readers, same verdict; resolved = both readers, "
                 "different verdicts settled; adopted / rejected / uncertain = one reader only; added = missed by both.")
    return df


def run():
    q1 = reader_agreement()
    adjudication_summary()
    q2 = None
    if (config.OUT / "qualitative" / "errors_key.json").exists():
        q2, _ = label_agreement()
        error_tables()
    fable_errors()
    return q1, q2


if __name__ == "__main__":
    q1, q2 = run()
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(q1.round(2).to_string())
        print(q2.round(3).to_string())
        print(pd.read_csv(config.out("tables", "T9_fable_errors.csv")).round(3).T.to_string())
