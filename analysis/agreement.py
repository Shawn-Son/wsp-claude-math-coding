"""Reader agreement (readings R1-R3, error labels C1-C3), merge files for both adjudication rounds, T8 and T9."""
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


READERS = {"R1": "Opus 5.5", "R2": "Sonnet 5.5", "R3": "Fable 5.2"}
CODERS = {"C1": "Opus 5.5", "C2": "Sonnet 5.5", "C3": "Fable 5.2"}


def compare(s, r1, r2, n1, n2):
    """Pair two readings (or a reading and the adjudicated version) item by item: agreement rows and a merge file."""
    rows, merged = [], {"session": s, "readers": [n1, n2], "fields": {}, "flags": {}}
    pair = f"{n1}-{n2}"
    for field, vfield in LISTS.items():
        m = match(r1, r2, field)
        a, b = get(r1, field) or [], get(r2, field) or []
        agree = [verdict(a[i], field) == verdict(b[j], field) for i, j in m["matched"]] if vfield else []
        rows.append({"session": s, "pair": pair, "item": field, "a": len(a), "b": len(b), "matched": len(m["matched"]),
                     "only_a": len(m["only_r1"]), "only_b": len(m["only_r2"]),
                     "agreement": 2 * len(m["matched"]) / (len(a) + len(b)) if a or b else np.nan,
                     "verdict_field": vfield or "", "verdict_agree": float(np.mean(agree)) if agree else np.nan})
        merged["fields"][field] = {
            "matched": [{n1: a[i], n2: b[j], "verdicts_differ": bool(vfield) and verdict(a[i], field) != verdict(b[j], field)}
                        for i, j in m["matched"]],
            f"only_{n1}": [a[i] for i in m["only_r1"]], f"only_{n2}": [b[j] for j in m["only_r2"]]}
    for fl in sorted(FLAGS):
        x, y = get(r1, fl), get(r2, fl)
        merged["flags"][fl] = {n1: x, n2: y}
        rows.append({"session": s, "pair": pair, "item": fl, "a": int(bool(x)), "b": int(bool(y)), "matched": int(x == y),
                     "agreement": float(x == y), "verdict_field": "", "verdict_agree": np.nan})
    for k in ("strategy_summary", "narrative", "uncertainties"):
        merged[k] = {n1: r1.get(k), n2: r2.get(k)}
    merged["baseline_diagnosis_summary"] = {n1: get(r1, "baseline_diagnosis").get("summary"),
                                            n2: get(r2, "baseline_diagnosis").get("summary")}
    merged["validation_summary"] = {n1: get(r1, "validation").get("summary"), n2: get(r2, "validation").get("summary")}
    merged["external_info_summary"] = {n1: {k: v for k, v in get(r1, "external_info").items() if k != "items"},
                                       n2: {k: v for k, v in get(r2, "external_info").items() if k != "items"}}
    return rows, merged


def _reading(s, reader):
    f = READINGS / f"{s}.{reader}.json"
    return json.loads(f.read_text()) if f.exists() else None


def reader_agreement(sessions=None):
    """Q1 for every pair of readers; merged/<s>.json (R1 vs R2, round-1 adjudication input) and
    merged/<s>.R3.json (adjudicated round 1 vs R3, round-2 input)."""
    sessions = sessions or config.SESSIONS
    MERGED.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in sessions:
        r = {k: _reading(s.name, k) for k in READERS}
        for n1, n2 in (("R1", "R2"), ("R1", "R3"), ("R2", "R3")):
            if r[n1] and r[n2]:
                x, merged = compare(s.name, r[n1], r[n2], n1, n2)
                rows += x
                if (n1, n2) == ("R1", "R2"):
                    (MERGED / f"{s.name}.json").write_text(json.dumps(merged, indent=1, ensure_ascii=False))
        adj = ADJ / f"{s.name}.json"
        if r["R3"] and adj.exists():
            # round 2 compares R3 with the round-1 adjudication (kept as adjudicated/round1/ once round 2 has run)
            r1f = ADJ / "round1" / f"{s.name}.json"
            base = json.loads((r1f if r1f.exists() else adj).read_text())
            x, merged = compare(s.name, base, r["R3"], "ADJ", "R3")
            rows += x
            (MERGED / f"{s.name}.R3.json").write_text(json.dumps(merged, indent=1, ensure_ascii=False))
    df = pd.DataFrame(rows, columns=["session", "pair", "item", "a", "b", "matched", "only_a", "only_b", "agreement",
                                      "verdict_field", "verdict_agree"])
    tables.write(df, "Q1_reader_agreement",
                 "Independent readings of each session, compared pairwise: R1 Opus 5.5, R2 Sonnet 5.5, R3 Fable 5.2 (ADJ = "
                 "the round-1 adjudication of R1 and R2, which R3 was checked against). Items are paired one-to-one by "
                 "cited location (cells or messages within 2 of each other, passes by number) and word overlap. "
                 "agreement = 2*matched/(a+b). verdict_agree = share of matched pairs with the same "
                 "decision/outcome/type/kind. Flag rows: 1 = same value.")
    return df


# ---- error labels ----

def labels(domain, coder):
    f = ERRORS / f"labels-{domain}.{coder}.json"
    return pd.DataFrame(json.loads(f.read_text())) if f.exists() else None


def fleiss(*raters):
    """Fleiss' kappa for any number of raters labelling the same items."""
    items = list(zip(*raters))
    if not items:
        return float("nan")
    k = len(raters)
    cats = sorted({x for it in items for x in it})
    n = np.array([[it.count(c) for c in cats] for it in items], dtype=float)
    p_i = ((n * (n - 1)).sum(1)) / (k * (k - 1))
    p_j = n.sum(0) / (len(items) * k)
    pe = (p_j ** 2).sum()
    return 1.0 if pe == 1 else float((p_i.mean() - pe) / (1 - pe))


def _all_labels(domain):
    out = None
    for c in CODERS:
        x = labels(domain, c)
        if x is None:
            continue
        x = x[["id", "category", "early_closing", "note"]].rename(columns=lambda k: k if k == "id" else f"{k}_{c}")
        out = x if out is None else out.merge(x, on="id", how="left" if c == "C3" else "inner")
    return out


def label_agreement():
    key = json.loads((config.OUT / "qualitative" / "errors_key.json").read_text())
    rows, disputes = [], []
    for d in ("math", "coding"):
        m = _all_labels(d)
        if m is None or "category_C2" not in m:
            continue
        m["editor"] = m.id.map(lambda i: key[i]["editor"])
        present = [c for c in CODERS if f"category_{c}" in m]
        pairs = [(x, y) for i, x in enumerate(present) for y in present[i + 1:]]
        for ed, g0 in [("all", m)] + list(m.groupby("editor")):
            for x, y in pairs:
                g = g0.dropna(subset=[f"category_{x}", f"category_{y}"])
                rows.append({"domain": d, "editor": ed, "pair": f"{x}-{y}", "n": len(g),
                             "category_agree": float((g[f"category_{x}"] == g[f"category_{y}"]).mean()),
                             "category_kappa": kappa(g[f"category_{x}"], g[f"category_{y}"]),
                             "early_agree": float((g[f"early_closing_{x}"] == g[f"early_closing_{y}"]).mean()),
                             "early_kappa": kappa(g[f"early_closing_{x}"].astype(str), g[f"early_closing_{y}"].astype(str))})
            g = g0.dropna(subset=[f"category_{c}" for c in present])
            if len(present) == 3:
                rows.append({"domain": d, "editor": ed, "pair": "all three (Fleiss)", "n": len(g),
                             "category_agree": float(g[[f"category_{c}" for c in present]].nunique(axis=1).eq(1).mean()),
                             "category_kappa": fleiss(*[list(g[f"category_{c}"]) for c in present]),
                             "early_agree": float(g[[f"early_closing_{c}" for c in present]].nunique(axis=1).eq(1).mean()),
                             "early_kappa": fleiss(*[list(g[f"early_closing_{c}"].astype(str)) for c in present])})
        dis = m[(m.category_C1 != m.category_C2) | (m.early_closing_C1 != m.early_closing_C2)]
        for r in dis.itertuples():
            disputes.append({"id": r.id, "domain": d,
                             "A": {"category": r.category_C1, "early_closing": bool(r.early_closing_C1), "note": r.note_C1},
                             "B": {"category": r.category_C2, "early_closing": bool(r.early_closing_C2), "note": r.note_C2}})
    df = pd.DataFrame(rows)
    tables.write(df, "Q2_label_agreement", "Error-type labels from three blind coders (C1 Opus 5.5, C2 Sonnet 5.5, C3 Fable "
                 "5.2), none told which model wrote the answer. Cohen's kappa per pair and Fleiss' kappa for all three, on "
                 "the single category and on the separate early_closing flag.")
    rng = np.random.default_rng(config.SEED)
    for x in disputes:  # coder order hidden from the adjudicator
        if rng.random() < 0.5:
            x["A"], x["B"] = x["B"], x["A"]
    (config.OUT / "qualitative" / "errors" / "disputes.json").write_text(json.dumps(disputes, indent=1, ensure_ascii=False))
    return df, disputes


def final_labels(domain, round2=True):
    """Round 1: C1/C2 agreed labels, disputes from adjudicated-<domain>.json. Round 2: items where C3 disagrees with the
    round-1 label were decided again (adjudicated2-<domain>.json), with all three coders' labels shown unnamed."""
    m = _all_labels(domain)
    m["category"] = np.where(m.category_C1 == m.category_C2, m.category_C1, "disputed")
    m["early_closing"] = np.where(m.early_closing_C1 == m.early_closing_C2, m.early_closing_C1.astype(str), "disputed")
    for name, only_disputed in ((f"adjudicated-{domain}.json", True), (f"adjudicated2-{domain}.json", False)):
        f = ERRORS / name
        if not f.exists() or (not only_disputed and not round2):
            continue
        j = {x["id"]: x for x in json.loads(f.read_text())}
        for i, r in m.iterrows():
            if r.id in j:
                if r.category == "disputed" or not only_disputed:
                    m.at[i, "category"] = j[r.id]["category"]
                if r.early_closing == "disputed" or not only_disputed:
                    m.at[i, "early_closing"] = str(bool(j[r.id]["early_closing"]))
    return m[["id", "category", "early_closing"] + [c for c in m if c.startswith(("category_", "early_closing_"))]]


def round2_disputes():
    """Items where C3 (Fable 5.2) disagrees with the round-1 label: all three labels, unnamed and shuffled."""
    rng = np.random.default_rng(config.SEED + 2)
    out = []
    for d in ("math", "coding"):
        m = _all_labels(d)
        if m is None or "category_C3" not in m:
            continue
        f = final_labels(d, round2=False).set_index("id")
        for r in m.dropna(subset=["category_C3"]).itertuples():
            cat, early = f.at[r.id, "category"], f.at[r.id, "early_closing"]
            if r.category_C3 == cat and str(bool(r.early_closing_C3)) == early:
                continue
            ops = [{"category": getattr(r, f"category_{c}"), "early_closing": bool(getattr(r, f"early_closing_{c}")),
                    "note": getattr(r, f"note_{c}")} for c in CODERS]
            rng.shuffle(ops)
            out.append({"id": r.id, "domain": d, **dict(zip("ABC", ops))})
    (ERRORS / "disputes2.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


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
        if labels(d, "C1") is None or labels(d, "C2") is None:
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
                 "math), labelled by blind coders C1 and C2; a category counts when both agree or the adjudicator decided the "
                 "dispute ('disputed' = not yet adjudicated). A third blind coder (C3) then checked every item, and each "
                 "item where C3 disagreed was decided again by an adjudicator who saw all three labels unnamed. early_share: share flagged as concluding before the work was done, "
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
                    key = f"r3_{st}" if it.get("round") == 2 else st
                    counts[key] = counts.get(key, 0) + 1
                    dec = str((it.get("round2") or {}).get("decision", "")).lower()
                    if dec:
                        counts[f"r3_{dec}"] = counts.get(f"r3_{dec}", 0) + 1
        rows.append({"session": s.name, **counts, "residual_disagreements": len(a.get("residual_disagreements", []))})
    df = pd.DataFrame(rows).fillna(0)
    lead = ["session", "confirmed", "resolved", "adopted", "rejected", "uncertain", "added"]
    df = df[[c for c in lead if c in df] + sorted(c for c in df if c not in lead)]
    tables.write(df, "Q1b_adjudication", "Outcome of adjudication per session (Opus 5.5 adjudicator, back to the record for "
                 "every item not found by both readers). Round 1 (R1 Opus 5.5 and R2 Sonnet 5.5): confirmed = both readers, "
                 "same verdict; resolved = both readers, different verdicts settled; adopted / rejected / uncertain = one "
                 "reader only; added = missed by both. Round 2 (R3 Fable 5.2 against the round-1 result): r3_kept / "
                 "r3_revised = an item R3 read differently, after a second look at the record; r3_adopted / r3_rejected / "
                 "r3_uncertain = items only R3 reported.")
    return df


def run():
    q1 = reader_agreement()
    adjudication_summary()
    q2 = None
    if (config.OUT / "qualitative" / "errors_key.json").exists():
        q2, _ = label_agreement()
        round2_disputes()
        error_tables()
    fable_errors()
    return q1, q2


if __name__ == "__main__":
    q1, q2 = run()
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(q1.round(2).to_string())
        print(q2.round(3).to_string())
        print(pd.read_csv(config.out("tables", "T9_fable_errors.csv")).round(3).T.to_string())
