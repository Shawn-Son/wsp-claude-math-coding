"""T14: the independent cross-session syntheses (S1 Opus 5.5, S2 Sonnet 5.5, S3 Fable 5.2) side by side."""
import json
from itertools import combinations

import pandas as pd

from . import config, tables

SYN = config.OUT / "qualitative" / "synthesis"
NAMES = {"S1": "Opus 5.5", "S2": "Sonnet 5.5", "S3": "Fable 5.2"}
TAGS = ("diagnosis_tag", "edit_type_tag", "validation_tag", "side_effects_checked")
COUNTS = ("candidates_built", "passes_on_diagnosis", "passes_on_validation")
TEXT = ("diagnosis", "localisation", "edit_locus", "turning_point", "final_choice_driver")


def load(name):
    f = SYN / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def _jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0


def run():
    syn = {n: d for n in NAMES if (d := load(n))}
    if len(syn) < 2:
        return None
    names = list(syn)
    pairs = list(combinations(names, 2))
    sessions = sorted(set().union(*(d["sessions"] for d in syn.values())))
    rows = []
    for s in sessions:
        v = {n: syn[n]["sessions"].get(s, {}) for n in names}
        for f in TAGS + COUNTS:
            vals = {n: v[n].get(f) for n in names}
            rows.append({"session": s, "field": f, **vals, "agree": len({json.dumps(x) for x in vals.values()}) == 1,
                         **{f"agree_{a}_{b}": vals[a] == vals[b] for a, b in pairs}})
        inst = {n: set(v[n].get("instruments", [])) for n in names}
        rows.append({"session": s, "field": "instruments", **{n: ", ".join(sorted(inst[n])) for n in names},
                     "agree": len({frozenset(x) for x in inst.values()}) == 1,
                     **{f"agree_{a}_{b}": inst[a] == inst[b] for a, b in pairs},
                     "jaccard": sum(_jaccard(inst[a], inst[b]) for a, b in pairs) / len(pairs)})
        for f in TEXT:
            rows.append({"session": s, "field": f, **{n: v[n].get(f) for n in names}, "agree": None})
    df = pd.DataFrame(rows)
    who = ", ".join(f"{n} {NAMES[n]}" for n in names)
    tables.write(df, "T14_strategies", f"How each editor worked, from independent syntheses of the six adjudicated readings "
                 f"({who}; none saw benchmark results or another synthesis). agree = all syntheses give the same tag or "
                 "count; agree_X_Y per pair; jaccard = mean pairwise overlap of instruments. Free-text fields are shown side "
                 "by side without a verdict. Rows with agree = False are disagreements to be reported as such.")
    st = pd.DataFrame([{"editor": e, **{n: syn[n].get("editor_styles", {}).get(e) for n in names}} for e in config.EDITORS])
    tables.write(st, "T14b_editor_styles", "Each synthesis's own summary of an editor's style.")
    cmp = pd.DataFrame([dict(c, synthesis=n) for n, d in syn.items() for c in d.get("comparisons", [])])
    tables.write(cmp, "T14c_comparisons", "All comparisons from every synthesis (not merged; read side by side).")
    t = df[df.agree.notna()]
    summ = t.groupby("field")[["agree"] + [f"agree_{a}_{b}" for a, b in pairs]].mean().reset_index()
    tables.write(summ, "T14d_synthesis_agreement", "Share of the six sessions on which the syntheses agree, per field "
                 "(all of them, and each pair).")
    return df


if __name__ == "__main__":
    d = run()
    print(pd.read_csv(config.out("tables", "T14d_synthesis_agreement.csv")).round(2) if d is not None else "syntheses missing")
