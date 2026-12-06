"""T14: the two independent cross-session syntheses (S1, S2) side by side, with disagreements marked."""
import json

import pandas as pd

from . import config, tables

SYN = config.OUT / "qualitative" / "synthesis"
TAGS = ("diagnosis_tag", "edit_type_tag", "validation_tag", "side_effects_checked")
COUNTS = ("candidates_built", "passes_on_diagnosis", "passes_on_validation")
TEXT = ("diagnosis", "localisation", "edit_locus", "turning_point", "final_choice_driver")


def load(name):
    f = SYN / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def run():
    a, b = load("S1"), load("S2")
    if not (a and b):
        return None
    rows = []
    for s in sorted(set(a["sessions"]) | set(b["sessions"])):
        x, y = a["sessions"].get(s, {}), b["sessions"].get(s, {})
        for f in TAGS:
            rows.append({"session": s, "field": f, "S1": x.get(f), "S2": y.get(f), "agree": x.get(f) == y.get(f)})
        ix, iy = set(x.get("instruments", [])), set(y.get("instruments", []))
        rows.append({"session": s, "field": "instruments", "S1": ", ".join(sorted(ix)), "S2": ", ".join(sorted(iy)),
                     "agree": ix == iy, "jaccard": len(ix & iy) / len(ix | iy) if ix | iy else 1.0})
        for f in COUNTS:
            rows.append({"session": s, "field": f, "S1": x.get(f), "S2": y.get(f), "agree": x.get(f) == y.get(f)})
        for f in TEXT:
            rows.append({"session": s, "field": f, "S1": x.get(f), "S2": y.get(f), "agree": None})
    df = pd.DataFrame(rows)
    tables.write(df, "T14_strategies", "How each editor worked, from two independent syntheses of the six adjudicated readings "
                 "(S1 Opus 5.5, S2 Sonnet 5.5; neither saw benchmark results or the other synthesis). agree = same tag or count; "
                 "free-text fields are shown side by side without a verdict. Rows with agree = False are reader disagreements "
                 "to be reported as such.")
    st = pd.DataFrame([{"editor": e, "S1": a.get("editor_styles", {}).get(e), "S2": b.get("editor_styles", {}).get(e)}
                       for e in config.EDITORS])
    tables.write(st, "T14b_editor_styles", "Each synthesis's own summary of an editor's style.")
    cmp = pd.DataFrame([dict(c, synthesis=n) for n, d in (("S1", a), ("S2", b)) for c in d.get("comparisons", [])])
    tables.write(cmp, "T14c_comparisons", "All comparisons from both syntheses (not merged; read side by side).")
    return df


if __name__ == "__main__":
    d = run()
    print(d[d.agree.notna()].groupby("field").agree.mean() if d is not None else "syntheses missing")
