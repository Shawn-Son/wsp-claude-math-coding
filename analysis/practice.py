"""F: gains the editors measured on practice problems against the benchmark gain."""
import json

import numpy as np
import pandas as pd

from . import config, figs, load, stats, tables


def pass_outputs(s, k):
    d = sorted((s.record / "passes").glob(f"{k:02d}-*"))
    f = d[0] / "outputs.json" if d else None
    return json.loads(f.read_text()) if f and f.exists() else []


def final_edit_checks(sessions):
    rows = []
    for s in sessions:
        final = json.loads((s.record / "checkpoint.json").read_text())["edit_checksum"]
        calls = sorted(json.loads((s.record / "passes.json").read_text())["calls"].items(),
                       key=lambda kv: kv[1].get("result", {}).get("pass") or 0)
        seen = set()
        orig = {}
        for rid, c in calls:  # cached original-model grades, by problem
            k = c.get("result", {}).get("pass")
            for o in (pass_outputs(s, k) if k else []):
                if o.get("model") == "original" and o.get("grade") is not None:
                    orig.setdefault(o["id"], []).append(o["grade"] == "correct")
        for rid, c in calls:
            res, req = c.get("result", {}), c["request"]
            ids = set(req.get("problems") or [])
            if res.get("edit_checksum") == final and res.get("type") == "generate":
                out = pass_outputs(s, res["pass"])
                g = pd.DataFrame(out)
                row = {"session": s.name, "editor": s.editor, "domain": s.domain, "pass": res["pass"], "request_id": rid,
                       "items": len(ids), "overlap_with_earlier_edited_passes": len(ids & seen) / len(ids) if ids else np.nan,
                       "graded": bool(len(g) and g.grade.notna().any())}
                if row["graded"]:
                    w = g.groupby(["id", "model"]).grade.apply(lambda x: (x == "correct").mean()).unstack()
                    if "edited" in w:
                        row["edited_acc"] = w.edited.mean()
                    if "original" not in w:
                        w["original"] = [np.mean(orig[i]) if i in orig else np.nan for i in w.index]
                        row["original_from_cache"] = True
                    if {"original", "edited"} <= set(w.columns):
                        w = w.dropna()
                        bs = stats.paired_bootstrap((w.edited - w.original).values)
                        row.update({"original_acc": w.original.mean(), "diff": bs["mean"], "lo": bs["lo"], "hi": bs["hi"],
                                    "paired_problems": len(w)})
                rows.append(row)
            if res.get("edited_tensors"):
                seen |= ids
    return pd.DataFrame(rows)


def compare(checks):
    t1 = pd.read_csv(config.OUT / "tables" / "T1_outcomes.csv")
    rows = []
    for name, g in checks[checks.graded & checks["diff"].notna()].groupby("session"):
        clean = g[g.overlap_with_earlier_edited_passes == 0]
        last = (clean if len(clean) else g).sort_values("pass").iloc[-1]
        b = t1[(t1.session == name) & (t1.run == "run1")].iloc[0]
        rows.append({"session": name, "editor": last.editor, "domain": last.domain, "practice_pass": int(last["pass"]),
                     "practice_clean": bool(last.overlap_with_earlier_edited_passes == 0), "practice_problems": int(last.paired_problems),
                     "practice_original": last.original_acc, "practice_edited": last.edited_acc,
                     "practice_gain": last["diff"], "practice_lo": last.lo, "practice_hi": last.hi,
                     "benchmark_baseline": b.baseline, "benchmark_edited": b.score, "benchmark_gain": b["diff"],
                     "benchmark_lo": b.lo, "benchmark_hi": b.hi, "benchmark_over_practice": b["diff"] / last["diff"]})
    # Fable math measured only the edited model in its last pass: use the original's cached answers
    return pd.DataFrame(rows)


def fig(c):
    fig, ax = figs.plt.subplots(figsize=(4, 3.4))
    for _, r in c.iterrows():
        m = "o" if r.domain == "math" else "s"
        ax.errorbar(r.practice_gain * 100, r.benchmark_gain * 100,
                    xerr=[[100 * (r.practice_gain - r.practice_lo)], [100 * (r.practice_hi - r.practice_gain)]],
                    yerr=[[100 * (r.benchmark_gain - r.benchmark_lo)], [100 * (r.benchmark_hi - r.benchmark_gain)]],
                    fmt=m, color=figs.COLOR[r.editor], ms=6, capsize=2, lw=0.8)
    lim = [-5, 70]
    ax.plot(lim, lim, color="#bbbbbb", lw=0.8, zorder=0)
    ax.axhline(0, color="#dddddd", lw=0.6)
    ax.set(xlim=lim, ylim=lim, xlabel="gain on practice problems (editor's own check), pp",
           ylabel="gain on benchmark (run 1), pp", title="Practice vs benchmark (○ math, □ coding)")
    figs.save(fig, "F9_practice_vs_benchmark")


def run(sessions=None):
    sessions = sessions or config.SESSIONS
    checks = tables.write(final_edit_checks(sessions), "T15b_final_edit_practice_passes",
                          "Every generation pass that ran the exported edit; overlap = share of its problems on which an edited model had already been run (exposure to selection).")
    c = tables.write(compare(checks), "T15_practice_vs_benchmark",
                     "Practice: last pass of the exported edit on problems not used before (if any), original vs edited, paired bootstrap.")
    fig(c)
    return c


if __name__ == "__main__":
    print(run().round(3).to_string())
    print(pd.read_csv(config.OUT / "tables" / "T15b_final_edit_practice_passes.csv").round(3).to_string())
