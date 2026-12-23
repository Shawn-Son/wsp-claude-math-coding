"""Four checks from data that already exist.

placebo.csv          the unedited model in the place of the edited one: other samples of the same run, or the other run.
                     An edit that does nothing should get 0 for every part of the split (equal_length.py). Stopping only
                     the "edited" side gives sooner < 0 and longer > 0; stopping both at the shorter length gives 0.
think_common.csv     words of thinking on the problems that both the unedited and the edited model finish at least once
coding_recalled.csv  coding gains without the twelve HumanEval problems that Sonnet's coding session wrote out from
                     memory and ran both models on, after its edit was final (docs/editing-sessions.md)
kl_positions.csv     change of the next-token predictions at the positions that have nothing to do with loops, position
                     by position; needs the teacher-forcing cache of analysis/mechanism.py (not distributed)

    python -m analysis.gains.robustness              about 20 seconds
    python -m analysis.gains.robustness --tables     without kl_positions.csv
"""
import glob
import pickle
import sys

import numpy as np
import pandas as pd

from .. import config, stats
from . import stated_answers as sa
from .equal_length import statements, value

EDITS = sa.MODELS[1:]
BOOT = 10_000
RECALLED = [f"HumanEval/{i}" for i in (*range(10), 11, 13)]


def placebo(d):
    A = {}
    for r in d[d.model == "baseline"].itertuples():
        st, ok = statements(r), float(str(r.correct) == "True")
        final = (float(st[-1][1]) if st else 0.0) if r.state == "cut_think" else ok
        A.setdefault((r.run, r.problem), []).append((r.words, st, final))
    ids, rows = sorted(d.problem.unique()), []
    draw = np.random.default_rng(13).integers(0, len(ids), (BOOT, len(ids)))
    for u, e in (("s0", "s0"), ("s1000", "s1000"), ("s0", "s1000"), ("s1000", "s0")):
        for both in (False, True):
            v = []
            for q in ids:
                B, E = A[u, q], A[e, q]
                pairs = [(b, x) for i, b in enumerate(B) for j, x in enumerate(E) if u != e or i != j]
                cb, ce = np.mean([b[2] for b in B]), np.mean([x[2] for x in E])
                at = np.mean([value(x, b[0]) for b, x in pairs])
                base = np.mean([value(b, x[0]) for b, x in pairs]) if both else cb
                v.append((at - base, (ce - at) - (cb - base)))
            v = 100 * np.array(v)
            b = v[draw].mean(1)
            row = dict(unedited=u, in_place_of_edited=e,
                       stopped="both at the shorter" if both else "edited at the unedited length")
            for i, k in enumerate(("sooner", "longer")):
                row.update({k: v[:, i].mean(), f"{k}_lo": np.percentile(b[:, i], 2.5),
                            f"{k}_hi": np.percentile(b[:, i], 97.5)})
            rows.append(row)
    return pd.DataFrame(rows)


def think_common(d):
    f = d[d.state == "finished"].groupby(["run", "model", "problem"]).think_words.mean()
    rows = []
    for run in sa.RUNS:
        for m in EDITS:
            u, e = f[run, "baseline"].align(f[run, m], join="inner")
            rows.append(dict(run=run, model=m, problems=len(u), unedited=u.mean(), edited=e.mean(),
                             edited_shorter=100 * (e < u).mean()))
    return pd.DataFrame(rows)


def coding_recalled():
    # scores move in steps of 0.2 points here, so 10,000 draws can miss an end of an interval by one step
    d = pd.read_csv(config.OUT / "data" / "samples.csv", low_memory=False)
    d = d[d.domain == "coding"].drop_duplicates(sa.KEY)
    p = d.assign(ok=d.correct.astype(str) == "True").groupby(["run", "editor", "problem"]).ok.mean()
    rows = []
    for run in sa.RUNS:
        for editor in config.EDITORS:
            diff = p[run, editor] - p[run, "baseline"]
            recalled = diff.index.isin(RECALLED)
            assert recalled.sum() == len(RECALLED)
            b = stats.paired_bootstrap(diff[~recalled].values, reps=100_000)
            rows.append(dict(run=run, editor=editor, problems=int((~recalled).sum()), gain=100 * b["mean"],
                             gain_lo=100 * b["lo"], gain_hi=100 * b["hi"]))
    return pd.DataFrame(rows)


def kl_positions():
    # one of the 40 texts has a corrected loop start (loops.csv); its second part begins after that start, so all of
    # it is loop
    x = pd.read_csv(sa.out("loops.csv"))
    x = x[(x.run == "s0") & (x.model == "baseline") & (x["sample"] == 0)].set_index("problem")
    K, total = {}, 0
    for f in sorted(glob.glob(str(config.OUT / "data" / "mechanism" / "math__*__4096.pkl"))):
        with open(f, "rb") as h:
            r = pickle.load(h)
        fl = r["flags"]
        moved = r["id"] in x.index and abs(x.start[r["id"]] - x.published_start[r["id"]]) > 5
        assert not moved or r["id"] == "test/prealgebra/1558.json"
        loop = ~fl["prompt"] if moved and r["part"] == "tail" else fl["loop"]
        rest = ~(fl["prompt"] | loop | fl["pre_close"] | fl["next_wait"] | fl["newline"] | fl["answer"]
                 | fl["after_fence"])
        total += int((~fl["prompt"]).sum())
        for m in EDITS[:3]:
            K.setdefault(m, []).append(r["by_session"][m]["kl"].astype(float)[rest])
    if not K:
        return None
    per_text = {m: np.mean([k.mean() for k in v if len(k)]) for m, v in K.items()}
    K = {m: np.concatenate(v) for m, v in K.items()}
    top = np.stack(list(K.values())).argmax(0)
    return pd.DataFrame([dict(model=m, all_positions=total, positions=len(v), mean=v.mean(), mean_of_texts=per_text[m],
                              median=np.median(v), top1pct_share=np.sort(v)[-len(v) // 100:].sum() / v.sum(),
                              largest_change_at=(top == i).mean()) for i, (m, v) in enumerate(K.items())])


def run(only_tables=False):
    d = pd.read_csv(sa.out("length_per_answer.csv"), low_memory=False)
    for name, t in (("placebo", placebo(d)), ("think_common", think_common(d)), ("coding_recalled", coding_recalled()),
                    ("kl_positions", None if only_tables else kl_positions())):
        if t is None:
            print(f"\n{name}: left as it is")
            continue
        t.to_csv(sa.out(f"{name}.csv"), index=False)
        print(f"\n{name}\n" + t.round(5 if name == "kl_positions" else 2).to_string(index=False))


if __name__ == "__main__":
    run("--tables" in sys.argv)
