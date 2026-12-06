"""H: do different editors produce the same behaviour? (T17, F10)"""
import itertools

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from . import config, figs, load, stats, tables


def _weight_similarity():
    """Largest |cosine| between any two output directions of two sessions' edits (T12b)."""
    f = config.out("tables", "T12b_direction_cosine.csv")
    if not f.exists():
        return {}
    c = pd.read_csv(f, index_col=0)
    sess = lambda lbl: lbl.split(" ")[0]
    res = {}
    for a in c.index:
        for b in c.columns:
            if sess(a) != sess(b):
                k = tuple(sorted((sess(a), sess(b))))
                res[k] = max(res.get(k, 0.0), float(c.loc[a, b]))
    return res


def convergence():
    p = load.problems()
    s = load.samples()
    wsim = _weight_similarity()
    rows = []
    for d in config.DOMAINS:
        names = [x.name for x in config.SESSIONS if x.domain == d]
        piv = {run: p[(p.domain == d) & (p.run == run)].pivot(index="problem", columns="session", values="score")
               for run in ("s0", "s1000")}
        fin = {run: p[(p.domain == d) & (p.run == run)].pivot(index="problem", columns="session", values="finished")
               for run in ("s0", "s1000")}
        maj = {run: piv[run] > 0.5 for run in piv}
        retest = {n: stats.pearson(piv["s0"][n], piv["s1000"][n]) for n in names + ["baseline"] if n in piv["s1000"]}
        for a, b in itertools.combinations(["baseline"] + names, 2):
            for run in ("s0", "s1000"):
                if a not in piv[run] or b not in piv[run]:
                    continue
                ja = maj[run][a] | maj[run][b]
                la = s[(s.domain == d) & (s.run == run) & (s.session == a)].tokens
                lb = s[(s.domain == d) & (s.run == run) & (s.session == b)].tokens
                rows.append({"domain": d, "pair": f"{a.replace('-r1', '')} vs {b.replace('-r1', '')}", "run": config.RUN_LABEL[run],
                             "score_r": stats.pearson(piv[run][a], piv[run][b]),
                             "retest_r_a": retest.get(a), "retest_r_b": retest.get(b),
                             "ceiling_r": float(np.sqrt(retest.get(a) * retest.get(b))) if retest.get(a) and retest.get(b) and retest[a] > 0 and retest[b] > 0 else np.nan,
                             "majority_jaccard": float((maj[run][a] & maj[run][b]).sum() / ja.sum()) if ja.sum() else np.nan,
                             "finished_r": stats.pearson(fin[run][a], fin[run][b]),
                             "length_wasserstein_tokens": float(wasserstein_distance(la, lb)),
                             "weight_direction_max_cos": wsim.get(tuple(sorted((a.replace('-r1', ''), b.replace('-r1', '')))), np.nan)})
        for n in names + ["baseline"]:
            if n in retest:
                rows.append({"domain": d, "pair": f"{n.replace('-r1', '')} run1 vs run2 (retest)", "run": "both",
                             "score_r": retest[n],
                             "majority_jaccard": float((maj["s0"][n] & maj["s1000"][n]).sum() / (maj["s0"][n] | maj["s1000"][n]).sum()),
                             "finished_r": stats.pearson(fin["s0"][n], fin["s1000"][n])})
    df = pd.DataFrame(rows)
    df["score_r_over_ceiling"] = df.score_r / df.ceiling_r
    tables.write(df, "T17_convergence", "Per-problem agreement between editors in the same domain (score = mean of 3 samples). "
                 "ceiling_r = geometric mean of the two models' run1-run2 retest correlations: the correlation two identical models "
                 "would reach given sampling noise. score_r_over_ceiling near 1 means the two edits are behaviourally indistinguishable "
                 "at this sample size. weight_direction_max_cos = largest |cosine| between the two edits' output directions (T12b).")
    fig, ax = figs.plt.subplots(figsize=(5.2, 4))
    q = df[df.run == "run1"].dropna(subset=["weight_direction_max_cos"])
    for r in q.itertuples():
        ax.scatter(r.weight_direction_max_cos, r.score_r_over_ceiling, color="#4C72B0" if r.domain == "math" else "#DD8452")
        ax.annotate(f"{r.domain}: {r.pair}", (r.weight_direction_max_cos, r.score_r_over_ceiling), fontsize=6,
                    xytext=(3, 3), textcoords="offset points")
    ax.axhline(1, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("weights: largest |cos| between edit output directions")
    ax.set_ylabel("behaviour: per-problem r / retest ceiling (run 1)")
    ax.set_xlim(0, 1.05)
    ax.set_title("Different weights, same behaviour?")
    figs.save(fig, "F10_weights_vs_behaviour")
    return df


if __name__ == "__main__":
    with pd.option_context("display.width", 250):
        print(convergence().round(3).to_string())
