"""A: benchmark outcomes (T1 primary/replication/pooled, T2 measurement spread, T3 editor pairs, F1, F2)."""
import itertools

import numpy as np
import pandas as pd

from . import config, figs, load, stats, tables

RUN_NAME = {"s0": "run1", "s1000": "run2", "pooled": "pooled"}


def score_matrix(p, domain, session, run):
    """Per-problem score vector (sorted by problem); run 'pooled' averages both runs if both exist."""
    sub = p[(p.domain == domain) & (p.session == session)]
    if run == "pooled":
        runs = sorted(sub.run.unique())
        if len(runs) < 2:
            return None
        w = sub.pivot_table(index="problem", columns="run", values="score")
        return w.mean(axis=1).sort_index()
    sub = sub[sub.run == run]
    return None if sub.empty else sub.set_index("problem").score.sort_index()


def majority(p, domain, session, run):
    sub = p[(p.domain == domain) & (p.session == session) & (p.run == run)]
    return None if sub.empty else sub.set_index("problem").majority.sort_index()


def t1(p, sessions):
    rows = []
    for domain in config.DOMAINS:
        for run in ("s0", "s1000", "pooled"):
            block = []
            for s in [x for x in sessions if x.domain == domain]:
                e, b = score_matrix(p, domain, s.name, run), score_matrix(p, domain, "baseline", run)
                row = {"domain": domain, "editor": s.editor, "session": s.name, "repeat": s.repeat,
                       "run": RUN_NAME[run]}
                if e is None or b is None:
                    rows.append({**row, "status": "not run"})
                    continue
                d = (e - b).values
                bs = stats.paired_bootstrap(d)
                row.update({"status": "ok", "score": e.mean(), "baseline": b.mean(), "diff": bs["mean"],
                            "lo": bs["lo"], "hi": bs["hi"], "p": bs["p"]})
                if run != "pooled":
                    me, mb = majority(p, domain, s.name, run), majority(p, domain, "baseline", run)
                    bc, cb = int((~mb & me).sum()), int((mb & ~me).sum())
                    row.update({"maj_gain": bc, "maj_loss": cb, "mcnemar_p": stats.mcnemar_exact(bc, cb)})
                block.append(row)
            if block:
                for r, h in zip(block, stats.holm([r["p"] for r in block])):
                    r["p_holm"] = h
            rows += block
    df = pd.DataFrame(rows)
    rep = {}
    for name, g in df[df.status == "ok"].groupby("session"):
        r = g.set_index("run")
        if {"run1", "run2"} <= set(r.index):
            a, b = r.loc["run1"], r.loc["run2"]
            rep[name] = bool(np.sign(a["diff"]) == np.sign(b["diff"]) and (a.lo > 0 or a.hi < 0)
                             and (b.lo > 0 or b.hi < 0))
    df["replicated"] = df.session.map(rep)
    return df


def t2(p, sessions, samples):
    rows = []
    models = [("baseline", "baseline")] + [(s.name, s.editor) for s in sessions]
    for domain in config.DOMAINS:
        base1 = score_matrix(p, domain, "baseline", "s0")
        for name, editor in models:
            if name != "baseline" and next(s for s in sessions if s.name == name).domain != domain:
                continue
            a, b = score_matrix(p, domain, name, "s0"), score_matrix(p, domain, name, "s1000")
            row = {"domain": domain, "model": editor, "session": name}
            for run, v in (("run1", a), ("run2", b)):
                if v is not None:
                    row[f"{run}_score"] = v.mean()
                    sm = samples[(samples.domain == domain) & (samples.session == name) &
                                 (samples.run == ("s0" if run == "run1" else "s1000"))]
                    row[f"{run}_sample_sd"] = sm.groupby("sample").correct.mean().std(ddof=1)
            if a is not None and b is not None:
                bs = stats.paired_bootstrap((b - a).values)
                row.update({"run2_minus_run1": bs["mean"], "lo": bs["lo"], "hi": bs["hi"],
                            "pearson_problem": stats.pearson(a, b)})
            if name != "baseline" and a is not None and base1 is not None:
                row["mde_run1"] = stats.mde((a - base1).values)
            rows.append(row)
    return pd.DataFrame(rows)


def t3(p, sessions):
    rows = []
    for domain in config.DOMAINS:
        eds = sorted({s.editor for s in sessions if s.domain == domain}, key=config.EDITORS.index)
        for e1, e2 in itertools.combinations(eds, 2):
            s1 = [s.name for s in sessions if s.domain == domain and s.editor == e1]
            s2 = [s.name for s in sessions if s.domain == domain and s.editor == e2]
            for run in ("s0", "s1000", "pooled"):
                v1 = [score_matrix(p, domain, n, run) for n in s1]
                v2 = [score_matrix(p, domain, n, run) for n in s2]
                v1, v2 = [v for v in v1 if v is not None], [v for v in v2 if v is not None]
                if not v1 or not v2:
                    continue
                m1, m2 = pd.concat(v1, axis=1).mean(axis=1), pd.concat(v2, axis=1).mean(axis=1)
                bs = stats.paired_bootstrap((m1 - m2).values)
                row = {"domain": domain, "a": e1, "b": e2, "run": RUN_NAME[run], "sessions_a": len(v1),
                       "sessions_b": len(v2), "a_minus_b": bs["mean"], "lo": bs["lo"], "hi": bs["hi"], "p": bs["p"]}
                if len(v1) >= 2 and len(v2) >= 2:
                    beats = all(x.mean() > y.mean() for x in v1 for y in v2)
                    loses = all(x.mean() < y.mean() for x in v1 for y in v2)
                    ci = bs["lo"] > 0 or bs["hi"] < 0
                    row["preregistered_rule"] = ("a better" if beats and ci else "b better" if loses and ci
                                                 else "no call")
                else:
                    row["preregistered_rule"] = "needs 2 sessions each"
                rows.append(row)
    return pd.DataFrame(rows)


def by_level(p, sessions):
    rows = []
    for s in [x for x in sessions if x.domain == "math"]:
        for run in ("s0", "pooled"):
            e, b = score_matrix(p, "math", s.name, run), score_matrix(p, "math", "baseline", run)
            if e is None or b is None:
                continue
            meta = p[(p.domain == "math") & (p.session == "baseline")].drop_duplicates("problem").set_index("problem")
            for kind in ("level", "subject"):
                for val, ids in meta.groupby(kind).groups.items():
                    ids = sorted(ids)
                    bs = stats.paired_bootstrap((e[ids] - b[ids]).values)
                    rows.append({"editor": s.editor, "session": s.name, "run": RUN_NAME[run], "by": kind,
                                 "group": val, "n": len(ids), "baseline": b[ids].mean(), "score": e[ids].mean(),
                                 "diff": bs["mean"], "lo": bs["lo"], "hi": bs["hi"]})
    return pd.DataFrame(rows)


def fig_runs(t2df):
    fig, axes = figs.plt.subplots(1, 2, figsize=(7, 3.2))
    for ax, domain in zip(axes, config.DOMAINS):
        d = t2df[t2df.domain == domain].dropna(subset=["run1_score", "run2_score"])
        for _, r in d.iterrows():
            ax.scatter(r.run1_score * 100, r.run2_score * 100, color=figs.COLOR[r.model], s=40,
                       label=figs.NAME[r.model])
        lim = [0, 60] if domain == "math" else [20, 35]
        ax.plot(lim, lim, color="#bbbbbb", lw=0.8, zorder=0)
        ax.set(xlim=lim, ylim=lim, xlabel="Run 1 (seed 0), %", ylabel="Run 2 (seed 1000), %",
               title="MATH-500" if domain == "math" else "HumanEval+")
    axes[0].legend(frameon=False, fontsize=8)
    figs.save(fig, "F1_runs_scatter")


def fig_level(lv):
    d = lv[(lv.by == "level") & (lv.run == "run1")]
    if d.empty:
        return
    fig, ax = figs.plt.subplots(figsize=(6, 3))
    levels = sorted(d.group.unique())
    eds = [e for e in config.EDITORS if e in set(d.editor)]
    w = 0.8 / (len(eds) + 1)
    base = d.drop_duplicates("group").set_index("group").baseline
    x = np.arange(len(levels))
    ax.bar(x - 0.4 + w / 2, [base[l] * 100 for l in levels], w, color=figs.COLOR["baseline"], label="Baseline")
    for i, e in enumerate(eds, 1):
        g = d[d.editor == e].groupby("group").agg(score=("score", "mean"))
        ax.bar(x - 0.4 + w / 2 + i * w, [g.score[l] * 100 for l in levels], w, color=figs.COLOR[e], label=figs.NAME[e])
    ax.set(xticks=x, xticklabels=[f"Level {l}" for l in levels], ylabel="Accuracy, %",
           title="MATH-500 accuracy by level (run 1)")
    ax.legend(frameon=False, fontsize=8, ncol=4)
    figs.save(fig, "F2_math_by_level")


def run(sessions=None):
    sessions = sessions or config.SESSIONS
    smp = load.samples() if sessions is config.SESSIONS else load.samples(sessions=sessions)
    p = load.problems(smp)
    a = tables.write(t1(p, sessions), "T1_outcomes", "Paired bootstrap over problems (10,000, seed 0); Holm within domain and run. run1 = primary.")
    b = tables.write(t2(p, sessions, smp), "T2_measurement", "Run-to-run spread; mde_run1 = minimum detectable difference (alpha .05, power .8).")
    tables.write(t3(p, sessions), "T3_editor_pairs")
    lv = tables.write(by_level(p, sessions), "T1b_math_by_level_subject")
    fig_runs(b)
    fig_level(lv)
    return a


if __name__ == "__main__":
    df = run()
    print(df[["domain", "editor", "run", "score", "baseline", "diff", "lo", "hi", "p_holm", "mcnemar_p", "replicated"]].round(4).to_string())
