"""B: how answers changed (T4 completion, T5 transitions, T6 loops, T7 markers, F3-F5)."""
import numpy as np
import pandas as pd

from . import config, figs, load, tables

RUN_NAME = {"s0": "run1", "s1000": "run2"}


def completion(smp):
    rows = []
    for (domain, run, session, editor), g in smp.groupby(["domain", "run", "session", "editor"]):
        fin = g.state == "finished"
        rows.append({"domain": domain, "run": RUN_NAME[run], "editor": editor, "session": session, "n": len(g),
                     "accuracy": g.correct.mean(), "finished": fin.mean(),
                     "cut_thinking": (g.state == "cut_think").mean(), "cut_answering": (g.state == "cut_answer").mean(),
                     "acc_finished": g[fin].correct.mean() if fin.any() else np.nan,
                     "finished_wrong": (fin & ~g.correct).mean(), "cut_correct": (~fin & g.correct).mean(),
                     "cut_answer_graded_wrong": ((g.state == "cut_answer") & (g.status == "wrong")).mean()})
    df = pd.DataFrame(rows)
    out = []
    for _, r in df.iterrows():
        b = df[(df.domain == r.domain) & (df.run == r.run) & (df.editor == "baseline")]
        if r.editor != "baseline" and len(b):
            b = b.iloc[0]
            f0, f1, a0, a1 = b.finished, r.finished, b.acc_finished, r.acc_finished
            r = r.copy()
            r["gain"] = r.accuracy - b.accuracy
            r["gain_from_finishing"] = 0.5 * (f1 - f0) * (a0 + a1)
            r["gain_from_accuracy_when_finished"] = 0.5 * (a1 - a0) * (f0 + f1)
            r["gain_from_cut_correct"] = r.cut_correct - b.cut_correct
        out.append(r)
    return pd.DataFrame(out)


def problem_class(g):
    if g.correct.mean() > 0.5:
        return "correct"
    if (g.state != "finished").mean() > 0.5:
        return "unfinished"
    return "wrong"


def classes(smp):
    return (smp.groupby(["domain", "run", "session", "editor", "problem"]).apply(problem_class, include_groups=False)
            .rename("cls").reset_index())


def transitions(cls):
    rows = []
    for (domain, run), g in cls.groupby(["domain", "run"]):
        base = g[g.session == "baseline"].set_index("problem").cls
        for (session, editor), e in g[g.session != "baseline"].groupby(["session", "editor"]):
            e = e.set_index("problem").cls
            ct = pd.crosstab(base.reindex(e.index), e)
            for a in ("correct", "unfinished", "wrong"):
                for b in ("correct", "unfinished", "wrong"):
                    rows.append({"domain": domain, "run": RUN_NAME[run], "editor": editor, "session": session,
                                 "baseline": a, "edited": b,
                                 "problems": int(ct.loc[a, b]) if a in ct.index and b in ct.columns else 0})
    return pd.DataFrame(rows)


def loops(smp):
    rows = []
    for (domain, run, session, editor, state), g in smp[smp.state != "finished"].groupby(
            ["domain", "run", "session", "editor", "state"]):
        lp = g[g.loop]
        rows.append({"domain": domain, "run": RUN_NAME[run], "editor": editor, "session": session, "state": state,
                     "cut_samples": len(g), "loop_share": g.loop.mean(),
                     "period_median_chars": lp.loop_period.median() if len(lp) else np.nan,
                     "onset_median_chars": lp.loop_onset.median() if len(lp) else np.nan,
                     "onset_median_share_of_text": (lp.loop_onset / lp.raw_chars).median() if len(lp) else np.nan,
                     "distinct4_median": g.distinct4.median()})
    fin = smp[smp.state == "finished"].groupby(["domain", "run", "session", "editor"]).distinct4.median()
    df = pd.DataFrame(rows)
    d4 = smp.groupby(["domain", "run", "session", "editor"]).distinct4.median().rename("distinct4_all").reset_index()
    d4["distinct4_finished"] = d4.set_index(["domain", "run", "session", "editor"]).index.map(fin)
    d4["run"] = d4.run.map(RUN_NAME)
    return df, d4


def markers(smp):
    cols = [c for c in smp.columns if c.startswith("m_")]
    rows = []
    for (domain, run, session, editor), g in smp.groupby(["domain", "run", "session", "editor"]):
        row = {"domain": domain, "run": RUN_NAME[run], "editor": editor, "session": session}
        words = g.words.clip(lower=1)
        for c in cols:
            row[f"{c[2:]}_per_answer"] = g[c].mean()
            row[f"{c[2:]}_per_1k_words"] = (g[c] / words * 1000).mean()
        fin = g[g.state == "finished"]
        for c in cols:
            row[f"{c[2:]}_per_finished_answer"] = fin[c].mean() if len(fin) else np.nan
        row["think_chars_finished_median"] = fin.think_chars.median() if len(fin) else np.nan
        row["tokens_finished_median"] = fin.tokens.median() if len(fin) else np.nan
        if domain == "coding":
            f = g[g.state == "finished"]
            row.update({"starts_with_fence": f.c_starts_with_fence.astype(bool).mean(),
                        "starts_with_here": f.c_starts_with_here.astype(bool).mean(),
                        "blocks_0": (f.c_blocks == 0).mean(), "blocks_1": (f.c_blocks == 1).mean(),
                        "blocks_2plus": (f.c_blocks >= 2).mean(), "prose_chars_median": f.c_prose_chars.median(),
                        "code_chars_median": f.c_code_chars.median(),
                        "no_code": (g.status == "no_code").mean(), "syntax_error": (g.status == "syntax_error").mean(),
                        "test_failure": (g.status == "test_failure").mean(), "timeout": (g.status == "timeout").mean()})
        rows.append(row)
    return pd.DataFrame(rows)


def status_breakdown(smp):
    t = smp.groupby(["domain", "run", "editor", "session", "state", "status"]).size().rename("samples").reset_index()
    t["run"] = t.run.map(RUN_NAME)
    return t


def fig_decomposition(c):
    d = c[(c.run == "run1")]
    fig, axes = figs.plt.subplots(1, 2, figsize=(7.5, 3))
    for ax, domain in zip(axes, config.DOMAINS):
        g = d[d.domain == domain].set_index("session").reindex(figs.sessions_in_order(domain)).dropna(subset=["n"])
        x = np.arange(len(g))
        parts = [("finished correct", g.finished * g.acc_finished, "#4C9F70"),
                 ("finished wrong", g.finished_wrong, "#E07B5F"),
                 ("cut, graded correct", g.cut_correct, "#A6D8B8"),
                 ("cut while answering", g.cut_answering - (g.cut_correct - 0), "#F2C14E"),
                 ("cut while thinking", g.cut_thinking, "#BDBDBD")]
        bottom = np.zeros(len(g))
        # cut_correct can come from either cut state; show it once and remove it from cut-while-answering only
        for label, v, col in parts:
            v = np.clip(v.values, 0, None)
            ax.bar(x, v * 100, bottom=bottom * 100, color=col, label=label, width=0.65)
            bottom += v
        ax.set(xticks=x, xticklabels=[figs.label(e) for e in g.index], ylabel="% of samples", ylim=(0, 100),
               title="MATH-500" if domain == "math" else "HumanEval+")
        ax.tick_params(axis="x", labelsize=7)
    axes[1].legend(frameon=False, fontsize=7, bbox_to_anchor=(1, 1), loc="upper left")
    figs.save(fig, "F3_completion")


def fig_lengths(smp):
    fig, axes = figs.plt.subplots(1, 2, figsize=(7.5, 3))
    for ax, domain in zip(axes, config.DOMAINS):
        d = smp[(smp.domain == domain) & (smp.run == "s0")]
        for name in figs.sessions_in_order(domain):
            t = np.sort(d[d.session == name].tokens.values)
            if len(t):
                ax.plot(t, np.arange(1, len(t) + 1) / len(t), color=figs.color(name), ls=figs.style(name), label=figs.label(name))
        ax.set(xscale="log", xlabel="tokens per answer", ylabel="cumulative share",
               title="MATH-500" if domain == "math" else "HumanEval+")
    axes[0].legend(frameon=False, fontsize=7)
    figs.save(fig, "F4_lengths")


def fig_loops(smp):
    d = smp[(smp.domain == "math") & (smp.run == "s0") & smp.loop]
    fig, ax = figs.plt.subplots(figsize=(4.5, 3))
    for name in figs.sessions_in_order("math"):
        v = (d[d.session == name].loop_onset / 1000).values
        if len(v):
            ax.hist(v, bins=np.linspace(0, 120, 41), histtype="step", color=figs.color(name), ls=figs.style(name), label=figs.label(name))
    ax.set(xlabel="loop onset (thousand characters)", ylabel="cut answers", title="Where loops start (MATH-500, run 1)")
    ax.legend(frameon=False, fontsize=7)
    figs.save(fig, "F5_loops")


def run(smp=None):
    smp = load.samples() if smp is None else smp
    c = tables.write(completion(smp), "T4_completion",
                     "finished = finish_reason stop. accuracy = finished*acc_finished + cut_correct. Gain split by Shapley averaging.")
    cls = classes(smp)
    cls.to_csv(config.out("data", "problem_classes.csv"), index=False)
    tables.write(transitions(cls), "T5_transitions", "Problem class by majority of 3 samples: correct; unfinished (most samples cut); wrong.")
    lp, d4 = loops(smp)
    tables.write(lp, "T6_loops", "Verbatim loop at the end of the cut region (thinking or answer).")
    tables.write(d4, "T6b_distinct4", "Median distinct 4-gram ratio over the last 2,000 words (pre-registered).")
    tables.write(markers(smp), "T7_markers")
    tables.write(status_breakdown(smp), "T7b_status_by_state")
    fig_decomposition(c)
    fig_lengths(smp)
    fig_loops(smp)
    return c


if __name__ == "__main__":
    c = run()
    print(c[["domain", "run", "editor", "accuracy", "finished", "cut_thinking", "cut_answering", "acc_finished",
             "cut_correct", "gain", "gain_from_finishing", "gain_from_accuracy_when_finished", "gain_from_cut_correct"]].round(3).to_string())
