"""Figures for the repository README, light and dark.

Reads only the tracked tables in results/tables/, so it runs from a fresh clone:

    python -m analysis.readme_figs

Writes results/figures/readme/<name>-light.svg and <name>-dark.svg for
hero, forest, decomposition, layers and kl. Text is stored as paths, so the
figures look the same whatever fonts the reader has.

Colours come from a validated categorical palette (first three slots pass the
colour-blind and normal-vision separation checks on both GitHub surfaces):
blue = correct / finishing, orange = finished but wrong / accuracy loss,
aqua = cut while answering, grey = cut while thinking.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
OUT = ROOT / "results" / "figures" / "readme"

EDITORS = ["sonnet", "opus", "fable"]
NAME = {"sonnet": "Sonnet 5.5", "opus": "Opus 5.5", "fable": "Fable 5.2"}

THEMES = {
    "light": {"page": "#ffffff", "text": "#1f2328", "muted": "#59636e", "grid": "#d1d9e0",
              "band": "#eef1f4", "blue": "#257de0", "orange": "#f47230", "aqua": "#00b894",
              "grey": "#a8b0b8", "on_blue": "#ffffff"},
    "dark": {"page": "#0d1117", "text": "#e6edf3", "muted": "#9198a1", "grid": "#3d444d",
             "band": "#1c2128", "blue": "#338ced", "orange": "#e76624", "aqua": "#00a888",
             "grey": "#57606a", "on_blue": "#ffffff"},
}


def _table(name):
    return pd.read_csv(TABLES / f"{name}.csv")


# ---------------------------------------------------------------- data

def hero_data():
    """MATH-500 run 1: share of answers in each outcome, baseline to round 2.

    Answers cut at the limit but graded correct are counted as correct and taken
    out of 'cut while answering', so the four shares sum to one.
    """
    t4 = _table("T4_completion")
    t4 = t4[(t4.domain == "math") & (t4.run == "run1")].set_index("editor")
    t21 = _table("T21_rounds_completion")
    r2 = t21[(t21.domain == "math") & (t21.run == "run1") & (t21.model == "round2")].iloc[0]

    rows = []
    for key, label in [("baseline", "Baseline")] + [(e, NAME[e]) for e in EDITORS]:
        r = t4.loc[key]
        rows.append((label, r.accuracy, r.finished * (1 - r.acc_finished),
                     r.cut_answering - r.cut_correct, r.cut_thinking))
    rows.append(("Fable 5.2 round 2", r2.accuracy, r2.finished * (1 - r2.acc_finished),
                 r2.cut_answer - r2.cut_correct, r2.cut_think))
    return pd.DataFrame(rows, columns=["model", "correct", "finished_wrong", "cut_answering",
                                       "cut_thinking"])


def forest_data():
    """Edited minus baseline, in points, with the bootstrap 95% CI, both runs."""
    t1 = _table("T1_outcomes")
    t1 = t1[(t1.repeat == 1) & t1.run.isin(["run1", "run2"])]
    out = t1[["domain", "editor", "run"]].copy()
    for c in ["diff", "lo", "hi"]:
        out[c] = t1[c] * 100
    return out.reset_index(drop=True)


def decomposition_data():
    """Shapley split of the run-1 MATH-500 gain, in points."""
    t4 = _table("T4_completion")
    t4 = t4[(t4.domain == "math") & (t4.run == "run1") & t4.editor.isin(EDITORS)]
    out = pd.DataFrame({
        "editor": t4.editor,
        "finishing": t4.gain_from_finishing * 100,
        "accuracy": t4.gain_from_accuracy_when_finished * 100,
        "cut": t4.gain_from_cut_correct * 100,
        "total": t4.gain * 100,
    })
    return out.set_index("editor").loc[EDITORS].reset_index()


def layers_data():
    """Edited tensors by session and layer; round 2 rows mark tensors it changed."""
    t12 = _table("T12_anatomy")
    rows = pd.DataFrame({
        "session": t12.session.str.replace("-r1", "", regex=False),
        "layer": t12.layer.astype(int),
        "kind": t12.module.map(lambda m: "mlp" if m.startswith("mlp") else "attn"),
        "changed": t12.changed.astype("Int64"),
    })
    t24 = _table("T24_rounds_anatomy")
    r2 = t24[(t24.session == "fable-math-r1-round2") & (t24.in_round2)]
    extra = pd.DataFrame({
        "session": "fable-math R2",
        "layer": r2.tensor.str.extract(r"layers\.(\d+)\.")[0].astype(int),
        "kind": r2.tensor.map(lambda t: "mlp" if ".mlp." in t else "attn"),
        "changed": pd.array([pd.NA] * len(r2), dtype="Int64"),
    })
    return pd.concat([rows, extra], ignore_index=True)


def kl_data():
    """Teacher-forced KL(original || edited) on baseline math texts."""
    t11 = _table("T11_mechanism")
    t11 = t11[(t11.text_kind == "own") & (t11.text_domain == "math")
              & t11.session.str.endswith("-math-r1")]
    piv = t11.pivot_table(index="session", columns="positions", values="kl")
    out = pd.DataFrame({
        "editor": [s.split("-")[0] for s in piv.index],
        "away": piv["other_positions"].values,
        "before_wait": piv["next_wait"].values,
    })
    return out.set_index("editor").loc[EDITORS].reset_index()


# ---------------------------------------------------------------- drawing

def _style(th):
    plt.rcParams.update({
        "svg.fonttype": "path", "font.family": "DejaVu Sans", "font.size": 11,
        "text.color": th["text"], "axes.labelcolor": th["text"], "axes.edgecolor": th["grid"],
        "xtick.color": th["muted"], "ytick.color": th["muted"],
        "xtick.labelcolor": th["text"], "ytick.labelcolor": th["text"],
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none",
        "savefig.transparent": True, "legend.frameon": False, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.15, "svg.hashsalt": "readme",
    })


def _hero(th):
    d = hero_data()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = range(len(d))
    parts = [("correct", "Correct", th["blue"]), ("finished_wrong", "Finished, wrong", th["orange"]),
             ("cut_answering", "Cut while answering", th["aqua"]),
             ("cut_thinking", "Cut while thinking", th["grey"])]
    bottom = [0.0] * len(d)
    for col, label, color in parts:
        vals = d[col] * 100
        ax.bar(x, vals, bottom=bottom, width=0.62, color=color, label=label,
               edgecolor=th["page"], linewidth=1.5, zorder=3)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.axhspan(33.4, 39.6, color=th["band"], linewidth=0, zorder=0.5)
    for edge in (33.4, 39.6):
        ax.axhline(edge, color=th["muted"], linewidth=0.8, zorder=3.5)
    for level in (48.6, 55.4):
        ax.axhline(level, color=th["muted"], linestyle=(0, (4, 3)), linewidth=1.2, zorder=3.5)
    ax.text(len(d) - 0.35, 80, "Unedited model,\nonly the decoding changed:", va="center", ha="left",
            fontsize=9.5, color=th["text"])
    ax.text(len(d) - 0.35, 54.0, "made to answer at the\nlimit 55.4% (Hong & Jang)", va="bottom", ha="left",
            fontsize=9.5, color=th["muted"])
    ax.text(len(d) - 0.35, 36.5, "stopped early\n33.4–39.6% (Yang et al.)",
            va="center", ha="left", fontsize=9.5, color=th["muted"])
    ax.text(len(d) - 0.35, 48.6, "thinking off 48.6% (Yang et al.)", va="center", ha="left", fontsize=9.5,
            color=th["muted"])
    between_lines = {"Fable 5.2": 52.9, "Fable 5.2 round 2": 54.3}       # tops of labels that a dashed line would cross
    for i, acc in enumerate(d.correct * 100):
        if acc >= 12:
            ax.text(i, between_lines.get(d.model[i], acc - 2.5), f"{acc:.1f}%", ha="center", va="top", fontsize=12,
                    fontweight="bold", color=th["on_blue"], zorder=4)
        else:
            ax.text(i, acc + 1.5, f"{acc:.1f}%", ha="center", va="bottom", fontsize=12,
                    fontweight="bold", color=th["text"], zorder=4)
    ax.set_xticks(list(x), [m.replace(" round 2", "\nround 2") for m in d.model])
    ax.set_xlim(-0.5, len(d) - 0.4)
    ax.set_ylim(0, 100)
    ax.set_ylabel("MATH-500 answers (%)")
    ax.tick_params(axis="x", length=0)
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.02), fontsize=10,
              handlelength=1, columnspacing=1.4)
    return fig


def _forest(th):
    d = forest_data()
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.9), sharey=True,
                             gridspec_kw={"width_ratios": [1.25, 1]})
    for ax, (dom, title, xlim) in zip(axes, [("math", "MATH-500", (-3, 55)),
                                            ("coding", "HumanEval+", (-9, 12))]):
        if dom == "coding":
            ax.axvspan(-5, 5, color=th["band"], zorder=0)
            ax.text(0, 2.62, "below detection limit (~5 pts)", ha="center", fontsize=9,
                    color=th["muted"])
        ax.axvline(0, color=th["grid"], linewidth=1, zorder=1)
        for i, e in enumerate(EDITORS):
            for run, off, face in [("run1", 0.14, th["blue"]), ("run2", -0.14, "none")]:
                r = d[(d.domain == dom) & (d.editor == e) & (d.run == run)].iloc[0]
                y = len(EDITORS) - 1 - i + off
                ax.plot([r.lo, r.hi], [y, y], color=th["blue"], linewidth=2, zorder=2,
                        solid_capstyle="round")
                ax.plot(r["diff"], y, "o", markersize=8, markerfacecolor=face,
                        markeredgecolor=th["blue"], markeredgewidth=2, zorder=3,
                        label={"run1": "Run 1 (seed 0)", "run2": "Run 2 (seed 1000)"}[run]
                        if i == 0 else None)
        ax.set_xlim(*xlim)
        ax.set_title(title, fontsize=11.5, loc="left", color=th["text"])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(EDITORS)), [NAME[e] for e in reversed(EDITORS)])
    axes[0].set_ylim(-0.6, 2.9)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="lower left",
               bbox_to_anchor=(0.12, 1.0), fontsize=10, handletextpad=0.3)
    fig.supxlabel("Edited − baseline (points, 95% CI)", fontsize=11, y=-0.04)
    fig.subplots_adjust(wspace=0.12)
    return fig


def _decomposition(th):
    d = decomposition_data()
    fig, ax = plt.subplots(figsize=(9, 2.6))
    ys = list(range(len(d)))[::-1]
    ax.barh(ys, d.finishing, height=0.5, color=th["blue"], label="More answers finish",
            zorder=3)
    ax.barh(ys, d.accuracy, height=0.5, color=th["orange"],
            label="Accuracy of finished answers", zorder=3)
    for y, r in zip(ys, d.itertuples()):
        ax.text(r.finishing + 0.8, y, f"+{r.finishing:.1f}", va="center", fontsize=10.5,
                color=th["text"])
        ax.text(r.accuracy - 0.8, y, f"{r.accuracy:.1f}".replace("-", "−"), va="center", ha="right", fontsize=10.5,
                color=th["text"])
        ax.text(64, y + 0.1, f"net {r.total:+.1f}".replace("-", "−"), va="bottom", ha="left",
                fontsize=10.5, fontweight="bold", color=th["text"])
        ax.text(64, y - 0.08, f"incl. {r.cut:+.1f} cut, graded correct", va="top", ha="left",
                fontsize=8.5, color=th["muted"])
    ax.axvline(0, color=th["muted"], linewidth=1, zorder=4)
    ax.set_yticks(ys, [NAME[e] for e in d.editor])
    ax.set_xlim(-16, 82)
    ax.set_xlabel("Contribution to the MATH-500 gain (points, run 1)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=10, handlelength=1)
    return fig


def _layers(th):
    d = layers_data()
    order = [("sonnet-math", "Sonnet 5.5 · math"), ("opus-math", "Opus 5.5 · math"),
             ("fable-math", "Fable 5.2 · math"), ("fable-math R2", "Fable 5.2 · math, round 2"),
             ("sonnet-coding", "Sonnet 5.5 · coding"), ("opus-coding", "Opus 5.5 · coding"),
             ("fable-coding", "Fable 5.2 · coding")]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ypos = {}
    y = 0
    for i, (s, _) in enumerate(order):
        if s == "sonnet-coding":
            y += 0.6
        ypos[s] = -y
        y += 1
    for layer in range(24):
        ax.axvline(layer, color=th["grid"], linewidth=0.5, zorder=0)
    for s, label in order:
        sub = d[d.session == s]
        for kind, marker, face, size in [("mlp", "s", th["text"], 9), ("attn", "o", "none", 17)]:
            k = sub[sub.kind == kind].drop_duplicates("layer")
            ax.plot(k.layer, [ypos[s]] * len(k), linestyle="none", marker=marker, markersize=size,
                    markerfacecolor=face, markeredgecolor=th["text"], markeredgewidth=1.8,
                    zorder=3)
        total = sub.changed.dropna().sum()
        note = f"{int(total):,} weights" if total else "added on top of round 1"
        ax.text(24.2, ypos[s], note, va="center", fontsize=9.5, color=th["muted"])
    ax.plot([], [], "s", color=th["text"], markersize=9, linestyle="none", label="MLP")
    ax.plot([], [], "o", markerfacecolor="none", markeredgecolor=th["text"], markersize=9,
            markeredgewidth=1.8, linestyle="none", label="Attention (o_proj)")
    ax.set_yticks(list(ypos.values()), [lab for _, lab in order])
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlim(-0.7, 23.7)
    ax.set_xlabel("Decoder layer (0–23)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=10)
    return fig


def _kl(th):
    d = kl_data()
    fig, ax = plt.subplots(figsize=(9, 3.2))
    xs = range(len(d))
    w = 0.34
    ax.bar([x - w / 2 for x in xs], d.away, width=w, color=th["grey"], edgecolor=th["page"],
           linewidth=1.5,
           label="Away from stopping points", zorder=3)
    ax.bar([x + w / 2 for x in xs], d.before_wait, width=w, color=th["blue"], edgecolor=th["page"],
           linewidth=1.5,
           label='Right before "Wait"', zorder=3)
    for x, r in zip(xs, d.itertuples()):
        ax.text(x - w / 2, r.away * 1.25, f"{r.away:.3f}", ha="center", fontsize=10,
                color=th["text"])
        ax.text(x + w / 2, r.before_wait * 1.25, f"{r.before_wait:.2f}", ha="center",
                fontsize=10, color=th["text"])
    ax.set_yscale("log")
    ax.set_ylim(0.002, 40)
    ax.set_yticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
    ax.minorticks_off()
    ax.set_xticks(list(xs), [NAME[e] for e in d.editor])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Mean KL, original → edited")
    ax.grid(axis="y", color=th["grid"], linewidth=0.5, zorder=0)
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=10, handlelength=1)
    return fig


DRAW = {"hero": _hero, "forest": _forest, "decomposition": _decomposition,
        "layers": _layers, "kl": _kl}


def render_all(outdir=OUT):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for theme, th in THEMES.items():
        with plt.rc_context():
            _style(th)
            for name, draw in DRAW.items():
                fig = draw(th)
                p = outdir / f"{name}-{theme}.svg"
                fig.savefig(p, metadata={"Date": None})
                plt.close(fig)
                paths.append(p)
    return paths


if __name__ == "__main__":
    for p in render_all():
        print(p.relative_to(ROOT))
