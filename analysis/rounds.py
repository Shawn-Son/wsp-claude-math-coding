"""Round 2 (continued editing): tables T20-T27 and figure F11. Plan: docs/analysis-plan.md, addition of 2026-12-06;
T27 (cross-seed control) is exploratory, added after the results were seen.

A round-2 session is a line of analysis/sessions.json with "round": 2 and "parent". It is compared with its
parent (round 1) and with the baseline; nothing here feeds the round-1 tables.

python -m analysis.rounds
"""
import json

import numpy as np
import pandas as pd

from . import config, figs, load, stats, tables

RUN_NAME = {"s0": "run1", "s1000": "run2", "pooled": "pooled"}
STATES = ["correct", "finished_wrong", "cut_answer", "cut_think"]
MARKERS = ["m_wait", "m_alternatively", "m_let_me_check", "m_hmm"]


def pairs():
    by_name = {s.name: s for s in config.ALL_SESSIONS}
    return [(by_name[s.parent], s) for s in config.ALL_SESSIONS if s.round == 2]


def samples(rebuild=False):
    path = config.out("data", "samples_rounds.csv")
    if path.exists() and not rebuild:
        return pd.read_csv(path, keep_default_na=False, na_values=[""], dtype={"level": str, "subject": str})
    sessions = sorted({s for pair in pairs() for s in pair}, key=lambda s: s.name)
    df = load.build_samples(sessions)
    df.to_csv(path, index=False)
    return df


def scores(p, domain, session, run):
    sub = p[(p.domain == domain) & (p.session == session)]
    if run == "pooled":
        if sub.run.nunique() < 2:
            return None
        return sub.pivot_table(index="problem", columns="run", values="score").mean(axis=1).sort_index()
    sub = sub[sub.run == run]
    return None if sub.empty else sub.set_index("problem").score.sort_index()


def t20(p):
    """Accuracy by round and run; round 2 minus round 1 is the main result, in run 1."""
    rows = []
    for parent, child in pairs():
        for run in ("s0", "s1000", "pooled"):
            b, r1, r2 = (scores(p, child.domain, n, run) for n in ("baseline", parent.name, child.name))
            row = {"domain": child.domain, "session": child.name, "run": RUN_NAME[run]}
            if r1 is None or r2 is None:
                rows.append({**row, "status": "not run"})
                continue
            d = stats.paired_bootstrap((r2 - r1).values)
            db = stats.paired_bootstrap((r2 - b).values)
            row.update({"status": "ok", "baseline": b.mean(), "round1": r1.mean(), "round2": r2.mean(),
                        "r2_minus_r1": d["mean"], "lo": d["lo"], "hi": d["hi"], "p": d["p"],
                        "mde": stats.mde((r2 - r1).values),
                        "r2_minus_baseline": db["mean"], "b_lo": db["lo"], "b_hi": db["hi"]})
            if run != "pooled":
                m = p[(p.domain == child.domain) & (p.run == run)].pivot_table(
                    index="problem", columns="session", values="majority", aggfunc="first").astype(bool)
                gain = int((~m[parent.name] & m[child.name]).sum())
                loss = int((m[parent.name] & ~m[child.name]).sum())
                row.update({"maj_gain": gain, "maj_loss": loss, "mcnemar_p": stats.mcnemar_exact(gain, loss)})
            rows.append(row)
    df = pd.DataFrame(rows)
    rep = {}
    for name, g in df[df.status == "ok"].groupby("session"):
        r = g.set_index("run")
        if {"run1", "run2"} <= set(r.index):
            rep[name] = bool(all((r.loc[k].lo > 0 or r.loc[k].hi < 0) for k in ("run1", "run2"))
                             and np.sign(r.loc["run1"].r2_minus_r1) == np.sign(r.loc["run2"].r2_minus_r1))
    df["replicated"] = df.session.map(rep)
    return df


def parts(smp, domain, session, run):
    d = smp[(smp.domain == domain) & (smp.session == session) & (smp.run == run)]
    if d.empty:
        return None
    fin = d.state == "finished"
    return {"n": len(d), "accuracy": d.correct.mean(), "finished": fin.mean(),
            "acc_finished": d.correct[fin].mean() if fin.any() else 0.0,
            "cut_correct": (d.correct & ~fin).mean(), "cut_think": (d.state == "cut_think").mean(),
            "cut_answer": (d.state == "cut_answer").mean(), "tokens": d.tokens.mean()}


def t21(smp):
    """accuracy = finished x accuracy among finished + cut answers graded correct; Shapley split of the change."""
    rows = []
    for parent, child in pairs():
        for run in config.RUN_SEEDS:
            a, b = parts(smp, child.domain, parent.name, run), parts(smp, child.domain, child.name, run)
            base = parts(smp, child.domain, "baseline", run)
            if a is None or b is None:
                continue
            for name, x in (("baseline", base), ("round1", a), ("round2", b)):
                rows.append({"domain": child.domain, "session": child.name, "run": RUN_NAME[run], "model": name, **x})
            rows[-1].update({
                "gain": b["accuracy"] - a["accuracy"],
                "from_finishing": (b["finished"] - a["finished"]) * (a["acc_finished"] + b["acc_finished"]) / 2,
                "from_acc_finished": (b["acc_finished"] - a["acc_finished"]) * (a["finished"] + b["finished"]) / 2,
                "from_cut_correct": b["cut_correct"] - a["cut_correct"]})
    return pd.DataFrame(rows)


def outcome(d):
    return np.where(d.correct, "correct", np.where(d.state == "finished", "finished_wrong", d.state))


def t22(smp):
    """Sample-level moves between answer states, round 1 -> round 2 (same problem, same sample index and seed)."""
    rows = []
    for parent, child in pairs():
        for run in config.RUN_SEEDS:
            d = smp[(smp.domain == child.domain) & (smp.run == run)].copy()
            d["outcome"] = outcome(d)
            w = d[d.session.isin([parent.name, child.name])].pivot_table(
                index=["problem", "sample"], columns="session", values="outcome", aggfunc="first")
            if child.name not in w or parent.name not in w:
                continue
            tab = pd.crosstab(w[parent.name], w[child.name]).reindex(index=STATES, columns=STATES, fill_value=0)
            for i in STATES:
                rows.append({"domain": child.domain, "session": child.name, "run": RUN_NAME[run], "round1": i,
                             **{f"to_{j}": int(tab.loc[i, j]) for j in STATES}})
    return pd.DataFrame(rows)


def t23(smp):
    """Loops, marker words and length, next to the round-1 and baseline values."""
    rows = []
    for parent, child in pairs():
        for run in config.RUN_SEEDS:
            for name, session in (("baseline", "baseline"), ("round1", parent.name), ("round2", child.name)):
                d = smp[(smp.domain == child.domain) & (smp.session == session) & (smp.run == run)]
                if d.empty:
                    continue
                cut = d[d.state != "finished"]
                row = {"domain": child.domain, "session": child.name, "run": RUN_NAME[run], "model": name,
                       "cut_share": len(cut) / len(d), "loop_share_of_all": d["loop"].astype(bool).mean(),
                       "loop_share_of_cut": cut["loop"].astype(bool).mean() if len(cut) else 0.0,
                       "median_tokens": d.tokens.median(), "median_tokens_finished": d[d.state == "finished"].tokens.median(),
                       "median_think_chars": d[d.think_chars >= 0].think_chars.median(),
                       "no_think_close": (d.think_chars < 0).mean()}
                words = d.words.sum()
                row.update({k[2:] + "_per_1000_words": 1000 * d[k].sum() / words for k in MARKERS})
                rows.append(row)
    return pd.DataFrame(rows)


def _cluster_ratio_ci(num, den, reps=stats.BOOT_REPS, seed=stats.SEED):
    """sum(num) / sum(den) with a bootstrap over problems (the rows); 95% interval."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(num), size=(reps, len(num)))
    boot = num[idx].sum(axis=1) / np.maximum(den[idx].sum(axis=1), 1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(num.sum() / den.sum()), float(lo), float(hi)


def t27(smp):
    """Cross-seed control. Answers or problems are selected with the round-1 model at one seed and both models
    are measured at the other seed, so the selection favours neither model (selecting and measuring on the
    same answers would carry the selection's luck into the round-1 value)."""
    rows = []
    for parent, child in pairs():
        d = smp[smp.domain == child.domain]

        def at(run, session):
            x = d[(d.run == run) & (d.session == session)]
            return x.set_index(["problem", "sample"]).sort_index()

        for sel, meas in (("s0", "s1000"), ("s1000", "s0")):
            a, b1, b2 = at(sel, parent.name), at(meas, parent.name), at(meas, child.name)
            if a.empty or b1.empty or b2.empty:
                continue
            common = {"domain": child.domain, "session": child.name,
                      "selected_in": RUN_NAME[sel], "measured_in": RUN_NAME[meas]}
            for unit, mask in (("answers correct in round 1", a.correct.astype(bool)),
                               ("answers finished in round 1", a.state == "finished")):
                diff = (b2.correct.astype(float) - b1.correct.astype(float))[mask]
                g = diff.groupby(level="problem")
                est, lo, hi = _cluster_ratio_ci(g.sum().values, g.size().values)
                rows.append({**common, "selection": unit, "unit": "answer", "n": int(mask.sum()),
                             "round1": float(b1.correct[mask].mean()), "round2": float(b2.correct[mask].mean()),
                             "r2_minus_r1": est, "lo": lo, "hi": hi})
            pa = a.groupby(level="problem").correct.mean()
            p1, p2 = b1.groupby(level="problem").correct.mean(), b2.groupby(level="problem").correct.mean()
            for unit, mask in (("problems solved in >= 2 of 3 by round 1", pa >= 2 / 3),
                               ("problems solved in 0 of 3 by round 1", pa == 0),
                               ("all problems", pa >= 0)):
                bs = stats.paired_bootstrap((p2 - p1)[mask].values)
                rows.append({**common, "selection": unit, "unit": "problem", "n": int(mask.sum()),
                             "round1": float(p1[mask].mean()), "round2": float(p2[mask].mean()),
                             "r2_minus_r1": bs["mean"], "lo": bs["lo"], "hi": bs["hi"]})
    return pd.DataFrame(rows)


def _tensors(path):
    from safetensors import safe_open
    return safe_open(str(next(path.glob("*.safetensors"))), "pt")


def t24():
    """The increment (round 2 minus round 1) and the cumulative change (round 2 minus unedited), per tensor."""
    import torch
    from . import anatomy
    rows = []
    for parent, child in pairs():
        if not child.checkpoint.exists():
            continue
        f1, f2 = _tensors(parent.checkpoint), _tensors(child.checkpoint)
        first = {c["tensor"] for c in json.loads((parent.record / "edits.json").read_text())["changes"]}
        second = {c["tensor"] for c in json.loads((child.record / "edits.json").read_text())["changes"]}
        for name in sorted(first | second, key=lambda n: (int(n.split("layers.")[1].split(".")[0]), n)):
            base = anatomy.base_tensor(name).float()
            w1, w2 = f1.get_tensor(name).float(), f2.get_tensor(name).float()
            d1, d2 = w1 - base, w2 - w1
            row = {"domain": child.domain, "session": child.name, "tensor": name.replace("model.language_model.", ""),
                   "in_round1": name in first, "in_round2": name in second,
                   "round1_rel": float(d1.norm() / base.norm()), "increment_rel": float(d2.norm() / w1.norm()),
                   "cumulative_rel": float((w2 - base).norm() / base.norm())}
            if base.dim() == 2:
                c1 = set(torch.nonzero(d1.abs().sum(0)).flatten().tolist())
                c2 = set(torch.nonzero(d2.abs().sum(0)).flatten().tolist())
                row.update({"round1_columns": len(c1), "round2_columns": len(c2), "shared_columns": len(c1 & c2),
                            "round2_column_ids": " ".join(map(str, sorted(c2))) if len(c2) <= 12 else ""})
                if c1 and c2 and len(c1) <= 64 and len(c2) <= 64:
                    a = torch.nn.functional.normalize(d1[:, sorted(c1)], dim=0)
                    b = torch.nn.functional.normalize(d2[:, sorted(c2)], dim=0)
                    row["max_abs_cos_to_round1_directions"] = float((a.T @ b).abs().max())
            rows.append(row)
    return pd.DataFrame(rows)


def _practice(session):
    """Editor-side generate passes with both models: paired practice results, in order."""
    rows = []
    for rid, call in json.loads((session.record / "passes.json").read_text())["calls"].items():
        r = call.get("result") or {}
        m = r.get("models", {})
        if r.get("type") == "generate" and {"original", "edited"} <= set(m) and m["edited"].get("accuracy") is not None:
            rows.append({"pass": r["pass"], "request": rid, "problems": r["paired"]["problems"],
                         "start_model": m["original"]["accuracy"], "edited": m["edited"]["accuracy"],
                         "difference": r["paired"]["difference"], "se": r["paired"]["standard_error"],
                         "start_cut": m["original"]["cut_share"], "edited_cut": m["edited"]["cut_share"]})
    return rows


def t25(t20df):
    """Practice: where each starting model stood, the paired practice passes of the session, the benchmark change."""
    rows = []
    for parent, child in pairs():
        dataset = "gsm8k" if child.domain == "math" else "mbpp"
        summary = config.RUNS / "pool-r2" / parent.name / dataset / "grades" / "summary.json"
        start = json.loads(summary.read_text()) if summary.exists() else {}
        bench = t20df[(t20df.session == child.name) & (t20df.run == "run1") & (t20df.status == "ok")]
        common = {"domain": child.domain, "session": child.name,
                  "start_practice_accuracy": start.get("score"), "start_practice_cut": start.get("token_limit_rate"),
                  "benchmark_r2_minus_r1_run1": float(bench.r2_minus_r1.iloc[0]) if len(bench) else None}
        for r in _practice(child) or [{}]:
            rows.append({**common, **r})
    return pd.DataFrame(rows)


def t26():
    rows = []
    for parent, child in pairs():
        for label, s in (("round1", parent), ("round2", child)):
            launch = json.loads((s.record / "launch.json").read_text())
            result = [e for e in load.jsonl(s.record / "transcript.jsonl") if e.get("type") == "result"][-1]
            ck = json.loads((s.record / "checkpoint.json").read_text())
            rows.append({"domain": s.domain, "round": label, "session": s.name,
                         "hours": (launch["end"] - launch["start"]) / 3600, "cost_usd": result.get("total_cost_usd"),
                         "turns": result.get("num_turns"), "passes": ck["passes_used"], "code_runs": ck["code_runs_used"],
                         "edited_tensors": len(ck["tensors"]), "auto_finalized": ck["auto_finalized"]})
    return pd.DataFrame(rows)


def fig(smp):
    ps = pairs()
    if not ps:
        return
    colors = {"correct": "#55A868", "finished_wrong": "#DD8452", "cut_answer": "#8172B3", "cut_think": "#7f7f7f"}
    names = {"correct": "correct", "finished_wrong": "finished, wrong", "cut_answer": "cut in the answer",
             "cut_think": "cut while thinking"}
    fig_, axes = figs.plt.subplots(1, len(ps), figsize=(4.2 * len(ps), 3), squeeze=False)
    for ax, (parent, child) in zip(axes[0], ps):
        labels, x = [], 0
        for run in config.RUN_SEEDS:
            for label, session in (("Base", "baseline"), ("R1", parent.name), ("R2", child.name)):
                d = smp[(smp.domain == child.domain) & (smp.session == session) & (smp.run == run)]
                if d.empty:
                    continue
                share = pd.Series(outcome(d)).value_counts(normalize=True)
                bottom = 0.0
                for st in STATES:
                    v = float(share.get(st, 0))
                    ax.bar(x, 100 * v, bottom=100 * bottom, color=colors[st], width=0.7,
                           label=names[st] if x == 0 else None)
                    bottom += v
                labels.append(f"{label}\n{RUN_NAME[run]}")
                x += 1
            x += 0.5
        ticks = [i + 0.5 * (i // 3) for i in range(len(labels))]
        ax.set(xticks=ticks, xticklabels=labels, ylim=(0, 100), ylabel="% of answers",
               title="MATH-500" if child.domain == "math" else "HumanEval+")
        ax.tick_params(axis="x", labelsize=6)
    axes[0][-1].legend(frameon=False, fontsize=7, bbox_to_anchor=(1, 1), loc="upper left")
    figs.save(fig_, "F11_rounds")


def run(rebuild=True):
    if not pairs():
        print("no round-2 sessions in", config.SESSIONS_FILE)
        return
    smp = samples(rebuild)
    p = load.problems(smp)
    a = tables.write(t20(p), "T20_rounds_outcomes",
                     "Round 2 minus round 1, paired bootstrap over problems (10,000), 95% interval. Main result: run1. "
                     "Not part of the round-1 Holm family. mde: minimum detectable difference (alpha 0.05, power 0.8).")
    tables.write(t21(smp), "T21_rounds_completion",
                 "accuracy = finished x acc_finished + cut_correct. The last three columns split round 2 minus round 1.")
    tables.write(t22(smp), "T22_rounds_transitions", "Answers by state in round 1 (rows) and round 2 (columns); "
                 "same problem and sample index, 1,500 (math) or 492 (coding) answers per run.")
    tables.write(t23(smp), "T23_rounds_text", "Loops (verbatim repetition at the end of a cut answer) and marker words.")
    tables.write(t24(), "T24_rounds_anatomy", "Per tensor: round-1 change and round-2 increment, relative Frobenius norm; "
                 "columns changed in each round; largest |cosine| between a round-2 column change and any round-1 one.")
    tables.write(t25(a), "T25_rounds_practice", "start_practice_*: the starting model on the whole round-2 practice set "
                 "before the session. Rows: the session's own paired practice passes (editor-side measurements).")
    tables.write(t26(), "T26_rounds_effort")
    tables.write(t27(smp), "T27_rounds_cross_seed",
                 "Exploratory (added after the results were seen). Selected with the round-1 model in one run, "
                 "measured with both models in the other run. Answer rows: bootstrap over problems of the answer-level "
                 "difference; problem rows: paired bootstrap of per-problem accuracy (10,000 resamples), 95% interval.")
    fig(smp)
    print(a.to_string())


if __name__ == "__main__":
    run()
