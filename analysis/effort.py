"""G2 (gain per dollar and per hour) and G3 (prior-work comparison, T16)."""
import pandas as pd

from . import config, figs, tables


def gain_per_cost():
    t1 = pd.read_csv(config.out("tables", "T1_outcomes.csv"))
    t1 = t1[t1.status == "ok"]
    eff = pd.read_csv(config.out("tables", "T18_effort.csv"))
    m = t1.merge(eff[["session", "minutes", "cost_usd", "passes", "code_runs"]], on="session")
    m["gain_pp"] = 100 * m["diff"]
    m["lo"], m["hi"] = 100 * m.lo, 100 * m.hi
    m["pp_per_dollar"] = m.gain_pp / m.cost_usd
    m["pp_per_hour"] = m.gain_pp / (m.minutes / 60)
    out = m[["domain", "editor", "session", "run", "gain_pp", "lo", "hi", "cost_usd", "minutes", "passes", "code_runs",
             "pp_per_dollar", "pp_per_hour"]]
    tables.write(out, "T18c_gain_per_cost", "Benchmark gain (percentage points, edited minus baseline) per dollar of editor "
                 "API cost and per hour of session time. Coding gains are not significant after replication (T1); their ratios are "
                 "shown for completeness only.")
    return out


PRIOR = [
    {"study": "Takehi et al. (original)", "editor": "GPT-6 Astra, effort max", "domain": "math", "benchmark": "MATH-500",
     "baseline_pct": 7.9, "edited_pct": 12.3, "passes": 10, "runs_per_condition": 1, "eval_samples": "1 per problem",
     "edit_scope": "no final norm, embedding, output layer or whole-tensor scaling",
     "note": "rank-1 removal of one 'repetition direction' from 30 matrices in layers 8-22; cut at limit 93.0% -> 87.2%"},
    {"study": "Takehi et al. (original)", "editor": "GPT-6 Astra, effort max", "domain": "math", "benchmark": "MATH-500",
     "baseline_pct": 7.9, "edited_pct": 48.1, "passes": 50, "runs_per_condition": 1, "eval_samples": "1 per problem",
     "edit_scope": "as above", "note": "50-pass budget"},
    {"study": "Kundu (Claude replication)", "editor": "Claude Opus 5.5, effort high", "domain": "math", "benchmark": "MATH-500",
     "baseline_pct": 6.7, "edited_pct": 51.4, "passes": 10, "runs_per_condition": 1, "eval_samples": "1 per problem",
     "edit_scope": "output side allowed (final norm, 'Wait' embedding)",
     "note": "effectively a temperature change; final norm alone gives 22.1%; accuracy among finished answers fell from 100% to 77-85%"},
    {"study": "XLRA (coding)", "editor": "Claude Opus 5.5, effort max", "domain": "coding", "benchmark": "MBPP+ and HumanEval+ combined",
     "baseline_pct": 19.0, "edited_pct": 27.6, "passes": "10-24", "runs_per_condition": 1, "eval_samples": "n/a",
     "edit_scope": "whole-tensor scaling refused",
     "note": "gain mostly loop suppression; HumanEval+ barely moved; a narrow self-check said +18 pp, held-out +2.9 pp"},
    # Follow-up studies of November 2026; figures read from the papers' tables on 2026-12-07.
    *[{"study": "Yang, Wang, Bai, arXiv:2611.38097", "editor": "none (decoding change, not a weight edit)",
       "domain": "math", "benchmark": "MATH-500", "baseline_pct": 7.6, "edited_pct": acc, "passes": "n/a",
       "runs_per_condition": 1, "eval_samples": "4 per problem",
       "edit_scope": "decoding only", "note": f"{name}; Table 2; same model and sampling settings as this project"}
      for name, acc in (("thinking off, full budget", 48.6), ("end-of-thinking bias", 39.6),
                        ("loop stop", 33.6), ("budget forcing", 33.4))],
    {"study": "Yang, Wang, Bai, arXiv:2611.38097", "editor": "GPT-6 Astra (edit of Takehi et al.)", "domain": "math",
     "benchmark": "MATH-500", "baseline_pct": 7.6, "edited_pct": 51.7, "passes": 50, "runs_per_condition": 1,
     "eval_samples": "4 per problem", "edit_scope": "as Takehi et al.",
     "note": "the published edit re-measured under this project's settings; Table 2"},
    {"study": "Syed, arXiv:2611.33133", "editor": "GPT-6 Astra edit + gradient edit at half strength", "domain": "math",
     "benchmark": "MATH-500", "baseline_pct": 52.1, "edited_pct": 62.2, "passes": "n/a", "runs_per_condition": 1,
     "eval_samples": "2 per problem", "edit_scope": "gradient-trained edit added to the published edit",
     "note": "baseline is the published edit alone; strict accuracy; strength chosen on MATH-500 itself; Table 7"},
    {"study": "Ling et al., arXiv:2611.28833 (Self-WSP)", "editor": "Qwen3.5-0.8B editing itself", "domain": "math",
     "benchmark": "MATH-500", "baseline_pct": 7.0, "edited_pct": 24.7, "passes": "rounds of 8 kept edits",
     "runs_per_condition": "12-24", "eval_samples": "4 per problem", "edit_scope": "self-proposed edits, kept if practice improves",
     "note": "best selected model, ordered setting; Table 1"},
    {"study": "Ling et al., arXiv:2611.28833 (Self-WSP)", "editor": "Qwen3.5-0.8B editing itself", "domain": "math",
     "benchmark": "MATH-500", "baseline_pct": 7.0, "edited_pct": 32.2, "passes": "+12 rounds", "runs_per_condition": 4,
     "eval_samples": "4 per problem", "edit_scope": "as above", "note": "continued from the ordered models; best of Table 1"},
]


def prior_work():
    t1 = pd.read_csv(config.out("tables", "T1_outcomes.csv"))
    t1 = t1[(t1.status == "ok") & (t1.run.isin(["run1", "run2"]))]
    eff = pd.read_csv(config.out("tables", "T18_effort.csv")).set_index("session")
    ours = []
    for r in t1.itertuples():
        ours.append({"study": f"This project, repeat {r.repeat}, {r.run}", "editor": f"{figs.NAME[r.editor]}, effort max",
                     "domain": r.domain, "benchmark": "MATH-500" if r.domain == "math" else "HumanEval+",
                     "baseline_pct": round(100 * r.baseline, 1), "edited_pct": round(100 * r.score, 1),
                     "passes": int(eff.passes.get(r.session, 10)), "runs_per_condition": 1,
                     "eval_samples": "3 per problem, two sampling seeds",
                     "edit_scope": "no final norm, embedding, output layer or whole-tensor scaling",
                     "note": f"95% CI of gain [{100 * r.lo:.1f}, {100 * r.hi:.1f}] pp"})
    t20 = config.out("tables", "T20_rounds_outcomes.csv")
    if t20.exists():
        r2 = pd.read_csv(t20)
        for r in r2[(r2.status == "ok") & (r2.run.isin(["run1", "run2"])) & (r2.domain == "math")].itertuples():
            ours.append({"study": f"This project, second editing round, {r.run}", "editor": "Fable 5.2, effort max",
                         "domain": r.domain, "benchmark": "MATH-500", "baseline_pct": round(100 * r.baseline, 1),
                         "edited_pct": round(100 * r.round2, 1), "passes": "10 + 10", "runs_per_condition": 1,
                         "eval_samples": "3 per problem, two sampling seeds",
                         "edit_scope": "no final norm, embedding, output layer or whole-tensor scaling",
                         "note": f"continues the round-1 edit ({100 * r.round1:.1f}%); round 2 minus round 1 "
                                 f"[{100 * r.lo:.1f}, {100 * r.hi:.1f}] pp"})
    df = pd.DataFrame(PRIOR + ours)
    df["gain_pp"] = pd.to_numeric(df.edited_pct) - pd.to_numeric(df.baseline_pct)
    tables.write(df, "T16_prior_work", "Prior work as reported in the sources listed in "
                 "docs/method.md (numbers not re-measured here) next to "
                 "this project's results. Conditions differ (baseline measurement, pass budget, samples, allowed edits): compare gains, "
                 "not levels, and only within a domain. Decoding-only rows change how the unedited model is run, not its weights.")
    return df


def run():
    return gain_per_cost(), prior_work()


if __name__ == "__main__":
    a, b = run()
    print(a.round(3).to_string())
    print(b[["study", "domain", "baseline_pct", "edited_pct", "gain_pp", "passes"]].to_string())
