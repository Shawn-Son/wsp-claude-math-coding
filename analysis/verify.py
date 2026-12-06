"""Compare the independent re-implementation (analysis/out/reimpl/) with the main tables."""
import numpy as np
import pandas as pd

from . import config, tables


def compare():
    rows = []
    r = config.OUT / "reimpl"
    t = config.OUT / "tables"
    mine = pd.read_csv(t / "T1_outcomes.csv")
    mine = mine[mine.status == "ok"].assign(domain=lambda d: d.domain.replace({"coding": "code"}))
    other = pd.read_csv(r / "reimpl_T1.csv").assign(domain=lambda d: d.domain.replace({"coding": "code"}))
    m = mine.merge(other, on=["domain", "run", "session"], suffixes=("", "_re"))
    for c in ("score", "baseline", "diff", "lo", "hi", "p", "p_holm", "mcnemar_p"):
        d = (m[c] - m[f"{c}_re"]).abs()
        rows.append({"table": "T1", "column": c, "rows": int(d.notna().sum()), "max_abs_diff": float(d.max())})
    mine4 = pd.read_csv(t / "T4_completion.csv").assign(model=lambda d: d.session)
    o4 = pd.read_csv(r / "reimpl_T4.csv").assign(domain=lambda d: d.domain.replace({"code": "coding"}))
    m4 = mine4.merge(o4, on=["domain", "run", "model"], suffixes=("", "_re"))
    for a, b in (("accuracy", "accuracy_re"), ("finished", "finished_re"), ("cut_thinking", "cut_thinking_re"),
                 ("cut_answering", "cut_answering_re"), ("acc_finished", "acc_finished_re"), ("cut_correct", "cut_and_correct")):
        d = (m4[a] - m4[b]).abs()
        rows.append({"table": "T4", "column": a, "rows": int(d.notna().sum()), "max_abs_diff": float(d.max())})
    m5 = pd.read_csv(t / "T5_transitions.csv").merge(pd.read_csv(r / "reimpl_T5.csv"),
                                                     on=["domain", "run", "session", "baseline", "edited"], suffixes=("", "_re"))
    d = (m5.problems - m5.problems_re).abs()
    rows.append({"table": "T5", "column": "problems", "rows": len(m5), "max_abs_diff": float(d.max())})
    if (r / "reimpl_T12.csv").exists() and (t / "T12_anatomy.csv").exists():
        a12 = pd.read_csv(t / "T12_anatomy.csv")
        o12 = pd.read_csv(r / "reimpl_T12.csv")
        m12 = a12.merge(o12, on=["session", "tensor"], suffixes=("", "_re"))
        for c in ("changed", "relative_norm", "effective_rank_99", "top_sv_share", "n_units"):
            d = (m12[c] - m12[f"{c}_re"]).abs()
            rows.append({"table": "T12", "column": c, "rows": int(d.notna().sum()), "max_abs_diff": float(d.max())})
    compare_c3()
    return tables.write(pd.DataFrame(rows), "V1_reimplementation_check",
                        "Max absolute difference between the main tables and an independent re-implementation (Sonnet 5.5, written without seeing analysis/). "
                        "All point estimates, intervals, McNemar p, T4, T5 and T12 agree (T12 top_sv_share differs by 2e-7: float64 vs float32 SVD). The only gap is the bootstrap p of the pooled coding rows "
                        "(up to 0.039): pooled per-problem scores are multiples of 1/6, so many resampled means are exactly 0; the main code rounds "
                        "means to 1e-12 and counts those ties on both sides, the re-implementation splits them by float noise.")



def ours_c3(problems):
    """The re-implementation's C3 measures, computed from the main C3 cache (analysis/out/data/mechanism/) on the same texts."""
    import pickle
    from . import mechanism as M
    flags = {(t["domain"], t["id"]): t["flags"] for d in ("math", "coding") for t in M.baseline_texts(d, 40, 4096)
             if t["part"] == "head"}
    rows = []
    for (domain, pid) in problems:
        f = config.OUT / "data" / "mechanism" / f"{domain}__{pid.replace('/', '_')}__head__4096.pkl"
        r = pickle.loads(f.read_bytes())
        fl = flags[(domain, pid)]
        gen = ~fl["prompt"]
        gen[-1] = False
        for s, v in r["by_session"].items():
            if s.split("-")[1] != domain:
                continue
            rows.append((s, pid, "kl_all", float(v["kl"][gen].astype(np.float64).mean())))
            for name, key, m in (("wait", "Wait", fl["next_wait"]), ("fence", "```", fl["answer_start"]),
                                 ("here", "Here", fl["answer_start"])):
                if (domain == "math") != (name == "wait") or s == "fable-coding-r1" or not (m & gen).any():
                    continue
                m = m & gen
                po = r["p_orig"][key].astype(np.float64)[m]
                pe = po * np.exp(v["dt"][key].astype(np.float64)[m])
                rows += [(s, pid, f"p_{name}_orig", float(po.mean())), (s, pid, f"p_{name}_edited", float(pe.mean()))]
    return pd.DataFrame(rows, columns=["session", "problem", "measure", "value"])


def compare_c3():
    r = config.OUT / "reimpl"
    if not (r / "reimpl_C3_per_text.csv").exists():
        return None
    other = pd.read_csv(r / "reimpl_C3_per_text.csv")
    other["problem"] = other.problem.astype(str)
    dom = {p: ("coding" if p.startswith("HumanEval") else "math") for p in other.problem}
    mine = ours_c3(sorted({(dom[p], p) for p in other.problem}))
    m = mine.merge(other, on=["session", "problem", "measure"], suffixes=("", "_re"))
    m["abs_diff"] = (m.value - m.value_re).abs()
    m["rel_diff"] = m.abs_diff / m.value_re.abs().clip(lower=1e-6)
    g = m.groupby(["session", "measure"]).agg(texts=("value", "size"), ours=("value", "mean"), reimpl=("value_re", "mean"),
                                             max_abs_diff=("abs_diff", "max"), max_rel_diff=("rel_diff", "max")).reset_index()
    return tables.write(g, "V2_reimplementation_C3",
                        "C3 teacher forcing re-implemented independently (Sonnet 5.5, analysis/out/reimpl/reimpl_C3.py: full-sequence "
                        "forward pass with transformers, no hooks, no chunking) on 8 math and 8 coding head texts, compared per text "
                        "with the main cache. The output head is applied in 256-token chunks only to bound memory on a 16 GB laptop (changed by Opus after the first full-matrix run swapped). "
                        "Every measure agrees to within 0.2% relative (largest absolute difference 6e-5): bf16 rounding. kl_all = mean KL(orig||edited) over generated positions; p_wait = probability of "
                        "'Wait' at positions whose next token is Wait; p_fence / p_here = probability of ``` / 'Here' over the 4 "
                        "tokens from </think>. ours/reimpl = mean over texts.")


if __name__ == "__main__":
    print(compare().to_string())
    print(compare_c3())
