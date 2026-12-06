"""B6/B7 blinded error samples and B8 before/after examples, all drawn at random with seed 0."""
import json

import numpy as np
import pandas as pd

from . import config, load

N_ERR = 60
N_ERR_FABLE_MATH = 120
N_EX = 3


def _excerpt(t, head=1500, tail=3000):
    return t if len(t) <= head + tail + 200 else t[:head] + f"\n[... {len(t) - head - tail} characters omitted ...]\n" + t[-tail:]


def error_samples(smp=None):
    smp = load.samples() if smp is None else smp
    rng = np.random.default_rng(config.SEED)
    d = smp[(smp.run == "s0") & (smp.state == "finished") & ~smp.correct]
    picked = []
    for (domain, session), g in d.groupby(["domain", "session"]):
        n = N_ERR_FABLE_MATH if session.startswith("fable-math") else N_ERR
        idx = rng.permutation(len(g))[:min(n, len(g))]
        picked.append(g.iloc[np.sort(idx)])
    picked = pd.concat(picked)
    # reference: median reasoning length of correct finished answers to the same problem, any model, run 1
    ok = smp[(smp.run == "s0") & smp.correct & (smp.state == "finished") & (smp.think_chars > 0)]
    ref = ok.groupby(["domain", "problem"]).think_chars.median()
    order = rng.permutation(len(picked))
    items, key = {"math": [], "coding": []}, {}
    cache = {}
    for k, i in enumerate(order, 1):
        r = picked.iloc[i]
        eid = f"E{k:04d}"
        path = load.eval_path(r.domain, "s0", r.session)
        if path not in cache:
            cache[path] = load.outputs(path)
        s = cache[path][r.problem][int(r["sample"])]
        meta = load.problem_meta(r.domain)[r.problem]
        rl = ref.get((r.domain, r.problem))
        item = {"id": eid, "problem": meta["prompt"], "status": r.status,
                "reasoning_chars": len(s["reasoning"]),
                "median_reasoning_chars_of_correct_answers": None if pd.isna(rl) else float(rl),
                "reasoning_excerpt": _excerpt(s["reasoning"]), "final_answer_text": _excerpt(s["final"], 2000, 2000)}
        if r.domain == "math":
            item["reference_answer"] = meta["answer"]
        else:
            item["entry_point"] = meta["entry_point"]
        items[r.domain].append(item)
        key[eid] = {"domain": r.domain, "session": r.session, "editor": r.editor, "problem": r.problem,
                    "sample": int(r["sample"]), "status": r.status}
    d = config.OUT / "qualitative" / "errors"
    d.mkdir(parents=True, exist_ok=True)
    for dom, it in items.items():
        (d / f"items-{dom}.json").write_text(json.dumps(sorted(it, key=lambda x: x["id"]), indent=1))
    (config.OUT / "qualitative" / "errors_key.json").write_text(json.dumps(key, indent=1))
    return key


def examples(smp=None):
    smp = load.samples() if smp is None else smp
    cls = pd.read_csv(config.OUT / "data" / "problem_classes.csv")
    cls = cls[cls.run == "s0"]
    rng = np.random.default_rng(config.SEED)
    out = []
    for domain in config.DOMAINS:
        base = cls[(cls.domain == domain) & (cls.session == "baseline")].set_index("problem").cls
        lines = [f"# Before/after examples, {domain} (run 1, chosen at random with seed 0)\n"]
        for s in [x for x in config.SESSIONS if x.domain == domain]:
            e = cls[cls.session == s.name].set_index("problem").cls
            bo, eo = load.outputs(load.eval_path(domain, "s0", "baseline")), load.outputs(s.eval["s0"])
            for a, b in (("unfinished", "correct"), ("unfinished", "wrong"), ("correct", "wrong"),
                         ("correct", "unfinished"), ("wrong", "correct")):
                ids = sorted(p for p in e.index if base.get(p) == a and e[p] == b)
                pick = [ids[i] for i in rng.permutation(len(ids))[:N_EX]] if ids else []
                for pid in pick:
                    out.append({"domain": domain, "session": s.name, "from": a, "to": b, "problem": pid})
                    lines.append(f"\n## {s.name}: {a} → {b} — `{pid}` ({len(ids)} problems in this category)\n")
                    lines.append(f"**Problem:** {load.problem_meta(domain)[pid]['prompt'][:600]}\n")
                    for label, outs in (("Baseline", bo), ("Edited", eo)):
                        smp0 = outs[pid][0]
                        lines.append(f"\n### {label} (sample 0, {smp0['tokens']} tokens, {smp0['finish_reason']})\n")
                        lines.append("```text\n" + _excerpt(smp0["raw"], 1200, 1800).replace("```", "ʼʼʼ") + "\n```\n")
        config.out("qualitative", "examples", f"{domain}.md").write_text("\n".join(lines))
    pd.DataFrame(out).to_csv(config.out("qualitative", "examples", "index.csv"), index=False)
    return out


if __name__ == "__main__":
    k = error_samples()
    print(pd.DataFrame(k.values()).groupby(["domain", "editor"]).size())
    print(len(examples()))
