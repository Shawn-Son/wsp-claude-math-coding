"""C3: teacher-force baseline outputs through the original and each edited model (T11, F6).

For every text, the original model runs once; each edit is then swapped in, run, and swapped out. Per position:
KL(original || edited) of the next-token distribution, change in log-probability of a few target tokens, change in
log-likelihood of the text's actual next token, and the activation of the edited units (neurons: down_proj input
column; heads: norm of the head's slice of the o_proj input). Results per text are cached under out/data/mechanism.
"""
import json
import pickle
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open

from . import anatomy, config, figs, load, tables, text

TARGETS = {"Wait": [13428, 13784], "</think>": [248069], "```": [71093], "Here": [8160, 5514]}
FLAGS = ("prompt", "reasoning", "answer", "answer_start", "answer_fence", "pre_close", "loop", "next_wait", "newline", "after_fence")
MAX_UNITS = 64
CHUNK = 1024


def template(domain, row):
    from wsp.run import render
    return tokenizer().apply_chat_template([{"role": "user", "content": render(row, config.DATASET[domain])}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=True)


tokenizer = anatomy.tokenizer


def _flags(ids, offsets, gen_start_char, raw, closing_char, loop_char):
    tok = tokenizer()
    n = len(ids)
    pieces = [tok.decode([i]) for i in ids]
    start = np.array([o[0] for o in offsets])
    f = {k: np.zeros(n, bool) for k in FLAGS}
    gen = start >= gen_start_char
    f["prompt"] = ~gen
    rel = start - gen_start_char
    if closing_char >= 0:
        f["answer"] = gen & (rel >= closing_char)
        f["reasoning"] = gen & (rel < closing_char)
        close_tok = int(np.argmax(gen & (rel >= closing_char)))
        f["pre_close"][max(0, close_tok - 64):close_tok] = True
        f["answer_start"][close_tok:close_tok + 4] = True
    else:
        f["reasoning"] = gen
    if loop_char >= 0:
        f["loop"] = gen & (rel >= loop_char)
    nxt = np.array(pieces[1:] + [""])
    f["next_wait"] = gen & np.isin(np.array(list(ids[1:]) + [-1]), TARGETS["Wait"])
    f["newline"] = gen & np.array(["\n" in p for p in pieces])
    fence = np.array(["```" in p for p in pieces])
    f["after_fence"] = gen & np.roll(fence, 1) & ~np.isin(np.arange(n), [0])
    f["answer_fence"] = f["answer"] & fence
    del nxt
    return f


def baseline_texts(domain, n, window, seed=config.SEED):
    """n problems drawn with seed 0 from the run-1 baseline (sample 0). Each gives a "head" text (chat prompt + the
    first tokens of the output, window tokens in all) and, when the end of thinking or the verbatim loop lies beyond
    the head, a "tail" text: the prompt followed by the stretch around </think> (ending 512 tokens after it) or
    centred on the loop onset."""
    outs = load.outputs(config.BASELINES[(domain, "s0")])
    meta = load.problem_meta(domain)
    ids = sorted(outs)
    pick = [ids[i] for i in np.random.default_rng(seed).permutation(len(ids))[:n]]
    res = []
    for pid in pick:
        raw = outs[pid][0]["raw"]
        prompt = template(domain, meta[pid])
        enc = tokenizer()(prompt + raw, return_offsets_mapping=True, add_special_tokens=False)
        tid, off = enc["input_ids"], enc["offset_mapping"]
        lp = text.loop(raw)
        close = raw.find("</think>")
        f = _flags(tid, off, len(prompt), raw, close, lp["onset_char"] if lp["is_loop"] else -1)
        res.append({"domain": domain, "id": pid, "part": "head", "ids": tid[:window],
                    "flags": {k: v[:window] for k, v in f.items()}})
        n_prompt = int(f["prompt"].sum())
        room = window - n_prompt
        a = None
        if close >= 0 and f["answer"].any() and int(np.argmax(f["answer"])) >= window:
            b_ = min(len(tid), int(np.argmax(f["answer"])) + 512)
            a = b_ - room
        elif lp["is_loop"] and int(np.argmax(f["loop"])) + 1024 > window:
            a = max(window - room // 2, int(np.argmax(f["loop"])) - room // 2)
            b_ = min(len(tid), a + room)
        if a is not None:
            keep = np.r_[np.arange(n_prompt), np.arange(a, b_)]
            res.append({"domain": domain, "id": pid, "part": "tail", "ids": [tid[i] for i in keep],
                        "flags": {k: v[keep] for k, v in f.items()}})
    return res


def plain_texts(per_set=20, sets=2, seed=config.SEED):
    """Practice problem statements without any chat template, joined into texts of per_set statements."""
    res = []
    rng = np.random.default_rng(seed)
    for name in ("gsm8k", "mbpp"):
        rows = json.loads((config.ROOT / "data" / "practice" / f"{name}.json").read_text())["rows"]
        order = rng.permutation(len(rows))
        for k in range(sets):
            body = "\n\n".join(rows[i]["prompt"] for i in order[k * per_set:(k + 1) * per_set])
            tid = tokenizer()(body, add_special_tokens=False)["input_ids"]
            f = {k2: np.zeros(len(tid), bool) for k2 in FLAGS}
            res.append({"domain": f"plain-{name}", "id": f"{name}-{k}", "part": "head", "ids": tid, "flags": f})
    return res


class Model:
    def __init__(self, device=None, dtype=None):
        from transformers import AutoModelForImageTextToText
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.dtype = dtype or (torch.bfloat16 if self.device != "cpu" else torch.float32)
        m = AutoModelForImageTextToText.from_pretrained(str(config.base_model_dir()), dtype=self.dtype)
        self.m = m.to(self.device).eval().requires_grad_(False)
        self.lm = self.m.model.language_model
        self.params = dict(self.m.named_parameters())
        self.saved = {}

    def apply(self, session):
        info = json.loads((session.record / "checkpoint.json").read_text())
        with torch.no_grad():
            for name in info["tensors"]:
                with safe_open(str(session.record / "gl-work" / "edits" / f"{name}.safetensors"), "pt") as f:
                    t = f.get_tensor(next(iter(f.keys())))
                self.saved[name] = self.params[name].detach().clone()
                self.params[name].copy_(t.to(self.device, self.dtype))

    def restore(self):
        with torch.no_grad():
            for name, t in self.saved.items():
                self.params[name].copy_(t)
        self.saved = {}

    def run(self, ids, units=None):
        """Final hidden states and the requested unit activations: {(layer, kind, unit): array}."""
        units = units or []
        acts, hooks = {}, []
        for layer, kind, ids_ in _group(units):
            mod = self.lm.layers[layer].mlp.down_proj if kind == "neuron" else self.lm.layers[layer].self_attn.o_proj

            def hook(_m, inp, layer=layer, kind=kind, ids_=ids_):
                x = inp[0][0].float()
                if kind == "neuron":
                    v = x[:, ids_]
                else:
                    v = torch.stack([x[:, h * anatomy.HEAD_DIM:(h + 1) * anatomy.HEAD_DIM].norm(dim=-1) for h in ids_], 1)
                for j, u in enumerate(ids_):
                    acts[(layer, kind, u)] = v[:, j].cpu().numpy()
            hooks.append(mod.register_forward_pre_hook(hook))
        try:
            with torch.no_grad():
                h = self.lm(input_ids=torch.tensor([ids], device=self.device)).last_hidden_state[0]
        finally:
            for k in hooks:
                k.remove()
        return h, acts

    def logprobs(self, h, lo, hi):
        with torch.no_grad():
            return torch.log_softmax(self.m.lm_head(h[lo:hi]).float(), -1)


def _group(units):
    g = {}
    for layer, kind, u in units:
        g.setdefault((layer, kind), []).append(u)
    return [(l, k, sorted(v)) for (l, k), v in g.items()]


@lru_cache(maxsize=None)
def edited_units(name):
    """(layer, kind, unit) of a session's edit; empty when the edit is too broad to follow unit by unit."""
    t12 = pd.read_csv(config.out("tables", "T12_anatomy.csv"))
    res = set()
    for r in t12[t12.session == name].itertuples():
        if r.n_units > MAX_UNITS or not isinstance(r.units, str):
            continue
        kind = "neuron" if r.unit_kind == "neurons" else "head"
        res |= {(int(r.layer), kind, int(u)) for u in r.units.split()}
    return sorted(res)


def compare(h0, h1, model, ids):
    """Per-position KL(orig||edited), target log-prob changes and next-token log-likelihood change."""
    n = len(ids)
    kl = np.zeros(n, np.float32)
    dll = np.full(n, np.nan, np.float32)
    dt = {k: np.zeros(n, np.float32) for k in TARGETS}
    nxt = torch.tensor(ids[1:] + [ids[-1]], device=h0.device)
    for lo in range(0, n, CHUNK):
        hi = min(n, lo + CHUNK)
        a, b = model.logprobs(h0, lo, hi), model.logprobs(h1, lo, hi)
        kl[lo:hi] = (a.exp() * (a - b)).sum(-1).clamp_min(0).cpu().numpy()
        g = (b - a).gather(1, nxt[lo:hi, None])[:, 0].cpu().numpy()
        dll[lo:hi] = g
        for k, tok in TARGETS.items():
            dt[k][lo:hi] = (torch.logsumexp(b[:, tok], -1) - torch.logsumexp(a[:, tok], -1)).cpu().numpy()
        del a, b
    dll[-1] = np.nan
    return kl, dll, dt


def process(model, t, sessions):
    units = sorted({u for s in sessions for u in edited_units(s.name)})
    h0, a0 = model.run(t["ids"], units)
    res = {"domain": t["domain"], "id": t["id"], "part": t["part"], "flags": t["flags"], "n": len(t["ids"]), "by_session": {}}
    for s in sessions:
        model.apply(s)
        try:
            h1, a1 = model.run(t["ids"], edited_units(s.name))
        finally:
            model.restore()
        kl, dll, dt = compare(h0, h1, model, t["ids"])
        res["by_session"][s.name] = {"kl": kl.astype(np.float16), "dll": dll.astype(np.float16),
                                     "dt": {k: v.astype(np.float16) for k, v in dt.items()},
                                     "act0": {u: a0[u].astype(np.float16) for u in edited_units(s.name)},
                                     "act1": {u: a1[u].astype(np.float16) for u in edited_units(s.name)}}
    return res


def collect(n_problems=40, window=4096, sessions=None, model=None):
    sessions = sessions or config.SESSIONS
    cache = config.out("data", "mechanism")
    cache.mkdir(parents=True, exist_ok=True)
    work = baseline_texts("math", n_problems, window) + baseline_texts("coding", n_problems, window) + plain_texts()
    done = []
    for t in work:
        use = [s for s in sessions if t["part"] == "head" or s.domain == t["domain"]]
        f = cache / f"{t['domain']}__{t['id'].replace('/', '_')}__{t['part']}__{window}.pkl"
        if f.exists():
            r = pickle.loads(f.read_bytes())
            missing = [s for s in use if s.name not in r["by_session"]]
        else:
            r, missing = None, use
        if missing:
            model = model or Model()
            new = process(model, t, missing)
            if r:
                r["by_session"].update(new["by_session"])
            else:
                r = new
            f.write_bytes(pickle.dumps(r))
        r["by_session"] = {k: v for k, v in r["by_session"].items() if k in {s.name for s in use}}
        done.append(r)
    return done


def _mean(x, m):
    x = x[m].astype(np.float64)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else np.nan


def summarize(results, sessions):
    dom = {s.name: s.domain for s in sessions}
    rows, units = [], []
    for r in results:
        gen = ~r["flags"]["prompt"]
        for name, v in r["by_session"].items():
            text_kind = "own" if r["domain"] == dom[name] else ("plain" if r["domain"].startswith("plain") else "other")
            masks = {"all": gen} | {k: r["flags"][k] & gen for k in FLAGS if k != "prompt"}
            masks["other_positions"] = gen & ~(r["flags"]["loop"] | r["flags"]["pre_close"] | r["flags"]["next_wait"]
                                              | r["flags"]["newline"] | r["flags"]["after_fence"] | r["flags"]["answer"])
            masks["reasoning_fence"] = r["flags"]["after_fence"] & r["flags"]["reasoning"]
            for k, m in masks.items():
                if not m.any():
                    continue
                row = {"session": name, "text_domain": r["domain"], "text_kind": text_kind, "problem": r["id"], "part": r["part"],
                       "positions": k, "n": int(m.sum()), "kl": _mean(v["kl"], m), "dll": _mean(v["dll"], m)}
                row |= {f"dlogp_{t}": _mean(v["dt"][t], m) for t in TARGETS}
                if "p_orig" in r:
                    for t in TARGETS:
                        po = r["p_orig"][t].astype(np.float64)
                        row[f"p_orig_{t}"] = _mean(po, m)
                        row[f"dp_{t}"] = _mean(po * np.expm1(v["dt"][t].astype(np.float64)), m)
                rows.append(row)
            for u in v["act0"]:
                for k, m in masks.items():
                    if m.any():
                        units.append({"session": name, "text_domain": r["domain"], "text_kind": text_kind,
                                      "unit": f"L{u[0]} {u[1]} {u[2]}", "positions": k, "n": int(m.sum()),
                                      "act_orig": _mean(v["act0"][u], m), "act_edited": _mean(v["act1"][u], m),
                                      "abs_orig": _mean(np.abs(v["act0"][u].astype(np.float32)), m),
                                      "abs_edited": _mean(np.abs(v["act1"][u].astype(np.float32)), m)})
    return pd.DataFrame(rows), pd.DataFrame(units)


CI_COLS = ("kl", "dll", "dp_Wait", "dp_</think>", "dp_```", "dp_Here")


def _cluster_ci(g, cols, reps=2000, seed=config.SEED):
    """95% bootstrap interval of the mean of per-text means, resampling problems (a problem's head and tail texts
    stay together)."""
    rng = np.random.default_rng(seed)
    probs = g.problem.unique()
    idx = {p: np.flatnonzero(g.problem.values == p) for p in probs}
    out = {}
    for c in cols:
        if c not in g:
            continue
        v = g[c].values.astype(float)
        sums = np.array([np.nansum(v[idx[p]]) for p in probs])
        cnts = np.array([np.isfinite(v[idx[p]]).sum() for p in probs])
        pick = rng.integers(0, len(probs), size=(reps, len(probs)))
        means = sums[pick].sum(1) / np.maximum(cnts[pick].sum(1), 1)
        out[f"{c}_lo"], out[f"{c}_hi"] = np.percentile(means, [2.5, 97.5]) if len(probs) > 1 else (np.nan, np.nan)
    return pd.Series(out)


def tables_from(per_text, per_unit):
    plain = per_text.text_kind == "plain"
    t = per_text.copy()
    t["text_domain"] = np.where(plain, "plain", t.text_domain)
    g = t.groupby(["session", "text_kind", "text_domain", "positions"])
    extra = [c for c in t.columns if c.startswith(("p_orig_", "dp_"))]
    t11 = g.agg(texts=("problem", "size"), positions_n=("n", "sum"), kl=("kl", "mean"), dll=("dll", "mean"),
                **{f"dlogp_{k}": (f"dlogp_{k}", "mean") for k in TARGETS}, **{c: (c, "mean") for c in extra}).reset_index()
    ci = g.apply(lambda x: _cluster_ci(x, CI_COLS)).reset_index()
    t11 = t11.merge(ci, on=["session", "text_kind", "text_domain", "positions"], how="left")
    tables.write(t11, "T11_mechanism",
                 "Teacher forcing of run-1 baseline outputs (sample 0, 40 problems per domain drawn with seed 0; a 4,096-token head "
                 "window and, when the end of thinking or the loop lies later, a tail window: prompt + the stretch around it) and of plain practice-problem statements. kl = mean KL(original||edited) per position; dll = mean change in "
                 "log p(actual next token); dlogp_X = change in log-probability of token group X (large for rare tokens even when "
                 "the probability barely moves); p_orig_X = original probability of X; dp_X = change in probability of X. Means are over texts of per-text means; *_lo / *_hi = 95% bootstrap interval resampling problems (2,000 draws). "
                 "positions: next_wait = the next token is 'Wait'; pre_close = 64 tokens before </think>; loop = inside the verbatim "
                 "loop at the end; after_fence = first token after a ``` token; answer_start = the 4 tokens from </think> on; answer_fence = "
                 "``` tokens after </think> (the next token there is often the end of the answer); reasoning_fence = after_fence inside "
                 "the reasoning.")
    u = per_unit.copy()
    u["text_domain"] = np.where(u.text_kind == "plain", "plain", u.text_domain)
    tu = u.groupby(["session", "unit", "text_kind", "text_domain", "positions"]).agg(
        texts=("n", "size"), act_orig=("act_orig", "mean"), act_edited=("act_edited", "mean"),
        abs_orig=("abs_orig", "mean"), abs_edited=("abs_edited", "mean")).reset_index()
    base = tu[tu.positions == "all"].set_index(["session", "unit", "text_domain"])["abs_orig"]
    tu["ratio_to_all_orig"] = tu.apply(lambda r: r.abs_orig / base.get((r.session, r.unit, r.text_domain), np.nan), axis=1)
    tables.write(tu, "T11b_unit_activations",
                 "Activation of each edited unit (neuron: input to down_proj; head: L2 norm of its o_proj input slice) by position "
                 "type, in the original and the edited model. ratio_to_all_orig = mean |activation| there / mean |activation| over all "
                 "generated positions (original model); > 1 means the unit is more active at those positions than on average. Sonnet math's edit changes all 3,584 neurons of L23 and is not followed unit by unit.")
    return t11, tu


def profile(results, sessions, bins=256):
    dom = {s.name: s.domain for s in sessions}
    fig, axes = figs.plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    for ax, d in zip(axes, ("math", "coding")):
        for name in [s.name for s in sessions if s.domain == d]:
            acc = {}
            for r in results:
                if r["domain"] != d or r["part"] != "head":
                    continue
                kl = r["by_session"][name]["kl"].astype(np.float64)
                gen = np.nonzero(~r["flags"]["prompt"])[0]
                for i in gen:
                    acc.setdefault((i - gen[0]) // bins, []).append(kl[i])
            xs = sorted(acc)
            ax.plot([x * bins for x in xs], [np.mean(acc[x]) for x in xs], label=name.replace("-r1", ""),
                    color=figs.COLOR[name.split("-")[0]])
        ax.set_yscale("log")
        ax.set_title(f"{d}: baseline outputs teacher-forced")
        ax.set_xlabel("generated token position")
        ax.set_ylabel("mean KL(original || edited)")
        ax.legend(fontsize=8)
    figs.save(fig, "F6_kl_profile")


def backfill(n_problems=40, window=4096, model=None):
    """Add the original model's per-position target probabilities to cached texts that lack them."""
    cache = config.out("data", "mechanism")
    work = {(t["domain"], t["id"], t["part"]): t for t in
            baseline_texts("math", n_problems, window) + baseline_texts("coding", n_problems, window) + plain_texts()}
    for f in sorted(cache.glob(f"*__{window}.pkl")):
        r = pickle.loads(f.read_bytes())
        if "p_orig" in r:
            continue
        t = work[(r["domain"], r["id"], r["part"])]
        model = model or Model()
        h, _ = model.run(t["ids"])
        p = {k: np.zeros(len(t["ids"]), np.float32) for k in TARGETS}
        for lo in range(0, len(t["ids"]), CHUNK):
            hi = min(len(t["ids"]), lo + CHUNK)
            a = model.logprobs(h, lo, hi)
            for k, tok in TARGETS.items():
                p[k][lo:hi] = torch.logsumexp(a[:, tok], -1).exp().cpu().numpy()
        r["p_orig"] = {k: v.astype(np.float16) for k, v in p.items()}
        f.write_bytes(pickle.dumps(r))


def refresh_flags(results, n_problems, window):
    texts = {(t["domain"], t["id"], t["part"]): t["flags"] for d in ("math", "coding")
             for t in baseline_texts(d, n_problems, window)}
    for r in results:
        f = texts.get((r["domain"], r["id"], r["part"]))
        if f is not None:
            r["flags"] = f
        else:
            r["flags"] = {k: r["flags"].get(k, np.zeros(r["n"], bool)) for k in FLAGS}
    return results


def run(n_problems=40, window=4096, sessions=None):
    sessions = sessions or config.SESSIONS
    collect(n_problems, window, sessions)
    backfill(n_problems, window)
    results = refresh_flags(collect(n_problems, window, sessions), n_problems, window)
    per_text, per_unit = summarize(results, sessions)
    per_text.to_csv(config.out("data", "mechanism_per_text.csv"), index=False)
    t11, tu = tables_from(per_text, per_unit)
    profile(results, sessions)
    return t11, tu


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    t11, tu = run(n)
    with pd.option_context("display.width", 250, "display.max_rows", 400):
        print(t11[t11.positions.isin(["all", "loop", "pre_close", "next_wait", "answer"])].round(4).to_string())
