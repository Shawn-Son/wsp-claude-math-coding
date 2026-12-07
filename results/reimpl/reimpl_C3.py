import json, os, sys, glob, csv, gc
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from wsp.run import render
from transformers import AutoModelForImageTextToText, AutoTokenizer
R = sys.path[0]
OUT = R + "/results/reimpl"
MATH = ["test/intermediate_algebra/1247.json","test/prealgebra/805.json","test/algebra/776.json","test/number_theory/488.json","test/prealgebra/1251.json","test/algebra/251.json","test/prealgebra/1297.json","test/intermediate_algebra/1014.json"]
CODE = ["HumanEval/77","HumanEval/62","HumanEval/46","HumanEval/107","HumanEval/85","HumanEval/9","HumanEval/57","HumanEval/80"]
tok = AutoTokenizer.from_pretrained(R + "/models/Qwen3.5-0.8B")
dev = "mps"

def load_text(ds, tid):
    rows = json.load(open(f"{R}/data/evaluation/{ds}.json"))["rows"]
    row = next(r for r in rows if r["id"] == tid)
    raw = None
    for f in glob.glob(f"{R}/runs/baseline-a40/{ds}/outputs/*.json"):
        j = json.load(open(f))
        if j["task_id"] == tid:
            raw = next(s for s in j["samples"] if s["index"] == 0)["raw"]; break
    prompt = tok.apply_chat_template([{"role": "user", "content": render(row, ds)}], add_generation_prompt=True, enable_thinking=True, tokenize=False)
    pids = tok(prompt, add_special_tokens=False)["input_ids"]
    # generated start: tokenize prompt and prompt+raw jointly; boundary = len(prompt tokens)
    ids = tok(prompt + raw, add_special_tokens=False)["input_ids"][:4096]
    return ids, len(pids)

CHUNK = 256  # memory: never hold a full (tokens x vocab) matrix; one model on the GPU at a time


def hidden(model, ids):
    """Final hidden states (tokens x 1024) from a plain forward pass: the output head is bypassed and applied in chunks."""
    head = model.lm_head
    model.lm_head = torch.nn.Identity()
    try:
        with torch.no_grad():
            return model(input_ids=torch.tensor([ids], device=dev)).logits[0]
    finally:
        model.lm_head = head


def lp(W, h):
    return torch.log_softmax((h @ W.T).float(), -1)


def load(path):
    m = AutoModelForImageTextToText.from_pretrained(path, torch_dtype=torch.bfloat16).to(dev).eval()
    return m

texts = {}
for t in MATH: texts[("math", t)] = load_text("math500", t)
for t in CODE: texts[("coding", t)] = load_text("humaneval", t)

# original model: keep only its hidden states (a few MB per text) and its output head
orig = load(R + "/models/Qwen3.5-0.8B")
W0 = orig.lm_head.weight.detach().clone()
H0 = {k: hidden(orig, v[0]) for k, v in texts.items()}
del orig; gc.collect(); torch.mps.empty_cache()

per = []
sessions = ["sonnet-math-r1","opus-math-r1","fable-math-r1","sonnet-coding-r1","opus-coding-r1","fable-coding-r1"]
for s in sessions:
    kind = s.split("-")[1]
    m = load(f"{R}/runs/checkpoints/{s}")
    W1 = m.lm_head.weight.detach()
    for (k, tid), (ids, np_) in texts.items():
        if k != kind: continue
        h1 = hidden(m, ids)
        L = len(ids)
        nxt_all = torch.tensor(ids[1:] + [ids[-1]], device=dev)
        gen = range(np_, L - 1)  # generated positions with a next token
        kl_sum, wait0, wait1 = 0.0, [], []
        close = [i for i in range(np_, L) if ids[i] == 248069] if kind == "coding" else []
        ps = [i for i in range(close[0], close[0] + 4) if i < L - 1] if close else []
        tgt = {"fence": ([71093], [], []), "here": ([8160, 5514], [], [])}
        for lo in range(np_, L - 1, CHUNK):
            hi = min(L - 1, lo + CHUNK)
            a, b = lp(W0, H0[(k, tid)][lo:hi]), lp(W1, h1[lo:hi])
            kl_sum += (a.exp() * (a - b)).sum(-1).sum().item()
            if kind == "math":
                mask = (nxt_all[lo:hi] == 13428) | (nxt_all[lo:hi] == 13784)
                if mask.any():
                    wait0 += a[mask][:, [13428, 13784]].exp().sum(-1).tolist()
                    wait1 += b[mask][:, [13428, 13784]].exp().sum(-1).tolist()
            else:
                sel = [i - lo for i in ps if lo <= i < hi]
                for nm, (idx, o, e) in tgt.items():
                    if sel:
                        o += a[sel][:, idx].exp().sum(-1).tolist(); e += b[sel][:, idx].exp().sum(-1).tolist()
            del a, b
        per.append((s, tid, "kl_all", kl_sum / len(gen)))
        if kind == "math" and wait0:
            per.append((s, tid, "p_wait_orig", sum(wait0) / len(wait0))); per.append((s, tid, "p_wait_edited", sum(wait1) / len(wait1)))
        elif kind == "coding" and s != "fable-coding-r1" and ps:
            for nm, (idx, o, e) in tgt.items():
                per.append((s, tid, f"p_{nm}_orig", sum(o) / len(o))); per.append((s, tid, f"p_{nm}_edited", sum(e) / len(e)))
        del h1; torch.mps.empty_cache()
    del m, W1; gc.collect(); torch.mps.empty_cache()
    print("done", s, flush=True)

with open(OUT + "/reimpl_C3_per_text.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["session","problem","measure","value"]); w.writerows(per)
agg = {}
for s, t, me, v in per: agg.setdefault((s, me), []).append(v)
with open(OUT + "/reimpl_C3.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["session","measure","value","n_texts"])
    for (s, me), vs in agg.items():
        w.writerow([s, me, sum(vs)/len(vs), len(vs)]); print(s, me, sum(vs)/len(vs), len(vs))
