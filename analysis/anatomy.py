"""D: what each edit changed in the weights (T12, T13, F7) and sparse deltas for the repository."""
import json
import re
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from . import config, figs, tables

HEAD_DIM = 256


@lru_cache(maxsize=1)
def _base_file():
    return str(next(config.base_model_dir().glob("model.safetensors*.safetensors")))


def base_tensor(name):
    with safe_open(_base_file(), "pt") as f:
        return f.get_tensor(name).float()


@lru_cache(maxsize=1)
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(config.base_model_dir()))


@lru_cache(maxsize=1)
def readout():
    """Final RMSNorm scale (1 + weight in Qwen3.5) and the tied unembedding."""
    with safe_open(_base_file(), "pt") as f:
        norm = f.get_tensor("model.language_model.norm.weight").float()
        emb = f.get_tensor("model.language_model.embed_tokens.weight").float()
    return 1 + norm, emb


def deltas(s):
    info = json.loads((s.record / "checkpoint.json").read_text())
    out = {}
    for name in info["tensors"]:
        with safe_open(str(s.record / "gl-work" / "edits" / f"{name}.safetensors"), "pt") as f:
            edited = f.get_tensor(next(iter(f.keys()))).float()
        out[name] = edited - base_tensor(name)
    return out


def effective_rank(m, energy=0.99):
    sv = torch.linalg.svdvals(m.float())
    e = (sv ** 2).cumsum(0) / (sv ** 2).sum()
    return int((e < energy).sum().item() + 1)


def parse(name):
    m = re.search(r"layers\.(\d+)\.(mlp|self_attn|linear_attn)\.(\w+)\.weight", name)
    return (int(m.group(1)), m.group(2), m.group(3)) if m else (-1, "", name)


def units(name, d):
    layer, mod, proj = parse(name)
    cols = torch.nonzero(d.abs().sum(0) > 0).flatten().tolist()
    rows = torch.nonzero(d.abs().sum(1) > 0).flatten().tolist()
    if proj == "down_proj":
        return "neurons", cols
    if proj in ("gate_proj", "up_proj"):
        return "neurons", rows
    if proj == "o_proj":
        return "heads", sorted({c // HEAD_DIM for c in cols})
    return "rows", rows


def writes_residual(name):
    return parse(name)[2] in ("down_proj", "o_proj", "out_proj")


def lens(vec, k=12):
    norm, emb = readout()
    logits = emb @ (vec * norm)
    tok = tokenizer()
    top = torch.topk(logits, k).indices.tolist()
    bot = torch.topk(-logits, k).indices.tolist()
    return [tok.decode([i]) for i in top], [tok.decode([i]) for i in bot]


def anatomy(sessions):
    total = None
    rows, lens_rows, dirs = [], [], {}
    for s in sessions:
        info = json.loads((s.record / "checkpoint.json").read_text())
        for name, d in deltas(s).items():
            if total is None:
                with safe_open(_base_file(), "pt") as f:
                    total = sum(int(np.prod(f.get_slice(k).get_shape())) for k in f.keys())
            w = base_tensor(name)
            layer, mod, proj = parse(name)
            kind, ids = units(name, d)
            u, sv, vh = torch.linalg.svd(d, full_matrices=False)
            rows.append({"session": s.name, "editor": s.editor, "domain": s.domain, "tensor": name, "layer": layer,
                         "module": f"{mod}.{proj}", "changed": int((d != 0).sum()), "share_of_tensor": float((d != 0).float().mean()),
                         "share_of_model": int((d != 0).sum()) / total, "relative_norm": float(d.norm() / w.norm()),
                         "effective_rank_99": effective_rank(d), "top_sv_share": float(sv[0] ** 2 / (sv ** 2).sum()),
                         "unit_kind": kind, "n_units": len(ids), "units": " ".join(map(str, ids[:40])),
                         "reported_relative": info["tensors"][name]["relative"]})
            if writes_residual(name):
                dirs[(s.name, name)] = u[:, 0] * sv[0]
                up, down = lens(u[:, 0])
                lens_rows.append({"session": s.name, "tensor": name, "what": "leading output direction (sign arbitrary)",
                                  "promotes": " | ".join(up), "suppresses": " | ".join(down)})
                col_norm = d.norm(dim=0)
                cols = torch.argsort(col_norm, descending=True)[:8]
                for c in cols.tolist():
                    if col_norm[c] == 0:
                        continue
                    up, down = lens(d[:, c])
                    unit = c // HEAD_DIM if proj == "o_proj" else c
                    lens_rows.append({"session": s.name, "tensor": name,
                                      "what": f"{'head' if proj == 'o_proj' else 'neuron'} {unit} (col {c}), positive activation",
                                      "promotes": " | ".join(up), "suppresses": " | ".join(down)})
    return pd.DataFrame(rows), pd.DataFrame(lens_rows), dirs


def cosine(dirs, t12):
    keep = [k for k in dirs if t12[(t12.session == k[0]) & (t12.tensor == k[1])].relative_norm.iloc[0] >= 0.005]
    m = torch.stack([dirs[k] / dirs[k].norm() for k in keep])
    c = (m @ m.T).abs().numpy()
    labels = [f"{k[0].replace('-r1', '')} L{parse(k[1])[0]} {parse(k[1])[2]}" for k in keep]
    df = pd.DataFrame(c, index=labels, columns=labels)
    fig, ax = figs.plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(c, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=6)
    ax.set_yticks(range(len(labels)), labels, fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.7, label="|cosine| of leading output directions")
    ax.set_title("Edits compared in residual-stream space")
    figs.save(fig, "F7_direction_cosine")
    return df


def save_sparse(sessions):
    for s in sessions:
        out = {}
        for name, d in deltas(s).items():
            with safe_open(str(s.record / "gl-work" / "edits" / f"{name}.safetensors"), "pt") as f:
                edited = f.get_tensor(next(iter(f.keys())))
            cols = torch.nonzero(d.abs().sum(0) > 0).flatten()
            rows = torch.nonzero(d.abs().sum(1) > 0).flatten()
            if len(cols) * d.shape[0] <= len(rows) * d.shape[1]:
                out[f"{name}::cols"], out[f"{name}::values"] = cols, edited[:, cols].contiguous()
            else:
                out[f"{name}::rows"], out[f"{name}::values"] = rows, edited[rows, :].contiguous()
        save_file(out, str(config.out("edits", f"{s.name}.safetensors")),
                  metadata={"base": "Qwen/Qwen3.5-0.8B@" + config.BASE_MODEL_REVISION,
                            "how": "edited tensor = base tensor with the listed rows or columns replaced by values"})


def apply_sparse(path, name, base):
    t = base.clone()
    with safe_open(str(path), "pt") as f:
        keys = set(f.keys())
        vals = f.get_tensor(f"{name}::values")
        if f"{name}::cols" in keys:
            t[:, f.get_tensor(f"{name}::cols")] = vals
        else:
            t[f.get_tensor(f"{name}::rows"), :] = vals
    return t


def run(sessions=None):
    sessions = sessions or config.SESSIONS
    t12, t13, dirs = anatomy(sessions)
    tables.write(t12, "T12_anatomy", "One row per edited tensor. effective_rank_99 = singular values holding 99% of the change's energy.")
    tables.write(t13, "T13_logit_lens", "Readout of output-side changes through the final norm (1 + weight) and the tied unembedding.")
    c = cosine(dirs, t12)
    c.to_csv(config.out("tables", "T12b_direction_cosine.csv"))
    save_sparse(sessions)
    return t12


if __name__ == "__main__":
    t = run()
    print(t[["session", "tensor", "changed", "relative_norm", "effective_rank_99", "top_sv_share", "unit_kind", "n_units", "units"]].to_string())
