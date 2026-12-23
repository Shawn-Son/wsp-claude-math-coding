"""Which weights each session changed, counted from the checkpoint files under runs/checkpoints/ (not distributed).

The unedited tensor is the one that at least two of three sessions share, so no separate copy of the model is needed.
A second count next to results/tables/T12_anatomy.csv; it adds the norm of the change.

    python -m analysis.gains.edits     about 20 seconds with 4 processes

Writes edits.csv (one row per session; share and norm_share in %, norm_all for the whole unedited model) and
edits_tensors.csv (one row per changed tensor).
"""
import glob
import re
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from .. import config
from . import stated_answers as sa

SESSIONS = ["sonnet-math-r1", "opus-math-r1", "fable-math-r1", "fable-math-r1-round2", "sonnet-coding-r1",
            "opus-coding-r1", "fable-coding-r1"]
REF = ["sonnet-math-r1", "opus-math-r1", "sonnet-coding-r1"]
PARTS = 4


def one(part):
    import torch
    from safetensors import safe_open
    torch.set_num_threads(2)
    C = {n: safe_open(glob.glob(str(config.RUNS / "checkpoints" / n / "*.safetensors"))[0], "pt") for n in SESSIONS}
    rows, total, square = [], 0, 0.0
    for k in sorted(C[REF[0]].keys())[part::PARTS]:
        T = {n: C[n].get_tensor(k) for n in SESSIONS}
        a, b, c = (T[n] for n in REF)
        base = a if torch.equal(a, b) or torch.equal(a, c) else b
        assert sum(torch.equal(base, T[n]) for n in REF) >= 2, k
        total += base.numel()
        w = base.double().pow(2).sum().item()
        square += w
        name = re.sub(r"model\.language_model\.layers\.(\d+)\.(.*)\.weight", r"L\1.\2", k)
        for n in SESSIONS:
            if torch.equal(T[n], base):
                continue
            d = T[n].float() - base.float()
            s2 = torch.linalg.svdvals(d) ** 2
            e = s2.sum().item()
            rows.append(dict(session=n, tensor=name, changed=int((d != 0).sum()), rows=int((d != 0).any(1).sum()),
                             columns=int((d != 0).any(0).sum()), square=e, relative_norm=100 * (e / w) ** 0.5,
                             rank=int((s2.cumsum(0) / e < 0.99).sum()) + 1))
    return rows, total, square


def run():
    with ProcessPoolExecutor(PARTS) as ex:
        parts = list(ex.map(one, range(PARTS)))
    t = pd.DataFrame([r for p in parts for r in p[0]])
    total, square = sum(p[1] for p in parts), sum(p[2] for p in parts)
    t["layer"] = t.tensor.str.extract(r"L(\d+)").astype(int)
    t = t.sort_values(["session", "layer", "tensor"])
    g = t.groupby("session")
    s = pd.DataFrame(dict(tensors=g.size(), changed=g.changed.sum(), norm=g.square.sum() ** 0.5,
                          columns=g.columns.sum())).reindex(SESSIONS)
    s["share"], s["norm_share"] = 100 * s.changed / total, 100 * s.norm / square ** 0.5
    s["all_weights"], s["norm_all"] = total, square ** 0.5
    s.reset_index().to_csv(sa.out("edits.csv"), index=False)
    t.drop(columns="square").to_csv(sa.out("edits_tensors.csv"), index=False)
    print(s.round(4).to_string())


if __name__ == "__main__":
    run()
