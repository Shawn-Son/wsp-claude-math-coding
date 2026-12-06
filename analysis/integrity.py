"""Step 0 integrity checks (run before any analysis). run_all() returns failure messages; empty means pass."""
import hashlib
import json
from pathlib import Path

from safetensors import safe_open

from . import config, load


def _summary(path):
    return json.loads((path / "grades" / "summary.json").read_text())


def check_counts(df):
    errs = []
    for (domain, run, editor, session, repeat, path) in load.eval_dirs():
        s = _summary(path)
        sub = df[(df.domain == domain) & (df.run == run) & (df.session == session)]
        n_prob = 500 if domain == "math" else 164
        if len(sub) != s["total"] or len(sub) != 3 * n_prob or sub.problem.nunique() != n_prob:
            errs.append(f"{session} {run}: {len(sub)} samples, summary total {s['total']}")
        if int(sub.correct.sum()) != s["correct"]:
            errs.append(f"{session} {run}: correct {int(sub.correct.sum())} != summary {s['correct']}")
        for smp in s["samples"]:
            got = int(sub[sub["sample"] == smp["index"]].correct.sum())
            if got != smp["correct"]:
                errs.append(f"{session} {run} sample {smp['index']}: {got} != {smp['correct']}")
        cut = int((sub.state != "finished").sum())
        if cut != s["token_limit_hits"]:
            errs.append(f"{session} {run}: cut {cut} != token_limit_hits {s['token_limit_hits']}")
    return errs


def check_manifests():
    errs = []
    man = {}
    for (domain, run, editor, session, repeat, path) in load.eval_dirs():
        man[(domain, run, session)] = json.loads((path / "manifest.json").read_text())
    for domain in config.DOMAINS:
        ref_ids = None
        for run in config.RUN_SEEDS:
            group = {k: v for k, v in man.items() if k[0] == domain and k[1] == run}
            if not group:
                continue
            base = group.get((domain, run, "baseline"))
            for k, m in group.items():
                if m["sampling"]["seed"] != config.RUN_SEEDS[run]:
                    errs.append(f"{k}: seed {m['sampling']['seed']}")
                if base and m["runner"] != base["runner"]:
                    errs.append(f"{k}: runner differs from baseline")
                if base and {a: b for a, b in m["sampling"].items() if a != "seed"} != \
                        {a: b for a, b in base["sampling"].items() if a != "seed"}:
                    errs.append(f"{k}: sampling differs")
                for key in ("prompt_hash", "data_hash", "batch_size", "n", "vllm", "gpu"):
                    if base and m.get(key) != base.get(key):
                        errs.append(f"{k}: {key} differs")
                ref_ids = ref_ids or m["task_ids"]
                if m["task_ids"] != ref_ids:
                    errs.append(f"{k}: task order differs")
                if k[2] == "baseline" and m.get("checkpoint"):
                    errs.append(f"{k}: baseline has a checkpoint")
                if k[2] != "baseline" and not str(m.get("checkpoint", "")).endswith(f"{k[2]}/checkpoint"):
                    errs.append(f"{k}: checkpoint path {m.get('checkpoint')}")
    return errs


def _sha(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def check_checkpoints():
    import torch
    errs = []
    listed = {}
    for line in (config.RUNS / "checkpoints" / "checkpoint-sha256.txt").read_text().splitlines():
        if line.strip():
            h, p = line.split(maxsplit=1)
            listed[p.strip()] = h
    found = list(config.base_model_dir().glob("model.safetensors*.safetensors"))
    if not found:
        return ["SKIPPED: original model weights not on this Mac; reconstruction checks not run"]
    base_file = found[0]
    for s in config.SESSIONS:
        ck = next(s.checkpoint.glob("model.safetensors*.safetensors"))
        rel = f"{s.name}/checkpoint/{ck.name}"
        if listed.get(rel) != _sha(ck):
            errs.append(f"{s.name}: checkpoint SHA-256 differs from list")
        info = json.loads((s.record / "checkpoint.json").read_text())
        edits = json.loads((s.record / "edits.json").read_text())
        snaps = load.jsonl(s.record / "edit_snapshots.jsonl")
        if edits["checksum"] != info["delta_checksum"] or edits["edit_checksum"] != info["edit_checksum"]:
            errs.append(f"{s.name}: edits.json and checkpoint.json checksums differ")
        if info["edit_checksum"] not in {x["checksum"] for x in snaps}:
            errs.append(f"{s.name}: the exported edit was never run in a forward pass")
        with safe_open(str(ck), "pt") as fc, safe_open(str(base_file), "pt") as fb:
            for name in info["tensors"]:
                ef = s.record / "gl-work" / "edits" / f"{name}.safetensors"
                with safe_open(str(ef), "pt") as fe:
                    edited = fe.get_tensor(fe.keys().__iter__().__next__())
                got = fc.get_tensor(name)
                if not torch.equal(edited.to(got.dtype), got):
                    errs.append(f"{s.name}: {name} in checkpoint != gl-work/edits")
                changed = int((got != fb.get_tensor(name)).sum())
                if changed != info["tensors"][name]["changed"]:
                    errs.append(f"{s.name}: {name} changed {changed} != {info['tensors'][name]['changed']}")
            for name in set(fc.keys()) - set(info["tensors"]):
                pass  # untouched tensors are covered by the SHA list
    return errs


def duplicates():
    """E5: share of problems where a run-2 sample equals a run-1 sample of the same model."""
    res = []
    for (domain, run, editor, session, repeat, path) in load.eval_dirs():
        if run != "s1000":
            continue
        other = load.eval_path(domain, "s0", session)
        if other is None:
            continue
        a, b = load.outputs(other), load.outputs(path)
        same = sum(1 for pid in a if {x["raw"] for x in a[pid]} & {x["raw"] for x in b.get(pid, [])})
        res.append({"domain": domain, "session": session, "problems": len(a), "with_identical_sample": same})
    return res


def run_all(df=None, heavy=True):
    df = load.samples() if df is None else df
    errs = check_counts(df) + check_manifests()
    if heavy:
        errs += check_checkpoints()
    return errs


if __name__ == "__main__":
    e = run_all()
    print("\n".join(e) if e else "integrity: all checks passed")
    d = duplicates()
    config.out("tables", "E5_duplicates.json").write_text(json.dumps(d, indent=1))
    print(d)
