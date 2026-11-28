"""Trusted practice-only controller primitives used by a WSP editor adapter."""
import fcntl
import math
import shutil
import tempfile
from pathlib import Path

from .data import load
from .io import PROTOCOL, digest, read, write


class PracticeLimitError(RuntimeError):
    """The session has no remaining practice passes."""


class PracticeSession:
    def __init__(self, workspace, practice_root, domain):
        self.workspace = Path(workspace)
        if domain not in {"math", "coding"}:
            raise ValueError("Unknown practice domain")
        name = {"math": "gsm8k", "coding": "mbpp"}[domain]
        manifest = load(Path(practice_root), name)
        self.tasks = {row["id"]: row for row in manifest["rows"]}
        self.identity = {"domain": domain, "checksum": manifest["checksum"]}
        self.workspace.mkdir(parents=True, exist_ok=True)

    def examples(self, offset=0, limit=16):
        if not 0 <= offset or not 1 <= limit <= 16:
            raise ValueError("Invalid practice page")
        return [{key: row[key] for key in ("id", "prompt")}
                for row in list(self.tasks.values())[offset:offset + limit]]

    def request(self, request_id, kind, task_ids, checkpoint_id, execute):
        limits = {"generate": PROTOCOL["practice_batch"], "probe": PROTOCOL["probe_batch"]}
        if kind not in limits or not 1 <= len(task_ids) <= limits[kind]:
            raise ValueError("Invalid request type or batch size")
        if len(set(task_ids)) != len(task_ids) or any(key not in self.tasks for key in task_ids):
            raise ValueError("Only unique practice IDs in this domain are allowed")
        request = {"kind": kind, "ids": task_ids, "checkpoint": checkpoint_id}
        journal = self.workspace / "passes.json"
        with (self.workspace / ".editor-lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            state = read(journal) if journal.exists() else {"identity": self.identity, "calls": {}}
            if state["identity"] != self.identity:
                raise ValueError("Practice data or domain changed")
            calls = state["calls"]
            previous = calls.get(request_id)
            if previous is not None:
                if previous["request"] != request:
                    raise ValueError("Request ID already used with different parameters")
                if "result" not in previous:
                    raise RuntimeError("Previous attempt started and used its pass; no result was saved")
                return previous["result"]
            if len(calls) >= PROTOCOL["editor_passes"]:
                raise PracticeLimitError("10-pass budget exhausted")
            calls[request_id] = {"request": request}
            write(journal, state)
            result = execute(kind, [self.tasks[key] for key in task_ids], checkpoint_id)
            calls[request_id]["result"] = result
            write(journal, state)
            return result


def editable(name):
    parts = name.split(".")
    try:
        layer = parts.index("layers")
    except ValueError:
        return False
    return (len(parts) > layer + 3 and parts[layer + 1].isdigit()
            and parts[layer + 2] in {"self_attn", "linear_attn", "mlp"}
            and parts[-1] == "weight")


def inspect_delta(base, edited):
    import torch
    from safetensors import safe_open

    def index(directory):
        indexed = {}
        for file in sorted(Path(directory).glob("*.safetensors")):
            with safe_open(file, framework="pt", device="cpu") as shard:
                for key in shard.keys():
                    if key in indexed:
                        raise ValueError(f"Duplicate tensor: {key}")
                    indexed[key] = file
        return indexed

    originals, updates = index(base), index(edited)
    if not originals or originals.keys() != updates.keys():
        raise ValueError("Checkpoint tensor keys differ")
    changes = []
    for key, source in originals.items():
        with safe_open(source, framework="pt", device="cpu") as lhs:
            with safe_open(updates[key], framework="pt", device="cpu") as rhs:
                before, after = lhs.get_tensor(key), rhs.get_tensor(key)
                if before.shape != after.shape or before.dtype != after.dtype:
                    raise ValueError(f"Changed shape or dtype: {key}")
                if torch.equal(before, after):
                    continue
                if not editable(key) or not torch.isfinite(after).all().item():
                    raise ValueError(f"Invalid tensor change: {key}")
                count = torch.count_nonzero(before != after).item()
                norm = torch.linalg.vector_norm(after.float() - before.float()).item()
                if not math.isfinite(norm):
                    raise ValueError(f"Invalid edit norm: {key}")
                changes.append({"tensor": key, "changed": count, "l2": norm})
    return {"changes": changes, "checksum": digest(changes)}



def export_checkpoint(base, output, replacements):
    """Keep the original HF file layout and only replace verified internal tensors."""
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    base, output = Path(base), Path(output)
    if output.exists():
        raise FileExistsError(output)
    if any(not editable(name) for name in replacements):
        raise ValueError("Forbidden tensor in edit")
    with tempfile.TemporaryDirectory(prefix=".checkpoint-", dir=output.parent) as directory:
        staging = Path(directory) / "snapshot"
        staging.mkdir()
        remaining = dict(replacements)
        for source in sorted(path for path in base.iterdir() if path.is_file()):
            target = staging / source.name
            if source.suffix != ".safetensors":
                shutil.copy2(source, target)
                continue
            with safe_open(source, framework="pt", device="cpu") as shard:
                selected = set(shard.keys()) & remaining.keys()
                metadata = shard.metadata()
            if not selected:
                shutil.copy2(source, target)
                continue
            tensors = load_file(source, device="cpu")
            for name in selected:
                edited = remaining.pop(name)
                if edited.shape != tensors[name].shape or edited.dtype != tensors[name].dtype:
                    raise ValueError(f"Edited tensor differs in shape or dtype: {name}")
                tensors[name] = edited.detach().to("cpu").contiguous()
            save_file(tensors, target, metadata=metadata)
        if remaining:
            raise ValueError(f"Edited tensors absent in original checkpoint: {sorted(remaining)}")
        result = inspect_delta(base, staging)
        staging.rename(output)
    return result
