"""Edit rules shared by the kernel, the worker and the controller: which tensors may change and how
an edit folder (one full tensor per file) is checked, stored and exported."""
import hashlib
import math
import shutil
import tempfile
from pathlib import Path

from .io import digest


class WorkerError(RuntimeError):
    """The GPU worker failed for infrastructure reasons; the pass is refunded."""


LAYER_PREFIX = "model.language_model.layers."
NUM_LAYERS = 24
LAYER_MODULES = {"self_attn", "linear_attn", "mlp"}
LAYER_NORMS = {"input_layernorm", "post_attention_layernorm"}


def editable(name):
    """Internal text-decoder weights only.

    The output layer is tied to embed_tokens, so both are excluded with the final norm,
    the unused multi-token-prediction head and the vision tower.
    """
    if not name.startswith(LAYER_PREFIX) or not name.endswith(".weight"):
        return False
    parts = name[len(LAYER_PREFIX):].split(".")
    if not parts[0].isdigit() or int(parts[0]) >= NUM_LAYERS:
        return False
    if parts[1] in LAYER_NORMS:
        return len(parts) == 3
    return parts[1] in LAYER_MODULES and len(parts) >= 4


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


def edit_summary(original, edited):
    """How much an edited tensor differs from the original after casting to the stored dtype."""
    import torch

    delta = edited.float() - original.float()
    return {"changed": int(torch.count_nonzero(edited != original)),
            "relative": float(delta.norm() / original.float().norm().clamp_min(1e-12))}


def check_edit(name, tensor, original):
    """Validate a proposed replacement for `name` and return it in the original's dtype."""
    import torch

    if not editable(name):
        raise ValueError(f"{name} is outside the editable tensors")
    if not isinstance(tensor, torch.Tensor):
        tensor = torch.as_tensor(tensor)
    if tuple(tensor.shape) != tuple(original.shape):
        raise ValueError(f"Shape {tuple(tensor.shape)} differs from the original {tuple(original.shape)}")
    if not torch.isfinite(tensor.float()).all():
        raise ValueError("Edit contains non-finite values")
    edited = tensor.detach().to("cpu", original.dtype).contiguous()
    base, new = original.float(), edited.float()
    scale = float((base * new).sum() / (base * base).sum().clamp_min(1e-12))
    if abs(scale - 1) > 1e-3 and torch.allclose(new, scale * base, rtol=2e-2, atol=1e-6):
        raise ValueError("Multiplying a whole tensor by a constant is out of scope")
    return edited


def _edit_file(folder, name):
    return Path(folder) / f"{name}.safetensors"


def save_tensor(folder, name, tensor):
    from safetensors.torch import save_file

    Path(folder).mkdir(parents=True, exist_ok=True)
    temporary = Path(folder) / f".{name}.tmp"
    save_file({"tensor": tensor}, temporary)
    temporary.replace(_edit_file(folder, name))


def edit_names(folder):
    return sorted(path.name.removesuffix(".safetensors") for path in Path(folder).glob("*.safetensors"))


def load_edits(folder):
    from safetensors.torch import load_file

    return {name: load_file(_edit_file(folder, name))["tensor"] for name in edit_names(folder)}


def folder_checksum(folder):
    state = hashlib.sha256()
    for name in edit_names(folder):
        state.update(name.encode())
        state.update(_edit_file(folder, name).read_bytes())
    return state.hexdigest()
