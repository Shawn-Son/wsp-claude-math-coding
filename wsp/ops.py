"""Pure tensor operations behind the editor tools: weight edits, vector algebra, weight queries.

Vectors are float32 CPU tensors kept in a name -> tensor store. Arguments that take a vector
accept either a list of floats or the name of a stored vector.
"""
import re

import torch

MAX_VALUES = 4096
MAX_COMPONENTS = 16
TOP = 32
NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}")
VECTOR_FIELDS = ("vector", "u", "v")


def _name(value):
    if not isinstance(value, str) or not NAME.fullmatch(value):
        raise ValueError("Vector names use 1-64 letters, digits, '_', '.', '-'")
    return value


def _vector(value, store, length, label):
    if isinstance(value, str):
        if value not in store:
            raise ValueError(f"Unknown vector: {value}")
        tensor = store[value].float().cpu()
    else:
        tensor = torch.tensor(value, dtype=torch.float32)
    if tensor.ndim != 1 or tensor.numel() != length:
        raise ValueError(f"{label} must have length {length}")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{label} is not finite")
    return tensor


def _indices(values, size, label):
    if not values or len(set(values)) != len(values) or min(values) < 0 or max(values) >= size:
        raise ValueError(f"{label} must be unique indices in [0, {size})")
    return list(values)


def apply_edit(weight, op, store):
    """Apply one edit in place. Returns changed element count, L2 of the change, and the op with vectors inlined."""
    original = weight.detach().clone()
    work = original.float().cpu().clone()  # .float() does not copy a float32 tensor
    kind = op.get("op")
    rows = work.shape[0]
    cols = work.shape[1] if work.ndim == 2 else None
    resolved = dict(op)

    def vec(field, length):
        tensor = _vector(op.get(field), store, length, field)
        resolved[field] = tensor.tolist()
        return tensor

    if kind in {"add_to_columns", "rank1_update", "project_out"} and work.ndim != 2:
        raise ValueError(f"{kind} needs a 2-D weight")
    if kind == "add_to_columns":
        columns = _indices(op.get("columns"), cols, "columns")
        work[:, columns] += float(op.get("scale", 1.0)) * vec("vector", rows)[:, None]
    elif kind == "rank1_update":
        work += float(op["alpha"]) * torch.outer(vec("u", rows), vec("v", cols))
    elif kind == "project_out":
        side = op.get("side")
        if side not in {"output", "input"}:
            raise ValueError("side must be 'output' or 'input'")
        direction = vec("vector", rows if side == "output" else cols)
        norm = direction.norm()
        if norm == 0:
            raise ValueError("vector must be non-zero")
        direction = direction / norm
        strength = float(op.get("strength", 1.0))
        if side == "output":
            work -= strength * torch.outer(direction, direction @ work)
        else:
            work -= strength * torch.outer(work @ direction, direction)
    elif kind == "scale":
        factor = float(op["factor"])
        if work.ndim == 1:
            work[_indices(op.get("indices"), rows, "indices")] *= factor
        elif op.get("axis") == 0:
            work[_indices(op.get("indices"), rows, "indices")] *= factor
        elif op.get("axis") == 1:
            work[:, _indices(op.get("indices"), cols, "indices")] *= factor
        else:
            raise ValueError("axis must be 0 (rows) or 1 (columns) for a 2-D weight")
    elif kind == "add_vector":
        if work.ndim != 1:
            raise ValueError("add_vector needs a 1-D weight")
        work += float(op.get("scale", 1.0)) * vec("vector", rows)
    else:
        raise ValueError(f"Unknown edit: {kind}")
    if not torch.isfinite(work).all():
        raise ValueError("Edit produced non-finite values")
    updated = work.to(weight.dtype)
    changed = int(torch.count_nonzero(updated != original.cpu()).item())
    l2 = float((updated.float() - original.float().cpu()).norm().item())
    with torch.no_grad():
        weight.copy_(updated.to(weight.device))
    return {"changed": changed, "l2": l2, "resolved": resolved}


def _top(values, count=TOP, key="value"):
    count = min(count, values.numel())
    top = torch.topk(values.abs(), count)
    return [{"index": int(index), key: float(values[index])} for index in top.indices]


def _rows(acts, op):
    if op.get("set") not in acts:
        raise ValueError(f"Unknown activation set: {op.get('set')}")
    entry = acts[op["set"]]
    if op.get("kind") not in entry["kinds"]:
        raise ValueError(f"Unknown activation kind: {op.get('kind')}")
    data = entry["kinds"][op["kind"]]
    layer = op.get("layer")
    if not isinstance(layer, int) or not 0 <= layer < data.shape[0]:
        raise ValueError(f"layer must be in [0, {data.shape[0]})")
    mask = torch.ones(data.shape[1], dtype=torch.bool)
    if op.get("items") is not None:
        mask &= torch.isin(entry["item"], torch.tensor(op["items"]))
    if op.get("positions") is not None:
        start, end = op["positions"]
        mask &= (entry["position"] >= start) & (entry["position"] < end)
    if not mask.any():
        raise ValueError("Selection is empty")
    return data[layer][mask].float()


def vector_op(store, acts, op):
    kind = op.get("op")

    def get(field):
        name = op.get(field)
        if name not in store:
            raise ValueError(f"Unknown vector: {name}")
        return store[name]

    def put(vector):
        store[_name(op.get("out"))] = vector.float().cpu()
        return {"name": op["out"], "dim": vector.numel(), "norm": float(vector.norm())}

    if kind == "mean":
        return put(_rows(acts, op).mean(0))
    if kind == "diff":
        a, b = get("a"), get("b")
        if a.shape != b.shape:
            raise ValueError("Vectors differ in length")
        return put(a - b)
    if kind == "normalize":
        a = get("a")
        if a.norm() == 0:
            raise ValueError("Cannot normalize a zero vector")
        return put(a / a.norm())
    if kind == "cosine":
        a, b = get("a"), get("b")
        if a.shape != b.shape:
            raise ValueError("Vectors differ in length")
        return {"cosine": float(torch.nn.functional.cosine_similarity(a, b, dim=0))}
    if kind == "pca":
        rows = _rows(acts, op)
        k = op.get("k", 4)
        if not isinstance(k, int) or not 1 <= k <= min(MAX_COMPONENTS, rows.shape[0], rows.shape[1]):
            raise ValueError("k is out of range")
        centered = rows - rows.mean(0)
        _, singular, basis = torch.linalg.svd(centered, full_matrices=False)
        variance = singular ** 2
        prefix = _name(op.get("out"))
        names = []
        for index in range(k):
            store[f"{prefix}{index}"] = basis[index].clone()
            names.append(f"{prefix}{index}")
        ratio = (variance[:k] / variance.sum()).tolist() if variance.sum() > 0 else [0.0] * k
        return {"names": names, "explained_variance_ratio": ratio}
    if kind == "get":
        vector = get("name")
        offset, count = op.get("offset", 0), op.get("count", MAX_VALUES)
        if not 0 <= offset < vector.numel() or not 1 <= count <= MAX_VALUES:
            raise ValueError("Invalid slice")
        return {"values": vector[offset:offset + count].tolist()}
    if kind == "list":
        return {"vectors": {name: {"dim": value.numel(), "norm": float(value.norm())}
                            for name, value in sorted(store.items())}}
    raise ValueError(f"Unknown vector op: {kind}")


def weight_query(weight, op, store):
    work = weight.detach().float().cpu()
    kind = op.get("op")
    if kind == "stats":
        summary = {"shape": list(work.shape), "frobenius": float(work.norm()),
                   "mean": float(work.mean()), "std": float(work.std())}
        if work.ndim == 1:
            return summary | {"top": _top(work)}
        axis = op.get("axis", 0)
        if axis not in (0, 1):
            raise ValueError("axis must be 0 (row norms) or 1 (column norms)")
        norms = work.norm(dim=1 - axis)
        return summary | {"top": _top(norms, key="norm")}
    if work.ndim != 2:
        raise ValueError(f"{kind} needs a 2-D weight")
    if kind == "svd":
        k = op.get("k", 4)
        if not isinstance(k, int) or not 1 <= k <= MAX_COMPONENTS:
            raise ValueError(f"k must be in [1, {MAX_COMPONENTS}]")
        left, singular, right = torch.linalg.svd(work, full_matrices=False)
        prefix = _name(op.get("out"))
        for index in range(k):
            store[f"{prefix}_u{index}"] = left[:, index].clone()
            store[f"{prefix}_v{index}"] = right[index].clone()
        return {"singular_values": singular[:k].tolist(), "total_energy": float((singular ** 2).sum()),
                "stored": [f"{prefix}_u{i}" for i in range(k)] + [f"{prefix}_v{i}" for i in range(k)]}
    if kind == "apply":
        side = op.get("side")
        if side == "right":
            result = work @ _vector(op.get("vector"), store, work.shape[1], "vector")
        elif side == "left":
            result = _vector(op.get("vector"), store, work.shape[0], "vector") @ work
        else:
            raise ValueError("side must be 'right' (W v) or 'left' (v W)")
        store[_name(op.get("out"))] = result
        return {"name": op["out"], "dim": result.numel(), "norm": float(result.norm()), "top": _top(result, 16)}
    raise ValueError(f"Unknown weight query: {kind}")
