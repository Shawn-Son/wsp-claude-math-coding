"""Deterministic stand-in for wsp.worker, speaking the same JSON-lines protocol.

Usage: python tests/fake_worker.py SESSION_DIR
A file named CRASH in SESSION_DIR makes the next generate exit the process (and removes the file).
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wsp.worker import serve  # noqa: E402

session = Path(sys.argv[1])
session.mkdir(parents=True, exist_ok=True)
state = {"ops": [], "vectors": {}}
WEIGHTS = {"model.language_model.layers.0.mlp.down_proj.weight": [4, 3],
           "model.language_model.layers.0.input_layernorm.weight": [4]}


def checksum():
    return hashlib.sha256(json.dumps(state["ops"], sort_keys=True).encode()).hexdigest()


def generate(rows, dataset):
    if (session / "CRASH").exists():
        (session / "CRASH").unlink()
        sys.exit(3)
    outputs = []
    for row in rows:
        body = ("think " * 7000) if row["id"].endswith("7") else "short reasoning"
        answer = r"\boxed{42}" if dataset == "gsm8k" else "```python\ndef f():\n    return 1\n```"
        raw = f"{body}</think>{answer}"
        outputs.append({"id": row["id"], "raw": raw, "final": answer, "tokens": len(raw.split()),
                        "finish_reason": "length" if row["id"].endswith("7") else "stop"})
    return {"outputs": outputs, "seconds": 0.01}


def edit(name, op):
    if name not in WEIGHTS:
        raise ValueError("Tensor is outside the editable allowlist")
    resolved = dict(op)
    for field in ("vector", "u", "v"):
        if isinstance(op.get(field), str):
            resolved[field] = state["vectors"][op[field]]
    state["ops"].append({"name": name, "op": resolved})
    return {"changed": 3, "l2": 0.5, "resolved": resolved, "revision": len(state["ops"])}


def replay(ops, reset=False):
    if reset:
        state["ops"] = []
    state["ops"].extend(ops)
    return {"revision": len(state["ops"]), "checksum": checksum()}


def vector_op(op):
    if op.get("op") == "mean":
        state["vectors"][op["out"]] = [1.0, 0.0, 0.0, 0.0]
        return {"name": op["out"], "dim": 4, "norm": 1.0}
    return {"vectors": state["vectors"]}


handlers = {
    "ready": lambda: {"gpu": "fake", "revision": len(state["ops"])},
    "generate": generate,
    "probe": lambda items, dataset, name, capture=512: {"set": name, "items": [{"id": i["id"]} for i in items]},
    "list_weights": lambda: WEIGHTS,
    "read_weights": lambda name, offset, count: [0.0] * count,
    "weight_query": lambda name, op: {"op": op["op"]},
    "vector_op": vector_op,
    "logit_lens": lambda vector, k=20: [{"token": "Wait", "id": 1, "logit": 9.0}],
    "edit": edit,
    "replay": replay,
    "checksum": checksum,
    "export": lambda output: {"changes": [{"tensor": e["name"], "changed": 3, "l2": 0.5} for e in state["ops"]],
                              "checksum": checksum(), "output": output},
}
print("INFO noise line from a library", flush=True)
serve(handlers, sys.stdin, sys.stdout)
