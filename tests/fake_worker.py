"""Deterministic stand-in for wsp.worker, speaking the same JSON-lines protocol.

Usage: python tests/fake_worker.py SESSION_DIR
The original model answers problems whose number is a multiple of 4 and loops on the rest; the edited
model answers even-numbered problems and gives a wrong answer on odd ones.
A file named CRASH in SESSION_DIR makes the next generate exit the process (and removes the file).
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wsp.wire import serve  # noqa: E402

session = Path(sys.argv[1])
edits = session / "work" / "edits"
edits.mkdir(parents=True, exist_ok=True)


def names():
    return sorted(path.name for path in edits.iterdir())


def sync():
    return {"checksum": hashlib.sha256(json.dumps(names()).encode()).hexdigest(),
            "tensors": {name: {"changed": 1, "relative": 0.1} for name in names()}}


def answer(model, item, dataset):
    right = r"\boxed{42}" if dataset == "gsm8k" else "```python\ndef f():\n    return 1\n```"
    if "text" in item:
        return "custom</think>ok", "ok", "stop"
    number = int(item["id"].rsplit("/", 1)[-1])
    if number % (4 if model == "original" else 2) == 0:
        return f"short</think>{right}", right, "stop"
    if model == "original":
        return "Wait. " * 50, "", "length"
    return r"short</think>\boxed{0}", r"\boxed{0}", "stop"


def generate(pass_dir, dataset, items, models, n=1, max_tokens=None, cache_dir=None, activations=None):
    if (session / "CRASH").exists():
        (session / "CRASH").unlink()
        sys.exit(3)
    rows = []
    for model in models:
        for item in items:
            for sample in range(n):
                raw, final, reason = answer(model, item, dataset)
                rows.append({"id": item["id"], "sample": sample, "model": model, "raw": raw, "final": final,
                             "tokens": len(raw.split()), "finish_reason": reason,
                             "cached": model == "original" and sample == 0 and max_tokens == 32768
                             and "text" not in item})
    Path(pass_dir).mkdir(parents=True, exist_ok=True)
    (Path(pass_dir) / "generations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return {"outputs": [{k: v for k, v in row.items() if k != "raw"} for row in rows], "seconds": 0.01}


def record(pass_dir, grades):
    (Path(pass_dir) / "grades.json").write_text(json.dumps(grades))
    return {"rows": len(grades)}


def teacher_forced(pass_dir, models, texts=None, chats=None, ret=None):
    count = len(texts if texts is not None else chats)
    if count > 4:
        raise ValueError("too many texts for the fake worker")
    return {"texts": [{"index": i, "tokens": 5} for i in range(count)], "tokens": 5 * count, "files": count,
            "hidden_layers": (ret or {}).get("hidden_states", []), "mlp_layers": [], "attn_layers": []}


handlers = {"ready": lambda: {"gpu": "fake", "weights_sha256": "fake-base"}, "sync": sync, "generate": generate, "record": record,
            "teacher_forced": teacher_forced,
            "export": lambda output: {"changes": [{"tensor": name} for name in names()], "checksum": "delta",
                                      "output": output}}
print("INFO noise line from a library", flush=True)
serve(handlers, sys.stdin, sys.stdout)
