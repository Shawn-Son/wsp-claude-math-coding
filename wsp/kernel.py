"""The editor's Python kernel: a persistent namespace for reading, analysing and editing weights.

python -m wsp.kernel SNAPSHOT POOL_FILE WORK
Runs on CPU inside an isolated container that sees only the model snapshot (read-only), the practice
pool file (read-only) and WORK (read-write). It speaks the same JSON-lines protocol as the GPU worker.
Edits are full tensors saved under WORK/edits; the worker applies that folder before each forward pass.
"""
import argparse
import ast
import contextlib
import hashlib
import importlib.abc
import io
import json
import signal
import sys
import time
import traceback
from pathlib import Path

from .editor import check_edit, edit_names, edit_summary, editable, load_edits, save_tensor
from .io import PROTOCOL
from .wire import protocol_stdout, serve

BLOCKED = ("transformers", "vllm", "huggingface_hub", "requests", "httpx", "aiohttp")
LIMITS = PROTOCOL["editor"]


class _Blocker(importlib.abc.MetaPathFinder):
    def __init__(self, names):
        self.names = names

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in self.names:
            raise ImportError(f"{fullname} is not available in the editing kernel")
        return None


def block_imports(names=BLOCKED):
    for name in list(sys.modules):
        if name.split(".")[0] in names:
            del sys.modules[name]
    sys.meta_path.insert(0, _Blocker(names))


def weights_sha256(snapshot):
    """sha256 of the model's weight file (of the per-file digests when there are several)."""
    digests = []
    for file in sorted(Path(snapshot).glob("*.safetensors")):
        state = hashlib.sha256()
        with file.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 24), b""):
                state.update(block)
        digests.append(state.hexdigest())
    if not digests:
        raise ValueError(f"No weight files in {snapshot}")
    return digests[0] if len(digests) == 1 else hashlib.sha256("".join(digests).encode()).hexdigest()


def tensor_index(snapshot):
    """Map every tensor name in the snapshot to the file that holds it."""
    from safetensors import safe_open

    index = {}
    for file in sorted(Path(snapshot).glob("*.safetensors")):
        with safe_open(file, framework="pt", device="cpu") as shard:
            for key in shard.keys():
                index[key] = file
    return index


def make_namespace(snapshot, pool_file, work, unedited=None, round1=None):
    import numpy
    import torch
    from safetensors import safe_open

    torch.set_grad_enabled(False)
    snapshot, work = Path(snapshot), Path(work)
    edits = work / "edits"
    edits.mkdir(parents=True, exist_ok=True)
    index = tensor_index(snapshot)

    def load_original(name):
        """Original tensor from the model files, as float32."""
        if name not in index:
            raise KeyError(f"Unknown tensor: {name}")
        with safe_open(index[name], framework="pt", device="cpu") as shard:
            return shard.get_tensor(name).float()

    def _stored(name):
        with safe_open(index[name], framework="pt", device="cpu") as shard:
            return shard.get_tensor(name)

    def load(name):
        """Current tensor (your saved edit if there is one, else the original), as float32."""
        if name in edit_names(edits):
            return load_edits(edits)[name].float()
        return load_original(name)

    def save_edit(name, tensor):
        """Replace `name` with `tensor` in the edit folder. Returns how much actually changed after bf16 rounding."""
        if name not in index:
            raise KeyError(f"Unknown tensor: {name}")
        original = _stored(name)
        edited = check_edit(name, tensor, original)
        save_tensor(edits, name, edited)
        return edit_summary(original, edited) | {"name": name}

    def drop_edit(name):
        """Remove your edit of `name`, restoring the original."""
        path = edits / f"{name}.safetensors"
        if not path.exists():
            raise KeyError(f"No saved edit for {name}")
        path.unlink()

    def edited():
        """Names of the tensors that currently have a saved edit."""
        return edit_names(edits)

    namespace = {"__name__": "__main__", "np": numpy, "torch": torch,
                 "NAMES": sorted(name for name in index if editable(name)), "ALL_NAMES": sorted(index),
                 "load": load, "load_original": load_original, "save_edit": save_edit, "drop_edit": drop_edit,
                 "edited": edited, "PRACTICE": json.loads(Path(pool_file).read_text()), "WORK": work}
    if unedited is not None:
        # Continued session: the snapshot is an edited checkpoint; this reads the model before any edit.
        first = tensor_index(unedited)

        def load_unedited(name):
            """Tensor of the unedited model (before the earlier session's edit), as float32."""
            if name not in first:
                raise KeyError(f"Unknown tensor: {name}")
            with safe_open(first[name], framework="pt", device="cpu") as shard:
                return shard.get_tensor(name).float()

        namespace["load_unedited"] = load_unedited
    if round1 is not None:
        namespace["ROUND1"] = Path(round1)
    tokenizer = snapshot / "tokenizer.json"
    if tokenizer.exists():
        from tokenizers import Tokenizer

        namespace["tok"] = Tokenizer.from_file(str(tokenizer))
    return namespace


class _Timeout(Exception):
    pass


def run_cell(namespace, code, seconds=LIMITS["code_seconds"], limit=LIMITS["output_chars"]):
    """Execute one cell in the persistent namespace; the value of a trailing expression is printed."""
    buffer = io.StringIO()
    ok = True
    start = time.monotonic()

    def expire(*_):
        raise _Timeout()

    previous = signal.signal(signal.SIGALRM, expire)
    signal.alarm(int(seconds))
    try:
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
            try:
                tree = ast.parse(code, "<cell>")
                last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
                exec(compile(tree, "<cell>", "exec"), namespace)
                if last is not None:
                    value = eval(compile(ast.Expression(last.value), "<cell>", "eval"), namespace)
                    if value is not None:
                        print(repr(value))
            except _Timeout:
                ok = False
                print(f"TimeoutError: the cell ran longer than {int(seconds)} seconds and was stopped")
            except BaseException:  # the cell's own errors, including SystemExit, are reported as text
                ok = False
                traceback.print_exc(file=buffer)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    text = buffer.getvalue()
    if len(text) > limit:
        text = text[:limit] + f"\n[output cut at {limit} of {len(text)} characters]"
    return {"ok": ok, "output": text, "seconds": round(time.monotonic() - start, 2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("pool", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--unedited", type=Path, help="Unedited model files (continued sessions)")
    parser.add_argument("--round1", type=Path, help="The earlier session's work folder, read-only")
    args = parser.parse_args()
    out = protocol_stdout()
    namespace = make_namespace(args.snapshot, args.pool, args.work, args.unedited, args.round1)
    block_imports()
    digest = weights_sha256(args.snapshot)
    serve({"ready": lambda: {"names": len(namespace["NAMES"]), "weights_sha256": digest},
           "run": lambda code: run_cell(namespace, code),
           "edited": lambda: namespace["edited"]()}, sys.stdin, out)


if __name__ == "__main__":
    main()
