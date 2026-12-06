"""GPU worker for one editing session. Speaks JSON lines with the Mac controller (see wsp.wire).

The editor's kernel writes full edited tensors to SESSION/work/edits. Before every forward pass the
controller calls `sync`, which makes both model copies match that folder: a vLLM engine that generates
practice answers with the evaluation sampling settings, and an HF model used for teacher forcing.
Result files go to SESSION/work/passes/<k>/ where the kernel can read them.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from .wire import protocol_stdout, serve

ANSWER_WINDOW = 8192          # answer tokens averaged for generation activations
MAX_OUTPUT_BYTES = 8 << 30    # activation files per teacher-forced request
CHUNK = 2048                  # positions unembedded at a time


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


def _load_into_vllm(worker, weights):
    worker.model_runner.get_model().load_weights(weights)


def sample_seed(task_id, sample):
    from .run import seed_for

    return seed_for(task_id if sample == 0 else f"{task_id}#{sample}")


class Worker:
    def __init__(self, session, max_tokens=None, base=None):
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # in-process engine for direct weight sync
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForImageTextToText
        from vllm import LLM

        from .editor import editable
        from .io import PROTOCOL

        self.torch = torch
        self.session = Path(session)
        self.edits = self.session / "work" / "edits"
        self.edits.mkdir(parents=True, exist_ok=True)
        repo, revision = PROTOCOL["model"]
        if base is None:
            self.snapshot = Path(snapshot_download(repo, revision=revision, local_files_only=True))
        else:
            # A continued session: every "original" tensor is read from this edited checkpoint.
            self.snapshot = Path(base).resolve(strict=True)
            if not (self.snapshot / "config.json").exists():
                raise ValueError(f"Not a checkpoint folder: {base}")
        self.base_sha256 = weights_sha256(self.snapshot)
        self.sampling = dict(PROTOCOL["sampling"])
        self.full_tokens = self.sampling["max_tokens"]
        self.cap = max_tokens  # smoke sessions only
        self.tf_context = int(os.environ.get("WSP_TF_CONTEXT", self.full_tokens + 4096))
        # vLLM first so its memory budget is measured before the HF copy is loaded.
        self.llm = LLM(model=str(self.snapshot), seed=0, dtype="bfloat16", max_model_len=self.full_tokens + 4096,
                       max_num_seqs=int(os.environ.get("WSP_MAX_SEQS", 48)),
                       gpu_memory_utilization=float(os.environ.get("WSP_VLLM_MEMORY", 0.6)))
        self.tokenizer = self.llm.get_tokenizer()
        self.hf = AutoModelForImageTextToText.from_pretrained(
            self.snapshot, dtype=torch.bfloat16).to("cuda").eval().requires_grad_(False)
        self.params = {name: param for name, param in self.hf.named_parameters() if editable(name)}
        self.text = self.hf.model.language_model
        self.applied = {}  # name -> sha256 of the edit file currently loaded into both copies

    # ---- weights ---------------------------------------------------------------
    def _original(self, name):
        from safetensors import safe_open

        for file in sorted(self.snapshot.glob("*.safetensors")):
            with safe_open(file, framework="pt", device="cpu") as shard:
                if name in shard.keys():
                    return shard.get_tensor(name)
        raise ValueError(f"Original tensor not found: {name}")

    def _set_hf(self, tensors):
        with self.torch.no_grad():
            for name, tensor in tensors.items():
                self.params[name].copy_(tensor.to(self.params[name].device))

    def _set_vllm(self, tensors):
        if tensors:
            weights = [(name, tensors[name].to("cuda")) for name in sorted(tensors)]
            self.llm.collective_rpc(_load_into_vllm, args=(weights,))
            self.llm.reset_prefix_cache()

    def sync(self):
        """Make both model copies equal to the edit folder. Returns its checksum and per-tensor changes."""
        from .editor import check_edit, edit_names, edit_summary, folder_checksum, load_edits

        names = edit_names(self.edits)
        hashes = {name: hashlib.sha256((self.edits / f"{name}.safetensors").read_bytes()).hexdigest()
                  for name in names}
        stored = load_edits(self.edits)
        update, summary = {}, {}
        for name in names:
            if name not in self.params:
                raise ValueError(f"{name} is outside the editable tensors")
            original = self._original(name)
            edited = check_edit(name, stored[name], original)
            summary[name] = edit_summary(original, edited)
            if self.applied.get(name) != hashes[name]:
                update[name] = edited
        for name in set(self.applied) - set(names):
            update[name] = self._original(name)
        self._set_hf(update)
        self._set_vllm(update)
        self.applied = hashes
        return {"checksum": folder_checksum(self.edits), "tensors": summary}

    def _swap(self, target, model):
        """Context manager: run `target` ('hf' or 'vllm') on the original weights when model == 'original'."""
        import contextlib

        setter = self._set_hf if target == "hf" else self._set_vllm

        @contextlib.contextmanager
        def manager():
            if model != "original" or not self.applied:
                yield
                return
            from .editor import load_edits

            setter({name: self._original(name) for name in self.applied})
            try:
                yield
            finally:
                edits = load_edits(self.edits)
                setter({name: edits[name] for name in self.applied})

        return manager()

    # ---- prompts ---------------------------------------------------------------
    def _chat(self, messages, generation_prompt=True):
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation_prompt,
                                                  enable_thinking=True)

    def _prompt_text(self, item, dataset):
        """Same templating as wsp/run.py for practice problems; custom prompts are used verbatim."""
        from .run import render

        content = item["text"] if "text" in item else render(item, dataset)
        return self._chat([{"role": "user", "content": content}])

    def _encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    # ---- ops -------------------------------------------------------------------
    def ready(self):
        return {"snapshot": str(self.snapshot), "weights_sha256": self.base_sha256, "editable": len(self.params),
                "gpu": self.torch.cuda.get_device_name(0)}

    def generate(self, pass_dir, dataset, items, models, n=1, max_tokens=None, cache_dir=None, activations=None):
        from vllm import SamplingParams

        from .io import digest, read
        from .run import partition

        pass_dir = Path(pass_dir)
        pass_dir.mkdir(parents=True, exist_ok=True)
        max_tokens = min(max_tokens or self.full_tokens, self.cap or self.full_tokens)
        sampling = self.sampling | {"max_tokens": max_tokens}
        prompts = {item["id"]: self._prompt_text(item, dataset) for item in items}
        rows, seconds = [], 0.0
        for model in models:
            jobs = [(item, sample) for item in items for sample in range(n)]
            done, live = {}, []
            for item, sample in jobs:
                path = Path(cache_dir) / "outputs" / f"{digest(item['id'])}.json" if cache_dir else None
                if (model == "original" and sample == 0 and "text" not in item and max_tokens == self.full_tokens
                        and path is not None and path.exists()):
                    record = read(path)
                    done[item["id"], sample] = {"raw": record["raw"], "final": record["final"],
                                                "tokens": record["tokens"],
                                                "finish_reason": record["finish_reason"], "cached": True}
                else:
                    live.append((item, sample))
            if live:
                params = [SamplingParams(**({"seed": sample_seed(item["id"], sample)} | sampling),
                                         skip_special_tokens=False) for item, sample in live]
                start = time.monotonic()
                with self._swap("vllm", model):
                    results = self.llm.generate([prompts[item["id"]] for item, _ in live], params, use_tqdm=False)
                seconds += time.monotonic() - start
                for (item, sample), result in zip(live, results, strict=True):
                    output = result.outputs[0]
                    done[item["id"], sample] = {"raw": output.text, "final": partition(output.text)[1],
                                                "tokens": len(output.token_ids),
                                                "finish_reason": output.finish_reason, "cached": False}
            model_rows = [{"id": item["id"], "sample": sample, "model": model, "prompt": prompts[item["id"]]}
                          | done[item["id"], sample] for item, sample in jobs]
            if activations:
                self._generation_activations(pass_dir, model, model_rows, activations)
            rows.extend(model_rows)
        with (pass_dir / "generations.jsonl").open("w") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        return {"outputs": [{key: value for key, value in row.items() if key not in ("raw", "prompt")}
                            for row in rows], "seconds": seconds}

    def record(self, pass_dir, grades):
        """Add the controller's grades to generations.jsonl."""
        path = Path(pass_dir) / "generations.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        with path.open("w") as file:
            for row in rows:
                row["grade"] = grades.get(f"{row['model']}|{row['id']}|{row['sample']}")
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        return {"rows": len(rows)}

    def _forward(self, ids, hidden=(), mlp=(), attn=()):
        """One HF pass over `ids`. Returns the final residual stream and the requested activations (CPU, fp16)."""
        torch = self.torch
        layers = self.text.layers
        captured = {"hidden": {}, "mlp": {}, "attn": {}, "last": None}
        hooks = []

        def keep_input(kind, layer):
            def hook(_module, args, kwargs):
                tensor = args[0] if args else next(iter(kwargs.values()))
                captured[kind][layer] = tensor[0].detach().to("cpu", torch.float16)
            return hook

        def keep_output(kind, layer):
            def hook(_module, _args, output):
                tensor = output[0] if isinstance(output, tuple) else output
                if kind == "last":
                    captured["last"] = tensor[0].detach()
                    if len(layers) in hidden:
                        captured["hidden"][len(layers)] = tensor[0].detach().to("cpu", torch.float16)
                else:
                    captured[kind][layer] = tensor[0].detach().to("cpu", torch.float16)
            return hook

        for number in hidden:
            if number < len(layers):
                hooks.append(layers[number].register_forward_pre_hook(keep_input("hidden", number), with_kwargs=True))
        for number in mlp:
            hooks.append(layers[number].mlp.down_proj.register_forward_pre_hook(keep_input("mlp", number),
                                                                               with_kwargs=True))
        for number in attn:
            module = getattr(layers[number], "self_attn", None) or getattr(layers[number], "linear_attn")
            hooks.append(module.register_forward_hook(keep_output("attn", number)))
        hooks.append(layers[-1].register_forward_hook(keep_output("last", None)))
        try:
            with torch.inference_mode():
                self.text(input_ids=torch.tensor([ids], device="cuda"), use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        return captured

    @staticmethod
    def _layers(values, upper, label):
        values = list(values or [])
        if any(not isinstance(value, int) or not 0 <= value <= upper for value in values) or len(set(values)) != len(values):
            raise ValueError(f"{label} must be distinct layer numbers in [0, {upper}]")
        return values

    def _generation_activations(self, pass_dir, model, rows, spec):
        """Residual stream (and MLP down_proj inputs) at the last prompt token and averaged over the answer."""
        import numpy

        torch = self.torch
        count = len(self.text.layers)
        hidden = self._layers(spec.get("layers") or list(range(count + 1)), count, "activations.layers")
        mlp = [layer for layer in hidden if layer < count] if spec.get("mlp") else []
        stacks = {"hidden_last_prompt": [], "hidden_mean_answer": [], "mlp_last_prompt": [], "mlp_mean_answer": []}
        with self._swap("hf", model):
            for row in rows:
                prompt = self._encode(row["prompt"])
                answer = self._encode(row["raw"])[:ANSWER_WINDOW]
                captured = self._forward(prompt + answer, hidden=hidden, mlp=mlp)
                for kind, numbers in (("hidden", hidden), ("mlp", mlp)):
                    if not numbers:
                        continue
                    stack = torch.stack([captured[kind][number].float() for number in numbers])
                    stacks[f"{kind}_last_prompt"].append(stack[:, len(prompt) - 1])
                    tail = stack[:, len(prompt):]
                    stacks[f"{kind}_mean_answer"].append(tail.mean(1) if tail.shape[1] else torch.zeros_like(stack[:, 0]))
        for kind, values in stacks.items():
            if values:
                numpy.save(pass_dir / f"{kind}_{model}.npy", torch.stack(values).numpy().astype("float32"))
        (pass_dir / f"activations_{model}.json").write_text(json.dumps(
            {"rows": [[row["id"], row["sample"]] for row in rows], "hidden_layers": hidden, "mlp_layers": mlp,
             "note": "hidden layer l = residual stream entering layer l; 24 = output of the last layer. "
                     "mlp = inputs to mlp.down_proj. mean_answer averages the first 8192 answer tokens."}))

    def teacher_forced(self, pass_dir, models, texts=None, chats=None, ret=None):
        import numpy

        from .io import PROTOCOL

        torch = self.torch
        limits = PROTOCOL["editor"]
        pass_dir = Path(pass_dir)
        ret = ret or {}
        if (texts is None) == (chats is None):
            raise ValueError("Give either texts or chats")
        if chats is not None:
            texts = [self._chat(chat, generation_prompt=chat[-1]["role"] == "user") for chat in chats]
        if not 1 <= len(texts) <= limits["tf_texts"]:
            raise ValueError(f"A teacher-forced request takes 1-{limits['tf_texts']} texts")
        encoded = [self._encode(text) for text in texts]
        total = sum(len(ids) for ids in encoded)
        if any(not 2 <= len(ids) <= self.tf_context for ids in encoded) or total > limits["tf_tokens"]:
            raise ValueError(f"Each text needs 2-{self.tf_context} tokens and the request at most "
                             f"{limits['tf_tokens']} tokens in total (got {total})")
        count = len(self.text.layers)
        hidden = self._layers(ret.get("hidden_states"), count, "hidden_states")
        mlp = self._layers(ret.get("mlp_act"), count - 1, "mlp_act")
        attn = self._layers(ret.get("attn_out"), count - 1, "attn_out")
        topk = int(ret.get("topk") or 0)
        if not 0 <= topk <= 50:
            raise ValueError("topk must be 0-50")
        width = self.text.config.hidden_size
        inner = self.text.layers[0].mlp.down_proj.in_features
        size = total * len(models) * 2 * ((len(hidden) + len(attn)) * width + len(mlp) * inner)
        if size > MAX_OUTPUT_BYTES:
            raise ValueError(f"The requested activations need {size / 2**30:.1f} GB; the limit is "
                             f"{MAX_OUTPUT_BYTES / 2**30:.0f} GB. Ask for fewer layers or shorter texts.")
        pass_dir.mkdir(parents=True, exist_ok=True)
        unembed = self.text.embed_tokens.weight
        files = []

        def save(name, array):
            numpy.save(pass_dir / name, array)
            files.append(name)

        for model in models:
            with self._swap("hf", model):
                for index, ids in enumerate(encoded):
                    captured = self._forward(ids, hidden=hidden, mlp=mlp, attn=attn)
                    stem = f"tf_{model}_{index}"
                    save(f"{stem}_tokens.npy", numpy.asarray(ids, dtype="int32"))
                    if ret.get("token_logprobs") or topk:
                        targets = torch.tensor(ids[1:], device="cuda")
                        own, top_ids, top_values = [], [], []
                        with torch.inference_mode():
                            for start in range(0, len(ids), CHUNK):
                                states = self.text.norm(captured["last"][start:start + CHUNK])
                                logprobs = (states @ unembed.T).float().log_softmax(-1)
                                piece = targets[start:start + CHUNK]
                                own.append(logprobs[:len(piece)].gather(1, piece[:, None])[:, 0].cpu())
                                if topk:
                                    best = logprobs.topk(topk, dim=-1)
                                    top_ids.append(best.indices.cpu())
                                    top_values.append(best.values.cpu())
                        if ret.get("token_logprobs"):
                            # entry i is the log-probability of token i given tokens 0..i-1 (entry 0 is nan)
                            values = torch.cat([torch.tensor([float("nan")]), torch.cat(own)])
                            save(f"{stem}_logprobs.npy", values.numpy().astype("float32"))
                        if topk:
                            # row i holds the top-k predictions for token i+1
                            save(f"{stem}_topk_ids.npy", torch.cat(top_ids).numpy().astype("int32"))
                            save(f"{stem}_topk_logprobs.npy", torch.cat(top_values).numpy().astype("float32"))
                    for kind, numbers in (("hidden", hidden), ("mlp", mlp), ("attn", attn)):
                        if numbers:
                            save(f"{stem}_{kind}.npy", torch.stack([captured[kind][number] for number in numbers]).numpy())
                    del captured
        (pass_dir / "teacher_forced.json").write_text(json.dumps(
            {"texts": texts, "models": models, "hidden_layers": hidden, "mlp_layers": mlp, "attn_layers": attn,
             "topk": topk, "files": files}, ensure_ascii=False))
        return {"texts": [{"index": index, "tokens": len(ids)} for index, ids in enumerate(encoded)],
                "tokens": total, "files": len(files), "hidden_layers": hidden, "mlp_layers": mlp,
                "attn_layers": attn}

    def export(self, output):
        from .editor import export_checkpoint, load_edits

        state = self.sync()
        result = export_checkpoint(self.snapshot, Path(output), load_edits(self.edits))
        return result | {"edit_checksum": state["checksum"]}

    def weights_digest(self, names=None):
        """sha256 of the HF copy of the given (default: edited) tensors, for equivalence gates."""
        state = hashlib.sha256()
        for name in sorted(names or self.applied):
            state.update(name.encode())
            state.update(self.params[name].detach().view(self.torch.int16).cpu().numpy().tobytes())
        return state.hexdigest()

    def handlers(self):
        return {name: getattr(self, name) for name in
                ("ready", "sync", "generate", "record", "teacher_forced", "export", "weights_digest")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--base", type=Path, help="Edited checkpoint a continued session starts from")
    args = parser.parse_args()
    out = protocol_stdout()
    worker = Worker(args.session, args.max_tokens, args.base)
    serve(worker.handlers(), sys.stdin, out)


if __name__ == "__main__":
    main()
