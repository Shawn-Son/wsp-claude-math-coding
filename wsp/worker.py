"""GPU worker for one editing session. Speaks JSON lines with the Mac controller.

Requests arrive on stdin as {"id", "op", "args"}. Replies go to the original stdout as
"WSPMSG {json}" lines; everything else the process prints is redirected to stderr.
The HF model holds the master copy of the weights and runs probes; vLLM generates practice
answers and receives every edit through load_weights.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

PREFIX = "WSPMSG "
MAX_READ = 4096
MAX_CONTEXT = 16384
MAX_CAPTURE = 512


def serve(handlers, stdin, out):
    """Answer requests until stdin closes. handlers maps op name -> callable(**args)."""
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        request_id = None
        try:
            request = json.loads(line)
            request_id = request.get("id")
            handler = handlers.get(request.get("op"))
            if handler is None:
                raise ValueError(f"Unknown op: {request.get('op')}")
            reply = {"id": request_id, "ok": True, "result": handler(**request.get("args", {}))}
        except Exception as error:  # report every failure to the controller
            traceback.print_exc(file=sys.stderr)
            reply = {"id": request_id, "ok": False, "error": f"{type(error).__name__}: {error}"}
        out.write(PREFIX + json.dumps(reply) + "\n")
        out.flush()


def protocol_stdout():
    """Keep a private handle on stdout for replies and send all other output to stderr."""
    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return out


def _load_into_vllm(worker, weights):
    worker.model_runner.get_model().load_weights(weights)


class Worker:
    def __init__(self, session, max_tokens=None):
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # in-process engine for direct weight sync
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForImageTextToText
        from vllm import LLM

        from .editor import editable
        from .io import PROTOCOL

        self.torch = torch
        self.session = Path(session)
        (self.session / "acts").mkdir(parents=True, exist_ok=True)
        repo, revision = PROTOCOL["model"]
        self.snapshot = Path(snapshot_download(repo, revision=revision, local_files_only=True))
        self.sampling = dict(PROTOCOL["sampling"])
        if max_tokens is not None:
            self.sampling["max_tokens"] = max_tokens
        # vLLM first so its memory budget is measured before the HF copy is loaded.
        self.llm = LLM(model=str(self.snapshot), seed=0, dtype="bfloat16",
                       max_model_len=PROTOCOL["sampling"]["max_tokens"] + 4096,
                       max_num_seqs=PROTOCOL["practice_batch"], gpu_memory_utilization=0.55)
        self.tokenizer = self.llm.get_tokenizer()
        self.hf = AutoModelForImageTextToText.from_pretrained(
            self.snapshot, dtype=torch.bfloat16).to("cuda").eval().requires_grad_(False)
        self.params = {name: param for name, param in self.hf.named_parameters() if editable(name)}
        self.text = self.hf.model.language_model
        self.changed = set()
        self.revision = 0
        # Named vectors survive a worker restart; activation sets are reloaded from acts/ on demand.
        self.vector_file = self.session / "vectors.pt"
        self.vectors = torch.load(self.vector_file) if self.vector_file.exists() else {}
        self.acts = {}

    # ---- helpers -------------------------------------------------------------
    def _param(self, name):
        if name not in self.params:
            raise ValueError("Tensor is outside the editable allowlist")
        return self.params[name]

    def _sync(self, names):
        weights = [(name, self.params[name].detach()) for name in sorted(names)]
        if weights:
            self.llm.collective_rpc(_load_into_vllm, args=(weights,))
            self.llm.reset_prefix_cache()

    def _original(self, name):
        from safetensors import safe_open

        for file in sorted(self.snapshot.glob("*.safetensors")):
            with safe_open(file, framework="pt", device="cpu") as shard:
                if name in shard.keys():
                    return shard.get_tensor(name)
        raise ValueError(f"Original tensor not found: {name}")

    def _prompt_text(self, row, dataset):
        """Same templating as wsp/run.py so practice prompts match evaluation prompts."""
        from .run import render

        messages = [{"role": "user", "content": render(row, dataset)}]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=True)

    def _prompt_ids(self, row, dataset):
        return self.tokenizer.encode(self._prompt_text(row, dataset), add_special_tokens=False)

    # ---- ops -----------------------------------------------------------------
    def ready(self):
        return {"snapshot": str(self.snapshot), "revision": self.revision, "editable": len(self.params),
                "gpu": self.torch.cuda.get_device_name(0)}

    def generate(self, rows, dataset):
        from vllm import SamplingParams

        from .run import partition, seed_for

        if not 1 <= len(rows) <= 16:
            raise ValueError("Generate takes 1-16 rows")
        prompts = [self._prompt_text(row, dataset) for row in rows]
        params = [SamplingParams(**({"seed": seed_for(row["id"])} | self.sampling), skip_special_tokens=False)
                  for row in rows]
        start = time.monotonic()
        results = self.llm.generate(prompts, params, use_tqdm=False)
        seconds = time.monotonic() - start
        outputs = []
        for row, result in zip(rows, results, strict=True):
            output = result.outputs[0]
            _, final = partition(output.text)
            outputs.append({"id": row["id"], "raw": output.text, "final": final, "tokens": len(output.token_ids),
                            "finish_reason": output.finish_reason})
        return {"outputs": outputs, "seconds": seconds}

    def probe(self, items, dataset, name, capture=MAX_CAPTURE):
        """Teacher-force prompt + output[:end] and keep activations at the last `capture` positions."""
        from .ops import _name

        torch = self.torch
        _name(name)
        if not 1 <= len(items) <= 8 or not 1 <= capture <= MAX_CAPTURE:
            raise ValueError("Probe takes 1-8 items and captures 1-512 positions")
        layers = self.text.layers
        kinds = {"resid": [], "mlp": [], "attn": []}
        item_index, positions, summaries = [], [], []
        for index, item in enumerate(items):
            prompt = self._prompt_ids(item, dataset)
            output = self.tokenizer.encode(item.get("output_text") or "", add_special_tokens=False)
            end = min(int(item.get("end", len(output))), len(output))
            ids = (list(prompt) + output[:end])[-MAX_CONTEXT:]
            offset = len(prompt) + end - len(ids)  # tokens dropped from the front
            first = max(0, len(ids) - capture)
            captured = {"resid": [None] * (len(layers) + 1), "mlp": [None] * len(layers),
                        "attn": [None] * len(layers)}
            hooks = []

            def keep(kind, layer):
                def hook(_module, _args, output):
                    tensor = output[0] if isinstance(output, tuple) else output
                    captured[kind][layer] = tensor[0, first:].detach().to("cpu", torch.float16)
                return hook

            def keep_input(layer):
                def hook(_module, args, kwargs):
                    tensor = args[0] if args else kwargs["hidden_states"]
                    captured["resid"][layer] = tensor[0, first:].detach().to("cpu", torch.float16)
                return hook

            for number, layer in enumerate(layers):
                hooks.append(layer.register_forward_pre_hook(keep_input(number), with_kwargs=True))
                hooks.append(layer.mlp.register_forward_hook(keep("mlp", number)))
                attention = getattr(layer, "self_attn", None) or getattr(layer, "linear_attn")
                hooks.append(attention.register_forward_hook(keep("attn", number)))
            hooks.append(layers[-1].register_forward_hook(keep("resid", len(layers))))
            try:
                with torch.inference_mode():
                    self.hf(input_ids=torch.tensor([ids], device="cuda"), use_cache=False)
            finally:
                for hook in hooks:
                    hook.remove()
            for kind in kinds:
                kinds[kind].append(torch.stack(captured[kind]))
            # Position 0 is the first generated token; prompt tokens are negative.
            span = torch.arange(first, len(ids)) + offset - len(prompt)
            positions.append(span)
            item_index.append(torch.full((len(span),), index))
            summaries.append({
                "id": item["id"], "context_tokens": len(ids), "captured_positions": [int(span[0]), int(span[-1]) + 1],
                "captured_text_tail": self.tokenizer.decode(ids[first:])[-1500:],
                "resid_norm": [round(float(x), 2) for x in kinds["resid"][-1].float().norm(dim=-1).mean(-1)],
                "mlp_norm": [round(float(x), 2) for x in kinds["mlp"][-1].float().norm(dim=-1).mean(-1)],
                "attn_norm": [round(float(x), 2) for x in kinds["attn"][-1].float().norm(dim=-1).mean(-1)]})
        entry = {"kinds": {kind: torch.cat(values, dim=1) for kind, values in kinds.items()},
                 "item": torch.cat(item_index), "position": torch.cat(positions)}
        self.acts[name] = entry
        torch.save(entry, self.session / "acts" / f"{name}.pt")
        return {"set": name, "layers": {"resid": len(layers) + 1, "mlp": len(layers), "attn": len(layers)},
                "items": summaries}

    def list_weights(self):
        return {name: list(param.shape) for name, param in self.params.items()}

    def read_weights(self, name, offset, count):
        flat = self._param(name).view(-1)
        if not 0 <= offset < flat.numel() or not 1 <= count <= MAX_READ or offset + count > flat.numel():
            raise ValueError("Invalid tensor slice")
        return flat[offset:offset + count].float().tolist()

    def _save_vectors(self):
        self.torch.save(self.vectors, self.vector_file)

    def weight_query(self, name, op):
        from .ops import weight_query

        result = weight_query(self._param(name), op, self.vectors)
        self._save_vectors()
        return result

    def vector_op(self, op):
        from .ops import vector_op

        name = op.get("set")
        if name and name not in self.acts and (self.session / "acts" / f"{name}.pt").exists():
            self.acts[name] = self.torch.load(self.session / "acts" / f"{name}.pt")
        result = vector_op(self.vectors, self.acts, op)
        self._save_vectors()
        return result

    def logit_lens(self, vector, k=20):
        from .ops import _vector

        torch = self.torch
        hidden = _vector(vector, self.vectors, self.text.config.hidden_size, "vector").to("cuda", torch.bfloat16)
        with torch.inference_mode():
            logits = self.text.embed_tokens.weight @ self.text.norm(hidden[None])[0]
        top = torch.topk(logits.float(), min(k, 50))
        return [{"token": self.tokenizer.decode([int(i)]), "id": int(i), "logit": round(float(v), 3)}
                for v, i in zip(top.values, top.indices)]

    def edit(self, name, op):
        from .ops import apply_edit

        result = apply_edit(self._param(name), op, self.vectors)
        self.changed.add(name)
        self._sync([name])
        self.revision += 1
        return result | {"revision": self.revision}

    def replay(self, ops, reset=False):
        """Optionally restore every changed tensor, then apply logged ops (vectors inlined)."""
        from .ops import apply_edit

        touched = set()
        with self.torch.no_grad():
            if reset:
                for name in self.changed:
                    self.params[name].copy_(self._original(name).to(self.params[name].device))
                touched |= self.changed
                self.changed = set()
                self.revision = 0
            for entry in ops:
                apply_edit(self._param(entry["name"]), entry["op"], {})
                self.changed.add(entry["name"])
                touched.add(entry["name"])
                self.revision += 1
        self._sync(touched)
        return {"revision": self.revision, "checksum": self.checksum()}

    def checksum(self):
        digest = hashlib.sha256()
        for name in sorted(self.changed):
            digest.update(name.encode())
            digest.update(self.params[name].detach().view(self.torch.int16).cpu().numpy().tobytes())
        return digest.hexdigest()

    def export(self, output):
        from .editor import export_checkpoint

        return export_checkpoint(self.snapshot, Path(output), {name: self.params[name] for name in self.changed})

    def handlers(self):
        return {name: getattr(self, name) for name in
                ("ready", "generate", "probe", "list_weights", "read_weights", "weight_query", "vector_op",
                 "logit_lens", "edit", "replay", "checksum", "export")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    parser.add_argument("--max-tokens", type=int)
    args = parser.parse_args()
    out = protocol_stdout()
    worker = Worker(args.session, args.max_tokens)
    serve(worker.handlers(), sys.stdin, out)


if __name__ == "__main__":
    main()
