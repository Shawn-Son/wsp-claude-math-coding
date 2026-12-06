import argparse
import fcntl
import hashlib
import time
from pathlib import Path

from .data import load
from .io import PROTOCOL, digest, read, write


def partition(text):
    reasoning, marker, final = text.rpartition("</think>")
    return (reasoning, final.strip().removesuffix("<|im_end|>").rstrip()) if marker else (text, "")


def render(row, name):
    if name in {"mbpp", "humaneval"}:
        return (f'{row["prompt"]}\nImplement the Python function {row["entry_point"]}. '
                "Put the complete implementation in a Python code block.")
    return row["prompt"] + "\nReason step by step and put the final answer in \\boxed{}."


def seed_for(task_id):
    return int.from_bytes(hashlib.sha256(task_id.encode()).digest()[:4], "big")


def run(args):
    official = args.dataset in {"math500", "humaneval"}
    if official != args.formal:
        raise ValueError("Evaluation data requires --formal; practice runs omit it.")
    selected = getattr(args, "task_id", None)
    if official and (args.limit is not None or args.max_tokens is not None or selected):
        raise ValueError("Formal runs cover the entire benchmark and use the locked token limit.")
    seed = getattr(args, "seed", None)
    if seed is not None and not official:
        raise ValueError("--seed applies to formal evaluation runs.")
    if args.batch < 1 or any(value is not None and value < 1 for value in (args.limit, args.max_tokens)):
        raise ValueError("Batch size, sample limit and token cap must be positive.")
    import torch
    from vllm import LLM, SamplingParams, __version__

    data = load(args.data, args.dataset)
    if selected:
        by_id = {row["id"]: row for row in data["rows"]}
        if args.limit is not None or len(set(selected)) != len(selected) or any(key not in by_id for key in selected):
            raise ValueError("Select unique practice IDs and omit --limit.")
        rows = [by_id[key] for key in selected]
    else:
        rows = data["rows"][:args.limit]
    sampling = dict(PROTOCOL["sampling"])
    multi_sample = official or getattr(args, "evaluation_sampling", False)
    if multi_sample:
        sampling.update(PROTOCOL["evaluation_sampling"])
    if seed is not None:
        sampling["seed"] = seed
    sample_count = sampling.get("n", 1)
    if args.max_tokens is not None:
        sampling["max_tokens"] = args.max_tokens
    revision = PROTOCOL["model"][1]
    run_dir = args.output.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".writer").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = {"dataset": args.dataset, "data_hash": data["checksum"], "sampling": sampling,
                    "checkpoint": args.checkpoint, "model_revision": revision,
                    "task_ids": [row["id"] for row in rows], "vllm": __version__,
                    "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
                    "batch_size": args.batch, "n": sample_count, "thinking": True,
                    "prompt_hash": digest([render(row, args.dataset) for row in rows]),
                    "runner": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        manifest_path = run_dir / "manifest.json"
        if manifest_path.exists() and read(manifest_path) != manifest:
            raise ValueError("Run settings differ from the existing manifest")
        write(manifest_path, manifest)
        pending = []
        for row in rows:
            path = run_dir / "outputs" / f'{digest(row["id"])}.json'
            if path.exists():
                record = read(path)
                if record["task_id"] != row["id"]:
                    raise ValueError(f"Result ID mismatch in {path}")
                if multi_sample and [sample["index"] for sample in record["samples"]] != list(range(sample_count)):
                    raise ValueError(f"Invalid samples in {path}")
            else:
                pending.append((row, path))
        if not pending:
            return
        model = args.checkpoint or PROTOCOL["model"][0]
        llm = LLM(model=model, revision=None if args.checkpoint else revision, seed=0,
                  dtype="bfloat16", max_model_len=sampling["max_tokens"] + 4096,
                  max_num_seqs=args.batch * sample_count, gpu_memory_utilization=0.85)
        tokenizer = llm.get_tokenizer()
        for index in range(0, len(pending), args.batch):
            batch = pending[index:index + args.batch]
            prompts = [tokenizer.apply_chat_template([{"role": "user", "content": render(row, args.dataset)}],
                       tokenize=False, add_generation_prompt=True, enable_thinking=True) for row, _ in batch]
            params = [SamplingParams(**({"seed": seed_for(row["id"])} | sampling), skip_special_tokens=False)
                      for row, _ in batch]
            start = time.monotonic()
            results = llm.generate(prompts, params, use_tqdm=False)
            elapsed = time.monotonic() - start
            for (row, path), result in zip(batch, results, strict=True):
                samples = []
                for output in result.outputs:
                    if output.finish_reason not in {"stop", "length"}:
                        raise RuntimeError(f'Incomplete generation for {row["id"]}')
                    reasoning, final = partition(output.text)
                    samples.append({"index": output.index if multi_sample else 0, "raw": output.text,
                                    "reasoning": reasoning, "final": final, "tokens": len(output.token_ids),
                                    "finish_reason": output.finish_reason})
                samples.sort(key=lambda sample: sample["index"])
                if [sample["index"] for sample in samples] != list(range(sample_count)):
                    raise RuntimeError(f'Invalid sample indices for {row["id"]}')
                record = {"task_id": row["id"], "seed": sampling["seed"] if multi_sample else seed_for(row["id"]),
                          "batch_seconds": elapsed}
                write(path, record | ({"samples": samples} if multi_sample else samples[0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["gsm8k", "mbpp", "math500", "humaneval"])
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--evaluation-sampling", action="store_true",
                        help="Use formal seed and sample count for a practice smoke test.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--task-id", action="append")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--checkpoint")
    parser.add_argument("--seed", type=int,
                        help="Sampling seed of a repeated formal run (default: the protocol's seed).")
    run(parser.parse_args())
