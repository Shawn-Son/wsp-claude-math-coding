"""Gates G3/G4/G8 on a Great Lakes GPU: worker equivalence, revert/replay, export, timing.

Usage (inside the vLLM SIF): python scripts/gate_g3.py DATA_ROOT OUT_DIR [--full]
Writes OUT_DIR/report.json. --full adds a 16-item full-length generate pass and a long probe.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wsp.data import load  # noqa: E402
from wsp.worker import Worker  # noqa: E402

TOLERANCE = 0.05
LAYER = "model.language_model.layers.12.mlp.down_proj.weight"


def next_token_logprobs(worker, rows):
    """Max |vLLM - HF| over vLLM's top-5 next-token logprobs, plus the vLLM values themselves."""
    import torch
    from vllm import SamplingParams

    texts = [worker._prompt_text(row, "gsm8k") for row in rows]
    results = worker.llm.generate(texts, SamplingParams(max_tokens=1, temperature=0, logprobs=5), use_tqdm=False)
    worst, values = 0.0, []
    for text, result in zip(texts, results):
        ids = worker.tokenizer.encode(text, add_special_tokens=False)
        with torch.inference_mode():
            logits = worker.hf(input_ids=torch.tensor([ids], device="cuda"), use_cache=False).logits[0, -1]
        reference = torch.log_softmax(logits.float(), -1)
        top = result.outputs[0].logprobs[0]
        for token, entry in top.items():
            worst = max(worst, abs(entry.logprob - float(reference[token])))
            values.append(entry.logprob)
    return worst, values


def texts(worker, rows):
    return [output["raw"] for output in worker.generate(rows, "gsm8k")["outputs"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = load(args.data, "gsm8k")["rows"][:4]
    report = {}

    start = time.monotonic()
    worker = Worker(args.out / "session", max_tokens=64)
    report["load_seconds"] = time.monotonic() - start
    report["ready"] = worker.ready()

    diff, before = next_token_logprobs(worker, rows)
    report["g3a_unedited_max_diff"] = diff
    base_texts = texts(worker, rows[:2])
    report["g4_zero_edit_export"] = worker.export(args.out / "ckpt-zero")["changes"]

    import torch

    generator = torch.Generator().manual_seed(0)
    shape = worker.params[LAYER].shape
    op = {"op": "rank1_update", "u": torch.randn(shape[0], generator=generator).tolist(),
          "v": torch.randn(shape[1], generator=generator).tolist(), "alpha": 0.02}
    edit = worker.edit(LAYER, op)
    report["edit"] = {"changed": edit["changed"], "l2": edit["l2"], "revision": edit["revision"]}
    checksum_after_edit = worker.checksum()
    diff, after = next_token_logprobs(worker, rows)
    report["g3a_edited_max_diff"] = diff
    report["g3a_edit_moved_logprobs"] = max(abs(a - b) for a, b in zip(before, after))
    edited_texts = texts(worker, rows[:2])
    (args.out / "edited_texts.json").write_text(json.dumps({"ids": [r["id"] for r in rows[:2]],
                                                            "texts": edited_texts}))
    delta = worker.export(args.out / "ckpt-edit")
    report["g4_edit_export"] = delta["changes"]

    reset = worker.replay([], reset=True)
    report["g3b_revert_identical"] = texts(worker, rows[:2]) == base_texts
    replayed = worker.replay([{"name": LAYER, "op": edit["resolved"]}])
    report["g3c_replay_checksum_equal"] = replayed["checksum"] == checksum_after_edit
    report["g3c_replay_texts_identical"] = texts(worker, rows[:2]) == edited_texts
    report["reset_revision_zero"] = reset["revision"] == 0

    if args.full:
        worker.replay([], reset=True)
        worker.sampling["max_tokens"] = 32768
        practice = load(args.data, "gsm8k")["rows"][100:116]
        start = time.monotonic()
        result = worker.generate(practice, "gsm8k")
        report["g8_full_pass_seconds"] = time.monotonic() - start
        outputs = result["outputs"]
        report["g8_length_hits"] = sum(o["finish_reason"] == "length" for o in outputs)
        report["g8_tokens"] = sum(o["tokens"] for o in outputs)
        longest = max(outputs, key=lambda o: o["tokens"])
        row = next(r for r in practice if r["id"] == longest["id"])
        start = time.monotonic()
        probe = worker.probe([row | {"output_text": longest["raw"], "end": 16000}], "gsm8k", "g8", capture=512)
        report["g8_probe_seconds"] = time.monotonic() - start
        report["g8_probe_context"] = probe["items"][0]["context_tokens"]
        vector = worker.vector_op({"op": "mean", "set": "g8", "kind": "resid", "layer": 12, "out": "m"})
        report["g8_vector"] = vector
        report["g8_logit_lens"] = worker.logit_lens("m", k=5)
        report["gpu_memory_gb"] = torch.cuda.max_memory_allocated() / 1e9

    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
