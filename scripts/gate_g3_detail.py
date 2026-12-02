"""Follow-up to gate_g3: quantify HF-vs-vLLM and worker-vs-exported-checkpoint agreement.

python scripts/gate_g3_detail.py worker DATA_ROOT OUT_DIR   # needs OUT_DIR from gate_g3 (same edit)
python scripts/gate_g3_detail.py ckpt   DATA_ROOT OUT_DIR   # separate process: fresh vLLM on OUT_DIR/ckpt-edit
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wsp.data import load  # noqa: E402
from wsp.io import PROTOCOL  # noqa: E402
from wsp.run import render  # noqa: E402

LAYER = "model.language_model.layers.12.mlp.down_proj.weight"
K = 20


def prompts(tokenizer, rows):
    return [tokenizer.apply_chat_template([{"role": "user", "content": render(row, "gsm8k")}], tokenize=False,
                                          add_generation_prompt=True, enable_thinking=True) for row in rows]


def vllm_top(llm, texts):
    from vllm import SamplingParams

    results = llm.generate(texts, SamplingParams(max_tokens=1, temperature=0, logprobs=K), use_tqdm=False)
    return [{str(token): entry.logprob for token, entry in result.outputs[0].logprobs[0].items()} for result in results]


def _digests(worker):
    import hashlib

    return {name: hashlib.sha256(param.detach().contiguous().view(-1).view(__import__("torch").uint8).cpu().numpy()
                                 .tobytes()).hexdigest()
            for name, param in worker.model_runner.get_model().named_parameters()}


def main():
    mode, data, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    rows = load(data, "gsm8k")["rows"][:8]
    if mode == "worker":
        import torch

        from wsp.worker import Worker

        worker = Worker(out / "detail-session", max_tokens=64)
        texts = prompts(worker.tokenizer, rows)
        report = {"hf_vs_vllm_unedited": []}
        for text, top in zip(texts, vllm_top(worker.llm, texts)):
            ids = worker.tokenizer.encode(text, add_special_tokens=False)
            with torch.inference_mode():
                logits = worker.hf(input_ids=torch.tensor([ids], device="cuda"), use_cache=False).logits[0, -1]
            reference = torch.log_softmax(logits.float(), -1)
            ranked = sorted(top.items(), key=lambda item: -item[1])
            report["hf_vs_vllm_unedited"].append({
                "vllm_top1": int(ranked[0][0]), "hf_top1": int(reference.argmax()),
                "top1_logprob_diff": abs(ranked[0][1] - float(reference[int(ranked[0][0])])),
                "max_diff_top5": max(abs(v - float(reference[int(t)])) for t, v in ranked[:5]),
                "max_diff_top20": max(abs(v - float(reference[int(t)])) for t, v in ranked)})
        generator = torch.Generator().manual_seed(0)
        shape = worker.params[LAYER].shape
        worker.edit(LAYER, {"op": "rank1_update", "u": torch.randn(shape[0], generator=generator).tolist(),
                            "v": torch.randn(shape[1], generator=generator).tolist(), "alpha": 0.02})
        (out / "detail-worker-edited.json").write_text(json.dumps(vllm_top(worker.llm, texts)))
        (out / "detail-worker-digests.json").write_text(json.dumps(worker.llm.collective_rpc(_digests)[0]))
        (out / "detail-report.json").write_text(json.dumps(report, indent=1))
        print(json.dumps(report, indent=1))
    else:
        import os

        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from vllm import LLM

        llm = LLM(model=str(out / "ckpt-edit"), seed=0, dtype="bfloat16",
                  max_model_len=PROTOCOL["sampling"]["max_tokens"] + 4096, max_num_seqs=16,
                  gpu_memory_utilization=0.55)
        texts = prompts(llm.get_tokenizer(), rows)
        fresh = vllm_top(llm, texts)
        worker = json.loads((out / "detail-worker-edited.json").read_text())
        comparison = []
        for a, b in zip(worker, fresh):
            shared = set(a) & set(b)
            comparison.append({"top1_same": max(a, key=a.get) == max(b, key=b.get),
                               "shared_top20": len(shared),
                               "max_diff_shared": max(abs(a[t] - b[t]) for t in shared)})
        report = json.loads((out / "detail-report.json").read_text())
        report["worker_vs_exported_ckpt_edited"] = comparison
        mine = llm.collective_rpc(_digests)[0]
        theirs = json.loads((out / "detail-worker-digests.json").read_text())
        report["vllm_param_digests"] = {"params": len(mine), "same_names": mine.keys() == theirs.keys(),
                                        "mismatched": sorted(k for k in mine if mine.get(k) != theirs.get(k))}
        (out / "detail-report.json").write_text(json.dumps(report, indent=1))
        print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
