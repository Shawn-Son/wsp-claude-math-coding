"""Gates K3-K6 on a held cluster GPU job: edit path, forward passes, throughput and accounting.

python scripts/gate_worker.py JOBID [--full] [--continue-from SESSION]   (run on the Mac)
Drives a real controller with the real worker and kernel, in a smoke session capped at 512 tokens;
--full adds one uncapped 48-problem generation to measure throughput and the stored-answer path.
--continue-from runs the same gates on a continued session: the starting checkpoint of that session, the
round-2 practice pool and its stored answers.
"""
import argparse
import json
import os
import shlex
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from wsp.controller import Controller  # noqa: E402
from wsp.worker_client import WorkerClient  # noqa: E402

ROOT = os.environ.get("WSP_ROOT") or sys.exit("set WSP_ROOT to the project directory on the cluster")
NAME = "model.language_model.layers.12.mlp.down_proj.weight"
SSH = ["ssh", "-S", str(Path.home() / ".ssh/cm-cluster"), "-o", "BatchMode=yes", os.environ.get("WSP_CLUSTER_HOST", "CLUSTER_HOST")]
DIGEST = (f"import hashlib\nfrom safetensors.torch import load_file\n"
          f"t = load_file(str(WORK / 'edits' / '{NAME}.safetensors'))['tensor']\n"
          f"h = hashlib.sha256(); h.update('{NAME}'.encode()); h.update(t.view(torch.int16).numpy().tobytes()); "
          "h.hexdigest()")


def session(job, name, cap, local, parent=None):
    remote = f"{ROOT}/gates/{name}"
    code = "~/wsp-cluster-r2" if parent else "~/wsp-cluster"
    step = f"srun --jobid={job} --overlap -n1 bash {code}/scripts/cluster.sh {ROOT}"
    worker = f"{step} worker {remote}" + (f" {cap}" if cap else "")
    kernel = f"{step} kernel {remote} gsm8k"
    pool, cache, digest = REPO / "runs/practice-pool/gsm8k.json", f"{ROOT}/pool/gsm8k", None
    if parent:
        from wsp.launch_editor import base_sha256
        base = f"{ROOT}/editing/{parent}/checkpoint"
        worker += f" --base {base}"
        kernel += f" --base {base} --pool {ROOT}/practice-pool-r2/gsm8k.json --round1 {ROOT}/editing/{parent}/work"
        pool, cache, digest = REPO / "runs/practice-pool-r2/gsm8k.json", f"{ROOT}/pool-r2/{parent}/gsm8k", base_sha256(parent)
    start = lambda command, log: lambda: WorkerClient([*SSH, command], log_path=local / log)
    local.mkdir(parents=True)
    return Controller(local, "math", pool, start(worker, "worker.log"), start(kernel, "kernel.log"), remote, cache,
                      hours=7, smoke=cap is not None, base_sha256=digest), remote


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--continue-from", metavar="SESSION")
    args = parser.parse_args()
    parent, first = args.continue_from, 1024 if args.continue_from else 0
    stamp = time.strftime("%m%d-%H%M%S")
    local = REPO / "runs/gates" / stamp
    report = {}
    ids = [f"GSM8K/train/{index}" for index in range(first + 900, first + 916)]
    controller, remote = session(args.job, f"{stamp}-smoke", 512, local / "smoke", parent)
    try:
        if parent:  # R4: what a continued session adds to the kernel
            report["r_continuation"] = controller.run_python(
                f"import os\nU, S = load_unedited('{NAME}'), load_original('{NAME}')\n"
                "changed = [n for n in NAMES if not torch.equal(load_unedited(n), load_original(n))]\n"
                "probe = os.path.join(str(ROUND1), 'gate-write-probe')\n"
                "try:\n    open(probe, 'w'); writable = True\nexcept OSError:\n    writable = False\n"
                "len(changed), float((U - S).norm()), sorted(os.listdir(ROUND1))[:8], writable, "
                "os.path.exists('/model0'), len(PRACTICE), PRACTICE[0]['id']")["output"]
    except Exception as error:
        report["r_continuation"] = f"FAILED {error!r}"
    try:
        # K4: both models, no edit yet -> identical answers; activations and files
        base = controller.forward_pass("base", {"type": "generate", "model": "both", "problems": ids,
                                                "activations": {"layers": [0, 12, 24], "mlp": True}})
        report["k4_unedited_pair"] = base
        cell = controller.run_python(
            "import json\nrows = [json.loads(l) for l in open(WORK / 'passes/01-base/generations.jsonl')]\n"
            "o = {r['id']: r['raw'] for r in rows if r['model'] == 'original'}\n"
            "e = {r['id']: r['raw'] for r in rows if r['model'] == 'edited'}\n"
            "h = np.load(WORK / 'passes/01-base/hidden_mean_answer_edited.npy')\n"
            "m = np.load(WORK / 'passes/01-base/mlp_last_prompt_edited.npy')\n"
            "sum(o[k] == e[k] for k in o), len(o), h.shape, m.shape, sorted(rows[0])")
        report["k4_files"] = cell["output"]
        # K3: a rank-1 removal reaches both model copies
        edit = controller.run_python(f"W = load('{NAME}'); u = torch.linalg.svd(W, full_matrices=False)[0][:, 0]\n"
                                     f"save_edit('{NAME}', W - torch.outer(u, u @ W))")
        report["k3_edit"] = edit["output"]
        changed = controller.forward_pass("edited", {"type": "generate", "model": "both", "problems": ids})
        report["k3_edited_pair"] = changed
        report["k3_kernel_digest"] = controller.run_python(DIGEST)["output"].strip().strip("'")
        report["k3_worker_digest"] = controller._call("worker", "weights_digest")
        differ = controller.run_python(
            "rows = [json.loads(l) for l in open(WORK / 'passes/02-edited/generations.jsonl')]\n"
            "o = {r['id']: r['raw'] for r in rows if r['model'] == 'original'}\n"
            "e = {r['id']: r['raw'] for r in rows if r['model'] == 'edited'}\n"
            "first = {r['id']: r['raw'] for r in map(json.loads, open(WORK / 'passes/01-base/generations.jsonl'))"
            " if r['model'] == 'original'}\n"
            "sum(o[k] != e[k] for k in o), sum(o[k] == first[k] for k in o), len(o)")
        report["k3_edited_differs_and_original_restored"] = differ["output"]
        # K4: teacher forcing with log-probabilities, top-k and activations for both models
        forced = controller.forward_pass("tf", {"type": "teacher_forced", "model": "both", "chats": [
            [{"role": "user", "content": "What is 2 + 3?"}, {"role": "assistant", "content": "5"}],
            [{"role": "user", "content": "Name a prime number."}]],
            "return": {"token_logprobs": True, "topk": 5, "hidden_states": [0, 24], "mlp_act": [12],
                       "attn_out": [3, 12]}})
        report["k4_teacher_forced"] = forced
        report["k4_teacher_forced_files"] = controller.run_python(
            "d = WORK / 'passes/03-tf'\n"
            "lp_o, lp_e = np.load(d / 'tf_original_0_logprobs.npy'), np.load(d / 'tf_edited_0_logprobs.npy')\n"
            "ids = np.load(d / 'tf_edited_0_topk_ids.npy')\n"
            "[np.load(d / f'tf_edited_0_{k}.npy').shape for k in ('tokens', 'hidden', 'mlp', 'attn')], ids.shape, "
            "float(np.nanmean(lp_o)), float(np.nanmax(np.abs(lp_o - lp_e))), tok.decode(ids[-1].tolist())")["output"]
        # K6: refusals are free
        for label, request in {"too_many": {"type": "generate", "problems": [f"GSM8K/train/{i}" for i in range(257)]},
                               "eval_id": {"type": "generate", "problems": ["test/precalculus/807.json"]},
                               "round1_id": {"type": "generate", "problems": ["GSM8K/train/3"] if parent else
                                             ["GSM8K/train/1500"]},
                               "tf_too_big": {"type": "teacher_forced", "texts": ["a"] * 1025}}.items():
            try:
                controller.forward_pass(label, request)
                report[f"k6_{label}"] = "ACCEPTED"
            except ValueError as error:
                report[f"k6_{label}"] = str(error)
        report["k6_status"] = controller.status()
        # K3: revert restores the original weights
        controller.run_python(f"drop_edit('{NAME}')")
        controller.forward_pass("reverted", {"type": "generate", "model": "edited", "problems": ids})
        report["k3_revert_matches_first_pass"] = controller.run_python(
            "rows = [json.loads(l) for l in open(WORK / 'passes/04-reverted/generations.jsonl')]\n"
            "sum(r['raw'] == first[r['id']] for r in rows), len(rows)")["output"]
    finally:
        controller.close()
        (local / "report.json").write_text(json.dumps(report, indent=1))
    if args.full:
        controller, remote = session(args.job, f"{stamp}-full", None, local / "full", parent)
        try:
            pool = [f"GSM8K/train/{index}" for index in range(first, first + 48)]
            started = time.time()
            full = controller.forward_pass("full", {"type": "generate", "model": "both", "problems": pool})
            report["k5_full_48"] = full
            tokens = full["models"]["edited"]["mean_tokens"] * 48
            report["k5_tokens_per_second"] = round(tokens / full["generation_seconds"])
            report["k5_wall_seconds"] = round(time.time() - started)
            controller.run_python(f"W = load('{NAME}'); u = torch.linalg.svd(W, full_matrices=False)[0][:, 0]\n"
                                  f"save_edit('{NAME}', W - 0.5 * torch.outer(u, u @ W))")
            text = controller.run_python(
                "import json\nrows = [json.loads(l) for l in open(WORK / 'passes/01-full/generations.jsonl')]\n"
                "long = max((r for r in rows if r['model'] == 'original'), key=lambda r: r['tokens'])\n"
                "open(WORK / 'long.txt', 'w').write(long['prompt'] + long['raw']); long['tokens'], long['cached']")
            report["k5_longest_cached"] = text["output"]
            report["k3_export"] = controller.finalize()
            report["k3_checkpoint"] = json.loads((local / "full/checkpoint.json").read_text())
        finally:
            controller.close()
            (local / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print("Remote session folders:", shlex.quote(f"{ROOT}/gates"))


if __name__ == "__main__":
    main()
