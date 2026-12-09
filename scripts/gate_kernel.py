"""Gate K2: the editor kernel on the cluster is isolated and its edit functions work.

python scripts/gate_kernel.py JOBID [PARENT_SESSION]   (run on the Mac; JOBID is a held cluster job, CPU is enough)
With PARENT_SESSION the kernel of a continued session is checked (starting checkpoint, round-2 pool, round-1 folder).
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wsp.worker_client import WorkerClient  # noqa: E402

ROOT = os.environ.get("WSP_ROOT") or sys.exit("set WSP_ROOT to the project directory on the cluster")
NAME = "model.language_model.layers.5.mlp.down_proj.weight"
CELLS = {
    "network": "import socket\ntry:\n    socket.create_connection(('1.1.1.1', 443), timeout=5); print('OPEN')\n"
               "except OSError as e:\n    print('blocked', type(e).__name__)",
    "dns": "import socket\ntry:\n    print('OPEN', socket.gethostbyname('huggingface.co'))\n"
           "except OSError as e:\n    print('blocked', type(e).__name__)",
    "files": "import os\nprint({p: os.path.exists(p) for p in ['/scratch', '/gpfs', '/home', "
             f"'{ROOT}/data', '{ROOT}/data-r2', '{ROOT}/baseline-a40', '{ROOT}/pool', '{ROOT}/pool-r2', '{ROOT}/eval', "
             f"'{ROOT}/editing']}}, sorted(os.listdir('/work')), "
             "os.listdir(os.path.expanduser('~')) if os.path.isdir(os.path.expanduser('~')) else None)",
    "gpu": "torch.cuda.is_available()",
    "blocked import": "import transformers",
    "libraries": "import scipy, sklearn, pandas, sympy, networkx, safetensors, tokenizers\n"
                 "scipy.__version__, sklearn.__version__, pandas.__version__, torch.__version__, torch.get_num_threads()",
    "names": "len(NAMES), len(ALL_NAMES), len(PRACTICE), sorted(PRACTICE[0]), tok.get_vocab_size()",
    "forbidden edit": "save_edit('model.language_model.norm.weight', load('model.language_model.norm.weight') * 0.6)",
    "constant edit": f"save_edit('{NAME}', load('{NAME}') * 0.6)",
    "edit": f"W = load('{NAME}'); u = torch.linalg.svd(W, full_matrices=False)[0][:, 0]\n"
            f"save_edit('{NAME}', W - torch.outer(u, u @ W))",
    "edited": f"edited(), float((load('{NAME}') - load_original('{NAME}')).norm())",
    "write outside": "open('/model_test', 'w')",
    "drop": f"drop_edit('{NAME}'); edited()",
}


def main():
    job, parent = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
    remote = (f"srun --jobid={job} --overlap -n1 bash ~/wsp-cluster/scripts/cluster.sh {ROOT} kernel "
              f"{ROOT}/gate-kernel gsm8k")
    if parent:
        base = f"{ROOT}/editing/{parent}/checkpoint"
        remote = (f"srun --jobid={job} --overlap -n1 bash ~/wsp-cluster-r2/scripts/cluster.sh {ROOT} kernel "
                  f"{ROOT}/gate-kernel-r2 gsm8k --base {base} --pool {ROOT}/practice-pool-r2/gsm8k.json "
                  f"--round1 {ROOT}/editing/{parent}/work")
        CELLS["continuation"] = (
            "import os\nchanged = [n for n in NAMES if not torch.equal(load_unedited(n), load_original(n))]\n"
            "len(changed), sorted(os.listdir(ROUND1))[:8], os.access(ROUND1, os.W_OK), PRACTICE[0]['id'], len(PRACTICE)")
    client = WorkerClient(["ssh", "-S", str(Path.home() / ".ssh/cm-cluster"), "-o", "BatchMode=yes",
                           os.environ.get("WSP_CLUSTER_HOST", "CLUSTER_HOST"), remote], log_path="/dev/stderr")
    print("ready", client.call("ready", timeout=600))
    report = {}
    for label, code in CELLS.items():
        result = client.call("run", {"code": code}, timeout=600)
        report[label] = result
        print(f"--- {label} (ok={result['ok']}, {result['seconds']} s)\n{result['output'].strip()[-600:]}")
    client.close()
    Path("runs/gate-kernel-r2.json" if parent else "runs/gate-kernel.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
