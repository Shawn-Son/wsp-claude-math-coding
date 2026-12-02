"""Gate K2: the editor kernel on Great Lakes is isolated and its edit functions work.

python scripts/gate_kernel.py JOBID   (run on the Mac; JOBID is a held Great Lakes job, CPU is enough)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wsp.worker_client import WorkerClient  # noqa: E402

ROOT = "/scratch/stats_dept_root/stats_dept1/minhyeok/wsp"
NAME = "model.language_model.layers.5.mlp.down_proj.weight"
CELLS = {
    "network": "import socket\ntry:\n    socket.create_connection(('1.1.1.1', 443), timeout=5); print('OPEN')\n"
               "except OSError as e:\n    print('blocked', type(e).__name__)",
    "dns": "import socket\ntry:\n    print('OPEN', socket.gethostbyname('huggingface.co'))\n"
           "except OSError as e:\n    print('blocked', type(e).__name__)",
    "files": "import os\nprint({p: os.path.exists(p) for p in ['/scratch', '/gpfs', '/home/minhyeok/wsp-results', "
             f"'{ROOT}/data', '{ROOT}/baseline-a40', '{ROOT}/pool']}}, sorted(os.listdir('/work')), "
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
    job = sys.argv[1]
    remote = (f"srun --jobid={job} --overlap -n1 bash ~/wsp-greatlakes/scripts/greatlakes.sh {ROOT} kernel "
              f"{ROOT}/gate-kernel gsm8k")
    client = WorkerClient(["ssh", "-S", str(Path.home() / ".ssh/cm-greatlakes"), "-o", "BatchMode=yes",
                           "greatlakes.arc-ts.umich.edu", remote], log_path="/dev/stderr")
    print("ready", client.call("ready", timeout=600))
    report = {}
    for label, code in CELLS.items():
        result = client.call("run", {"code": code}, timeout=600)
        report[label] = result
        print(f"--- {label} (ok={result['ok']}, {result['seconds']} s)\n{result['output'].strip()[-600:]}")
    client.close()
    Path("runs/gate-kernel.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
