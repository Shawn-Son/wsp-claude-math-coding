#!/usr/bin/env bash
# Run gates G3/G4/G8 inside a held GPU allocation from the Great Lakes login node.
# Usage: gl-gate.sh JOBID   (WSP_ROOT defaults to the stats_dept1 scratch project)
set -euo pipefail
job=$1
root=${WSP_ROOT:-/scratch/stats_dept_root/stats_dept1/minhyeok/wsp}
code=$(cd "$(dirname "$0")/.." && pwd)
out=$root/gate-g3
module load singularity/4.4.1 >/dev/null 2>&1 || true
py=$root/inference-venv/bin/python
run() {
  srun --jobid="$job" --overlap -n1 singularity exec --nv --cleanenv --bind "$root:$root" --bind "$code:$code:ro" \
    --pwd "$code" --env "HF_HOME=$root/hf,HF_HUB_OFFLINE=1,XDG_CACHE_HOME=$root/cache,VLLM_NO_USAGE_STATS=1" \
    "$root/vllm-0.34.0.sif" "$@"
}
rm -rf "$out"
mkdir -p "$out"
run "$py" -m unittest discover -s tests
run "$py" scripts/gate_g3.py "$root/data" "$out" --full
mapfile -t ids < <(python3 -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["ids"]))' "$out/edited_texts.json")
run "$py" -m wsp.run gsm8k "$root/data" "$out/run-ckpt" --task-id "${ids[0]}" --task-id "${ids[1]}" \
  --max-tokens 64 --batch 2 --checkpoint "$out/ckpt-edit"
run "$py" - "$out" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
worker = json.loads((out / "edited_texts.json").read_text())
runner = {json.loads(p.read_text())["task_id"]: json.loads(p.read_text())["raw"]
          for p in (out / "run-ckpt" / "outputs").glob("*.json")}
same = [runner[i] == t for i, t in zip(worker["ids"], worker["texts"])]
print("G4 exported checkpoint reproduces worker generation:", same)
report = json.loads((out / "report.json").read_text())
report["g4_runner_matches_worker"] = same
(out / "report.json").write_text(json.dumps(report, indent=1))
PY
