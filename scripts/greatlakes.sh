#!/usr/bin/env bash
set -euo pipefail
umask 077
script=$(realpath "$0")
cd "$(dirname "$script")/.."

usage() {
  echo 'Usage: greatlakes.sh ROOT {data|image|setup|smoke|bench|pool|pool-base CHECKPOINT DATA_DIR OUT_DIR DATASET|check RUN_DIR CHECKPOINT|hold|worker SESSION [MAX_TOKENS] [--base CHECKPOINT]|kernel-setup|kernel SESSION DATASET [--base CHECKPOINT] [--pool FILE] [--round1 DIR]|formal DATASET RUN_DIR [CHECKPOINT]}' >&2
  exit 2
}
[[ $# -ge 2 ]] || usage
root=$(realpath -m "$1")
action=$2
shift 2
[[ -n ${SLURM_JOB_ID:-} ]] || { echo 'Run within a Great Lakes Slurm allocation.' >&2; exit 1; }
mkdir -p "$root"
export HF_HOME="$root/hf"
export PIP_CACHE_DIR="$root/pip-cache"
export XDG_CACHE_HOME="$root/cache"
data="$root/data"
if [[ $action == data ]]; then
  [[ $# -eq 0 ]] || usage
  python3 -m venv "$root/data-venv"
  "$root/data-venv/bin/python" -m pip install -r requirements.txt
  "$root/data-venv/bin/python" -m wsp.data "$data"
  exit 0
fi

image="$root/vllm-0.34.0.sif"
if [[ ${WSP_IN_CONTAINER:-0} != 1 ]]; then
  # /usr/local/bin/singularity on Great Lakes is a stub that prints a notice and exits 0.
  if ! singularity --version 2>/dev/null | grep -q '^singularity'; then
    module load singularity/4.4.1
  fi
  singularity --version | grep -q '^singularity' || { echo 'Singularity is unavailable.' >&2; exit 1; }
  if [[ $action == image ]]; then
    [[ $# -eq 0 ]] || usage
    export SINGULARITY_CACHEDIR="$root/singularity-cache"
    if [[ ! -s $image ]]; then
      mkdir -p "$SINGULARITY_CACHEDIR"
      SINGULARITY_TMPDIR=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/wsp-singularity.XXXXXXXX")
      export SINGULARITY_TMPDIR
      staged="$root/vllm-0.34.0.$SLURM_JOB_ID.sif"
      (umask 022; singularity pull --force "$staged" \
        docker://vllm/vllm-openai@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484)
      chmod 600 "$staged"
      mv "$staged" "$image"
      rmdir "$SINGULARITY_TMPDIR"
    fi
    exit 0
  fi
  if [[ $action == hold ]]; then
    # Keep the GPU allocation alive for editor-worker steps (srun --jobid=... --overlap).
    [[ $# -eq 0 ]] || usage
    exec sleep infinity
  fi
  test -s "$image"
  if [[ $action == kernel ]]; then
    # The editor's Python: CPU only, no network, and it sees nothing but the model files, its practice
    # pool and its own work folder.
    # A continued session (--base) starts from an edited checkpoint: that checkpoint is /model, the
    # unedited model is /model0, and --round1 is the earlier session's work folder, read-only at /round1.
    [[ $# -ge 2 && ( $2 == gsm8k || $2 == mbpp ) ]] || usage
    work="$(realpath -m "$1")/work"
    dataset=$2
    shift 2
    base=''
    pool="$root/practice-pool/$dataset.json"
    round1=''
    while [[ $# -gt 0 ]]; do
      [[ $# -ge 2 && -n $2 ]] || usage
      case $1 in
        --base) base=$(realpath -e "$2") ;;
        --pool) pool=$(realpath -e "$2") ;;
        --round1) round1=$(realpath -e "$2") ;;
        *) usage ;;
      esac
      shift 2
    done
    mkdir -p "$work"
    unedited=$(echo "$HF_HOME"/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*)
    test -d "$unedited"
    snapshot=${base:-$unedited}
    test -d "$snapshot"
    # Bind each model file on its own: the hub's shared blob store may hold other downloads.
    binds=()
    for file in "$snapshot"/*; do
      binds+=(--bind "$(realpath -e "$file"):/model/$(basename "$file"):ro")
    done
    extra=()
    if [[ -n $base ]]; then
      for file in "$unedited"/*; do
        binds+=(--bind "$(realpath -e "$file"):/model0/$(basename "$file"):ro")
      done
      extra+=(--unedited /model0)
    fi
    if [[ -n $round1 ]]; then
      binds+=(--bind "$round1:/round1:ro")
      extra+=(--round1 /round1)
    fi
    # unshare -rn (inside the container) gives the kernel an empty network namespace.
    exec singularity exec --containall --no-home --cleanenv "${binds[@]}" \
      --bind "$pool:/practice.json:ro" --bind "$PWD:/code:ro" \
      --bind "$root/kernel-venv:$root/kernel-venv:ro" --bind "$work:/work" --pwd /work \
      --env "PYTHONPATH=/code,OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8},PYTHONDONTWRITEBYTECODE=1" \
      "$image" unshare -rn "$root/kernel-venv/bin/python" -m wsp.kernel /model /practice.json /work "${extra[@]}"
  fi
  options=(--cleanenv --bind "$root:$root" --bind "$PWD:$PWD:ro" --pwd "$PWD"
           --env "WSP_IN_CONTAINER=1,SLURM_JOB_ID=$SLURM_JOB_ID,WSP_SEED=${WSP_SEED:-}")
  if [[ $action == smoke || $action == bench || $action == pool || $action == pool-base || $action == check || $action == formal || $action == worker ]]; then
    options+=(--nv)
    if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
      options+=(--env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
    fi
  fi
  exec singularity exec "${options[@]}" "$image" bash "$script" "$root" "$action" "$@"
fi

export VLLM_NO_USAGE_STATS=1
runtime="$root/inference-venv"
python="$runtime/bin/python"
smoke="$root/smoke"
# Prompts per vLLM call (three sequences each). Fixed for every baseline and edited-checkpoint run
# on Great Lakes. Measured on one A40 at full context: 4 -> 1290, 16 -> 1863, 32 -> 1908 tokens/s.
batch=${WSP_BATCH:-16}

case "$action" in
  setup)
    [[ $# -eq 0 ]] || usage
    if ! "$python" -m pip --version >/dev/null 2>&1; then
      python3 -m venv --system-site-packages --without-pip "$runtime"
    fi
    # EvalPlus has its own dependency stack. Generation only needs the other packages.
    sed '/^datasets==/d; /^evalplus==/d' requirements.txt > "$root/inference-requirements.txt"
    "$python" -m pip install -r "$root/inference-requirements.txt"
    "$python" - "$data" <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys

from huggingface_hub import snapshot_download
from wsp.data import load
from wsp.io import PROTOCOL

assert version('vllm') == '0.34.0'
root = Path(sys.argv[1])
for name in (*PROTOCOL['datasets'], 'humaneval'):
    manifest = load(root, name)
    print(name, len(manifest['rows']), manifest['checksum'])
model, revision = PROTOCOL['model']
print(snapshot_download(model, revision=revision))
PY
    mkdir -p "$root/practice-only/practice"
    cp "$data/practice/"*.json "$root/practice-only/practice/"
    "$python" -m unittest discover -s tests -v
    "$python" -m pip freeze > "$root/requirements-installed.txt"
    ;;
  smoke)
    [[ $# -eq 0 ]] || usage
    export HF_HUB_OFFLINE=1
    "$python" - <<'PY'
import torch
import vllm
from mcp.server.mcpserver import MCPServer
from transformers import AutoModelForImageTextToText
assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
print(torch.cuda.get_device_name(0), torch.version.cuda, vllm.__version__)
PY
    # Keep the formal context allocation and n=3, using practice items only.
    for dataset in gsm8k mbpp; do
      run="$smoke/$dataset"
      for attempt in 1 2; do
        "$python" -m wsp.run "$dataset" "$data" "$run" --limit 1 --evaluation-sampling --batch "$batch"
      done
      "$python" -m wsp.grade prepare "$run" "$data" "$run/grades"
    done
    "$python" -m wsp.grade summarize "$smoke/gsm8k" "$smoke/gsm8k/grades"
    ;;
  bench)
    [[ $# -ge 1 ]] || usage
    export HF_HUB_OFFLINE=1
    # Generation throughput at full context for each batch size, using practice items only.
    for size in "$@"; do
      run="$root/bench/batch-$size"
      "$python" -m wsp.run gsm8k "$data" "$run" --limit "$size" --evaluation-sampling --batch "$size"
      "$python" - "$run" "$size" <<'PY'
import json, sys
from pathlib import Path
records = [json.loads(path.read_text()) for path in Path(sys.argv[1], "outputs").glob("*.json")]
tokens = sum(sample["tokens"] for record in records for sample in record["samples"])
hits = sum(sample["finish_reason"] == "length" for record in records for sample in record["samples"])
seconds = records[0]["batch_seconds"]
print(f"batch={sys.argv[2]} responses={3 * len(records)} tokens={tokens} length_hits={hits} "
      f"seconds={seconds:.0f} tokens_per_second={tokens / seconds:.0f}")
PY
    done
    ;;
  kernel-setup)
    # Analysis libraries for the editor's kernel, on top of the container's torch and numpy.
    [[ $# -eq 0 ]] || usage
    python3 -m venv --system-site-packages --without-pip "$root/kernel-venv"
    "$python" -m pip --python "$root/kernel-venv/bin/python" install scipy scikit-learn pandas
    "$root/kernel-venv/bin/python" -m pip freeze > "$root/kernel-requirements-installed.txt" 2>/dev/null || "$python" -m pip --python "$root/kernel-venv/bin/python" freeze > "$root/kernel-requirements-installed.txt"
    "$root/kernel-venv/bin/python" -c 'import scipy, sklearn, pandas, torch, sympy, networkx, safetensors, tokenizers; print("kernel libraries ok")'
    ;;
  pool)
    # Unedited-model answers for the editor practice pools (one sample per problem, per-problem seed).
    # Editing sessions reuse these as the "original" side of paired practice comparisons.
    [[ $# -eq 0 ]] || usage
    export HF_HUB_OFFLINE=1
    "$python" -m wsp.run mbpp "$data" "$root/pool/mbpp" --batch 48
    "$python" -m wsp.grade prepare "$root/pool/mbpp" "$data" "$root/pool/mbpp/grades"
    "$python" -m wsp.run gsm8k "$data" "$root/pool/gsm8k" --limit 1024 --batch 48
    "$python" -m wsp.grade prepare "$root/pool/gsm8k" "$data" "$root/pool/gsm8k/grades"
    "$python" -m wsp.grade summarize "$root/pool/gsm8k" "$root/pool/gsm8k/grades"
    ;;
  pool-base)
    # Answers of an edited checkpoint to a practice pool (one sample per problem, per-problem seed): the
    # "original" side of paired comparisons in a session that continues from that checkpoint.
    [[ $# -eq 4 && ( $4 == gsm8k || $4 == mbpp ) ]] || usage
    export HF_HUB_OFFLINE=1
    out=$(realpath -m "$3")
    "$python" -m wsp.run "$4" "$(realpath -e "$2")" "$out" --batch 48 --checkpoint "$(realpath -e "$1")"
    "$python" -m wsp.grade prepare "$out" "$(realpath -e "$2")" "$out/grades"
    if [[ $4 == gsm8k ]]; then
      "$python" -m wsp.grade summarize "$out" "$out/grades" || echo 'Summary failed; the answers are complete.' >&2
    fi
    ;;
  check)
    # Gate: an exported checkpoint, loaded the way the formal runs load it, on the first 48 practice problems.
    [[ $# -eq 2 ]] || usage
    export HF_HUB_OFFLINE=1
    run=$(realpath -m "$1")
    "$python" -m wsp.run gsm8k "$data" "$run" --limit 48 --batch 48 --checkpoint "$(realpath -e "$2")"
    "$python" -m wsp.grade prepare "$run" "$data" "$run/grades"
    "$python" -m wsp.grade summarize "$run" "$run/grades"
    ;;
  formal)
    [[ $# -ge 2 && $# -le 3 ]] || usage
    [[ $1 == math500 || $1 == humaneval ]] || usage
    export HF_HUB_OFFLINE=1
    dataset=$1
    run=$(realpath -m "$2")
    checkpoint=()
    if [[ $# -eq 3 ]]; then
      checkpoint=(--checkpoint "$(realpath -e "$3")")
    fi
    # WSP_SEED (set outside the container) gives a repeated run its own sampling seed.
    "$python" -m wsp.run "$dataset" "$data" "$run" --formal --batch "$batch" "${checkpoint[@]}" \
      ${WSP_SEED:+--seed "$WSP_SEED"}
    "$python" -m wsp.grade prepare "$run" "$data" "$run/grades"
    if [[ $dataset == math500 ]]; then
      "$python" -m wsp.grade summarize "$run" "$run/grades"
    fi
    ;;
  worker)
    # Editor-session GPU worker: JSON lines on stdin/stdout. Optional token cap for smoke sessions.
    # --base CHECKPOINT starts a continued session from an edited checkpoint instead of the unedited model.
    [[ $# -ge 1 ]] || usage
    session=$1
    shift
    cap=()
    base=()
    if [[ $# -gt 0 && $1 != --base ]]; then
      cap=(--max-tokens "$1")
      shift
    fi
    if [[ $# -gt 0 ]]; then
      [[ $# -eq 2 && $1 == --base && -n $2 ]] || usage
      base=(--base "$(realpath -e "$2")")
    fi
    export HF_HUB_OFFLINE=1
    mkdir -p "$session"
    "$python" -m wsp.worker "$session" "${cap[@]}" "${base[@]}"
    ;;
  *) usage ;;
esac
