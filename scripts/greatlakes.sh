#!/usr/bin/env bash
set -euo pipefail
umask 077
script=$(realpath "$0")
cd "$(dirname "$script")/.."

usage() {
  echo 'Usage: greatlakes.sh ROOT {data|image|setup|smoke|formal DATASET RUN_DIR [CHECKPOINT]}' >&2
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
  if ! command -v singularity >/dev/null; then
    module load singularity
  fi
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
  test -s "$image"
  options=(--cleanenv --bind "$root:$root" --bind "$PWD:$PWD:ro" --pwd "$PWD"
           --env "WSP_IN_CONTAINER=1,SLURM_JOB_ID=$SLURM_JOB_ID")
  if [[ $action == smoke || $action == formal ]]; then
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
        "$python" -m wsp.run "$dataset" "$data" "$run" --limit 1 --evaluation-sampling
      done
      "$python" -m wsp.grade prepare "$run" "$data" "$run/grades"
    done
    "$python" -m wsp.grade summarize "$smoke/gsm8k" "$smoke/gsm8k/grades"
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
    "$python" -m wsp.run "$dataset" "$data" "$run" --formal "${checkpoint[@]}"
    "$python" -m wsp.grade prepare "$run" "$data" "$run/grades"
    if [[ $dataset == math500 ]]; then
      "$python" -m wsp.grade summarize "$run" "$run/grades"
    fi
    ;;
  *) usage ;;
esac
