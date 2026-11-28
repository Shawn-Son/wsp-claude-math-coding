#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-/workspace/wsp-cache}"
venv="${WSP_VENV:-/workspace/wsp-venv}"
data="${WSP_DATA:-/workspace/wsp-data}"
python3 -m venv "$venv"
"$venv/bin/python" -m pip install 'vllm==0.34.0' -r requirements.txt
"$venv/bin/python" -m wsp.data "$data"
"$venv/bin/python" - <<'PY'
from huggingface_hub import snapshot_download
from wsp.io import PROTOCOL
repo, revision = PROTOCOL["model"]
print(snapshot_download(repo, revision=revision))
PY
"$venv/bin/python" -m unittest discover -s tests -v
