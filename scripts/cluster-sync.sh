#!/usr/bin/env bash
# Copy the code (not data, runs or environments) to the cluster checkout over the control socket.
# Usage: cluster-sync.sh [REMOTE_DIR]   (default ~/wsp-cluster)
set -euo pipefail
cd "$(dirname "$0")/.."
remote=${1:-wsp-cluster}
rsync -a --delete --exclude '.git/' --exclude '.venv/' --exclude 'data/' --exclude 'runs/' \
  --exclude '__pycache__/' --exclude COMMIT --exclude '*.pdf' --exclude 'docs/' \
  -e "ssh -S $HOME/.ssh/cm-cluster" ./ "${WSP_CLUSTER_HOST:?set WSP_CLUSTER_HOST to the cluster login host}:$remote/"
