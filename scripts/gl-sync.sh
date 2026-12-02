#!/usr/bin/env bash
# Copy the code (not data, runs or environments) to the Great Lakes checkout over the control socket.
# Usage: gl-sync.sh [REMOTE_DIR]   (default ~/wsp-greatlakes)
set -euo pipefail
cd "$(dirname "$0")/.."
remote=${1:-wsp-greatlakes}
rsync -a --delete --exclude '.git/' --exclude '.venv/' --exclude 'data/' --exclude 'runs/' \
  --exclude '__pycache__/' --exclude COMMIT --exclude '*.pdf' --exclude 'docs/' \
  -e "ssh -S $HOME/.ssh/cm-greatlakes" ./ "greatlakes.arc-ts.umich.edu:$remote/"
