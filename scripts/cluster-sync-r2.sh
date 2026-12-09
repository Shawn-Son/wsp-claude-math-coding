#!/usr/bin/env bash
# Build or refresh the cluster checkout used by continued (round-2) editing sessions.
# It is a copy of the round-1 checkout (~/wsp-cluster, never touched) in which only the harness files
# listed below are replaced. Nothing else of the current repository is copied: the kernel mounts this
# checkout read-only at /code, and tests/, analysis/, results/, docs/ and the README hold benchmark results.
# Usage: cluster-sync-r2.sh        (never run it while a session is using the checkout)
set -euo pipefail
cd "$(dirname "$0")/.."
host=${WSP_CLUSTER_HOST:?set WSP_CLUSTER_HOST to the cluster login host}
socket="$HOME/.ssh/cm-cluster"
files=(wsp/worker.py wsp/kernel.py wsp/controller.py wsp/launch_editor.py scripts/cluster.sh prompts/editor.md protocol.json)
ssh -S "$socket" -o BatchMode=yes "$host" 'test -d ~/wsp-cluster-r2 || cp -a ~/wsp-cluster ~/wsp-cluster-r2'
printf '%s\n' "${files[@]}" | rsync -a --files-from=- -e "ssh -S $socket" ./ "$host:wsp-cluster-r2/"
# Report every file that differs from the round-1 checkout; it must be a subset of the list above.
ssh -S "$socket" -o BatchMode=yes "$host" 'diff -rq ~/wsp-cluster ~/wsp-cluster-r2 | grep -v __pycache__ || true'
