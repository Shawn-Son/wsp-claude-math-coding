#!/usr/bin/env bash
# On the Mac: the two round-2 sessions of 2026-12-06, one after the other. The coding session starts only if
# the math session left a checkpoint record. Logs: runs/launch_chain-<session>.log.
# Usage: WSP_ACCOUNT=SLURM_ACCOUNT launch-round2.sh
set -uo pipefail
cd "$(dirname "$0")/.."
log=runs/launch_chain-fable-math-r1-round2.log
scripts/launch-chain.sh fable math 1 --continue-from fable-math-r1 > "$log" 2>&1
[[ -f runs/editing/fable-math-r1-round2/checkpoint.json ]] \
  || { echo 'math session left no checkpoint record; coding not started' >> "$log"; exit 1; }
scripts/launch-chain.sh fable coding 1 --continue-from fable-coding-r1 > runs/launch_chain-fable-coding-r1-round2.log 2>&1
