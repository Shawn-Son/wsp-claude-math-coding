#!/usr/bin/env bash
# On the Mac: hold one A40 job on the cluster, wait until it runs, start one editing session in it, and cancel
# the hold job when the session ends. Detached runs survive an app restart; caffeinate keeps the Mac awake.
# Usage: WSP_ACCOUNT=SLURM_ACCOUNT WSP_PARTITION=PARTITION launch-chain.sh EDITOR DOMAIN REPEAT [launcher options]
#   e.g. launch-chain.sh fable math 1 --continue-from fable-math-r1     (a continued, round-2 session)
# A continued session runs from the round-2 checkout (~/wsp-cluster-r2, see cluster-sync-r2.sh).
set -uo pipefail
cd "$(dirname "$0")/.."
[[ $# -ge 3 ]] || { echo 'Usage: WSP_ACCOUNT=ACCOUNT WSP_PARTITION=PARTITION launch-chain.sh EDITOR DOMAIN REPEAT [launcher options]' >&2; exit 2; }
account=${WSP_ACCOUNT:?set WSP_ACCOUNT to the Slurm account}
partition=${WSP_PARTITION:?set WSP_PARTITION to the Slurm GPU partition}
root=${WSP_ROOT:?set WSP_ROOT to the project directory on the cluster}
host=${WSP_CLUSTER_HOST:?set WSP_CLUSTER_HOST to the cluster login host}
socket="$HOME/.ssh/cm-cluster"
gl() { ssh -S "$socket" -o BatchMode=yes -o ConnectTimeout=15 "$host" "$@"; }

code=wsp-cluster
case " $* " in *" --continue-from "*) code=wsp-cluster-r2 ;; esac
out=$(gl "sbatch --parsable -A $account -p $partition --gres=gpu:1 -c 8 --mem=64G -t 08:00:00 -J wsp-edit \
  -o $root/logs/hold-%j.log --wrap \"bash ~/$code/scripts/cluster.sh $root hold\"" | grep -E '^[0-9]+')
job=${out%%;*}
case "$job" in '' | *[!0-9]*) echo "no job id from sbatch: '$out'" >&2; exit 1 ;; esac
echo "hold job $job submitted"
while :; do
  state=$(gl "squeue -j $job -h -o %T" | grep -E '^[A-Z]+$')
  [[ $state == RUNNING ]] && break
  [[ -z $state ]] && { echo "hold job $job is gone" >&2; exit 1; }
  sleep 30
done
echo "hold job running $(date)"
caffeinate -i -s .venv/bin/python -m wsp.launch_editor "$@" --job "$job"
echo "launcher exit $? $(date)"
gl "scancel $job"
echo "cancelled hold job $job"
