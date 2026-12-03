#!/usr/bin/env bash
# Run a fixed list of formal evaluations one after another inside Great Lakes, with no help from the Mac.
# Usage (as a Slurm job): eval-queue.sh ROOT LIST [GENERATION]
# LIST has one evaluation per line, in the order to run:
#   DATASET RUN_DIR CHECKPOINT SEED CHECKOUT      ("-" for no checkpoint or the protocol's seed)
# Each job queues its own successor before it starts, so a time limit only costs the batch in progress.
# An evaluation is done when RUN_DIR/.done exists; one that fails three times is left for a person.
set -uo pipefail
[[ $# -ge 2 && $# -le 3 ]] || { echo 'Usage: eval-queue.sh ROOT LIST [GENERATION]' >&2; exit 2; }
[[ -n ${SLURM_JOB_ID:-} ]] || { echo 'Run within a Great Lakes Slurm allocation.' >&2; exit 1; }
root=$(realpath -e "$1")
list=$(realpath -e "$2")
generation=${3:-1}
self=$(realpath "$0")
keep="$HOME/wsp-results/eval-2026-12"

open() {
  # Lines still to run: not done and not failed three times.
  while read -r dataset run checkpoint seed checkout; do
    [[ -z ${dataset:-} || $dataset == \#* ]] && continue
    [[ -e $run/.done ]] && continue
    [[ $(cat "$run/.failures" 2>/dev/null || echo 0) -ge 3 ]] && continue
    echo "$dataset $run $checkpoint $seed $checkout"
  done < "$list"
}

[[ -n $(open) ]] || { echo 'Nothing left to run.'; exit 0; }
if [[ $generation -lt 14 ]]; then
  sbatch --parsable --dependency="afterany:$SLURM_JOB_ID" -A "$SLURM_JOB_ACCOUNT" -p "$SLURM_JOB_PARTITION" \
    --gres=gpu:1 -c 8 --mem=64G -t 08:00:00 -J wsp-eval -o "$root/logs/eval-%j.log" \
    --wrap "bash '$self' '$root' '$list' $((generation + 1))" \
    || echo 'Could not queue the next job; resubmit by hand when this one ends.' >&2
fi

while read -r dataset run checkpoint seed checkout; do
  echo "=== $(date '+%F %T') $dataset $run checkpoint=$checkpoint seed=$seed"
  arguments=("$root" formal "$dataset" "$run")
  [[ $checkpoint == - ]] || arguments+=("$checkpoint")
  if [[ $seed == - ]]; then unset WSP_SEED; else export WSP_SEED=$seed; fi
  if bash "$checkout/scripts/greatlakes.sh" "${arguments[@]}"; then
    echo "$SLURM_JOB_ID $(date '+%F %T')" > "$run/.done"
    name=$(realpath --relative-to="$root" "$run")
    mkdir -p "$keep/$name" && rsync -a --exclude .writer "$run/" "$keep/$name/"
    echo "=== $(date '+%F %T') done $run"
  else
    echo $(( $(cat "$run/.failures" 2>/dev/null || echo 0) + 1 )) > "$run/.failures"
    echo "=== $(date '+%F %T') FAILED $run" >&2
  fi
done < <(open)
