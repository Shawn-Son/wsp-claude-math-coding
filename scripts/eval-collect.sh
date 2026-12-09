#!/usr/bin/env bash
# On the Mac: fetch every finished evaluation of the cluster queue, grade the HumanEval+ ones in the
# local isolated grader, write their summaries and copy the grades back.
# Usage: eval-collect.sh [--watch]     (--watch repeats every five minutes until all runs are collected)
set -uo pipefail
cd "$(dirname "$0")/.."
root=${WSP_ROOT:?set WSP_ROOT to the project directory on the cluster}
host=${WSP_CLUSTER_HOST:?set WSP_CLUSTER_HOST to the cluster login host}
socket="$HOME/.ssh/cm-cluster"
gl() { ssh -S "$socket" -o BatchMode=yes -o ConnectTimeout=15 "$host" "$@" 2>/dev/null; }
python=.venv/bin/python

collect() {
  local left=0 dataset run rest name here sample
  while read -r dataset run rest; do
    name=${run#"$root"/eval/}
    here=runs/eval/$name
    [[ -s $here/grades/summary.json ]] && continue
    if ! gl "test -e '$run/.done'" </dev/null; then left=$((left + 1)); continue; fi
    mkdir -p "$here"
    rsync -a --exclude .writer -e "ssh -S $socket" "$host:$run/" "$here/" </dev/null || { left=$((left + 1)); continue; }
    if [[ $dataset == humaneval ]]; then
      for sample in "$here"/grades/sample-*; do
        [[ -s $sample/grades.json ]] && continue
        scripts/grade-code.sh "$sample" > "$sample/grades.json.part" 2> "$sample/grader.log" </dev/null \
          && mv "$sample/grades.json.part" "$sample/grades.json" || { rm -f "$sample/grades.json.part"; left=$((left + 1)); continue 2; }
      done
      "$python" -m wsp.grade summarize "$here" "$here/grades" > /dev/null || { left=$((left + 1)); continue; }
      rsync -a -e "ssh -S $socket" "$here/grades/" "$host:$run/grades/" </dev/null
      rsync -a -e "ssh -S $socket" "$here/grades/" "$host:wsp-results/eval-2026-12/eval/$name/grades/" </dev/null
    fi
    "$python" -c 'import json, sys; s = json.load(open(sys.argv[1])); print("%s %d/%d = %.2f%% token limit %.1f%% per sample %s" % (sys.argv[2], s["correct"], s["total"], 100 * s["score"], 100 * s["token_limit_rate"], [x["correct"] for x in s["samples"]]))' \
      "$here/grades/summary.json" "$(date '+%F %T') $name"
  done < <(gl "cat '$root/eval/queue.txt'")
  return $left
}

if [[ ${1:-} == --watch ]]; then
  until collect; do sleep 300; done
  echo "$(date '+%F %T') all runs collected"
else
  collect; echo "not collected yet: $?"
fi
