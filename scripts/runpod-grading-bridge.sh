#!/usr/bin/env bash
# Run on a separate Docker host that can SSH to the trusted model Pod.
set -euo pipefail
host="${1:?expected SSH user@host}"
port="${2:?expected SSH port}"
jobs="${3:-1}"
[[ "$host" =~ ^[a-zA-Z0-9_-]+@[a-zA-Z0-9.-]+$ && "$port" =~ ^[0-9]+$ && "$jobs" =~ ^[1-9][0-9]*$ ]]
cd "$(dirname "$0")/.."
stage=$(mktemp -d "$HOME/.wsp-bridge.XXXXXX")
trap 'rm -f "$stage/bundle.json" "$stage/grades.json"; rmdir "$stage"' EXIT
for ((served = 0; served < jobs;)); do
  remote=$(ssh -o BatchMode=yes -p "$port" "$host" 'for d in /workspace/wsp-grader-queue/request.*; do if test -s "$d/bundle.json" && ! test -e "$d/grades.json"; then printf "%s\n" "$d"; break; fi; done')
  if [[ -z "$remote" ]]; then
    sleep 2
    continue
  fi
  [[ "$remote" =~ ^/workspace/wsp-grader-queue/request\.[a-zA-Z0-9]+$ ]]
  scp -q -P "$port" -o BatchMode=yes "$host:$remote/bundle.json" "$stage/bundle.json"
  ./scripts/grade-code.sh "$stage" > "$stage/grades.json"
  scp -q -P "$port" -o BatchMode=yes "$stage/grades.json" "$host:$remote/grades.incoming"
  ssh -o BatchMode=yes -p "$port" "$host" "mv '$remote/grades.incoming' '$remote/grades.json'"
  printf '%s\n' "Graded $remote" >&2
  cat "$stage/grades.json"
  served=$((served + 1))
done
