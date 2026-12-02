#!/usr/bin/env bash
# Grade Great Lakes code bundles in the local isolated Docker grader.
# Usage: greatlakes-grade-code.sh REMOTE_GRADE_DIR
# Set GL_SSH to the ssh command for an authenticated connection,
# for example "ssh -S ~/.ssh/cm-greatlakes greatlakes.arc-ts.umich.edu".
set -euo pipefail
[[ $# -eq 1 ]] || { echo 'Usage: greatlakes-grade-code.sh REMOTE_GRADE_DIR' >&2; exit 2; }
remote=$1
read -r -a ssh_command <<< "${GL_SSH:?Set GL_SSH to the ssh command for Great Lakes}"
cd "$(dirname "$0")/.."
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
samples=$("${ssh_command[@]}" "cd '$remote' && ls -d sample-*" 2>/dev/null)
[[ -n $samples ]] || { echo "No sample directories in $remote" >&2; exit 1; }
for sample in $samples; do
  mkdir -p "$stage/$sample"
  "${ssh_command[@]}" "cat '$remote/$sample/bundle.json'" 2>/dev/null > "$stage/$sample/bundle.json"
  scripts/grade-code.sh "$stage/$sample" > "$stage/$sample/grades.json"
  "${ssh_command[@]}" "cat > '$remote/$sample/grades.json'" < "$stage/$sample/grades.json" 2>/dev/null
  python3 -c 'import json, sys; grades = json.load(open(sys.argv[1])); print(sys.argv[2], sum(v == "correct" for v in grades.values()), "/", len(grades))' \
    "$stage/$sample/grades.json" "$sample"
done
