#!/usr/bin/env bash
# Run on the trusted model Pod. Only the bundle is copied to the grading host.
set -euo pipefail
queue=/workspace/wsp-grader-queue
mkdir -p "$queue"
item=$(mktemp -d "$queue/request.XXXXXXXX")
cp "$1/bundle.json" "$item/bundle.incoming"
mv "$item/bundle.incoming" "$item/bundle.json"
for ((attempt = 0; attempt < 600; ++attempt)); do
  if [[ -s "$item/grades.json" ]]; then
    cat "$item/grades.json"
    exit 0
  fi
  sleep 1
done
echo "Isolated grader did not return a result for $item" >&2
exit 1
