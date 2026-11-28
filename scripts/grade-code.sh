#!/usr/bin/env bash
set -euo pipefail
bundle_dir="$(cd "$1" && pwd)"
image="${WSP_GRADER_IMAGE:-wsp-grader}"
stage="$(mktemp -d "$HOME/.wsp-grader.XXXXXX")"
trap 'rm -f "$stage/bundle.json"; rmdir "$stage"' EXIT
chmod 755 "$stage"
cp "$bundle_dir/bundle.json" "$stage/bundle.json"
chmod 644 "$stage/bundle.json"
docker run --rm --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges --pids-limit 128 --memory 2g --cpus 2 \
  --tmpfs /tmp:rw,nosuid,nodev,size=512m --shm-size 128m \
  --mount "type=bind,source=$stage,target=/input,readonly" "$image"
