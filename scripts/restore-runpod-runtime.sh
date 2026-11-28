#!/usr/bin/env bash
# Print the path of a verified GPU environment. Use the same RunPod image.
set -euo pipefail
if grep -qx OK /workspace/wsp-setup.log 2>/dev/null && [[ -x /workspace/wsp-venv/bin/python ]]; then
  printf '%s\n' /workspace/wsp-venv
  exit 0
fi
target=/opt/wsp-venv
archive=/workspace/wsp-runtime/venv.tar.zst
if [[ ! -d "$target" ]]; then
  test -s "$archive"
  stage=$(mktemp -d /opt/.wsp-restore.XXXXXX)
  trap 'rmdir "$stage" 2>/dev/null || true' EXIT
  tar --zstd -xf "$archive" -C "$stage"
  "$stage/wsp-venv/bin/python" -c 'import torch, vllm; assert torch.cuda.is_available()' >&2
  mv "$stage/wsp-venv" "$target"
fi
"$target/bin/python" -c 'import torch, vllm; assert torch.cuda.is_available()' >&2
printf '%s\n' "$target"
