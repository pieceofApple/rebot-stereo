#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p depth/models
out="depth/models/depth_anything_v2_small.onnx"
url="https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"

if [ -f "$out" ]; then
  echo "already exists: $out"
  exit 0
fi

echo "downloading Depth Anything V2 Small (~95 MB)..."
curl -L --fail --retry 2 -o "$out" "$url"
ls -lh "$out"
echo "done"