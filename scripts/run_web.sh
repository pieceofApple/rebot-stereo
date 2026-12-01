#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

PORT="${PORT:-8080}"
model="depth/models/depth_anything_v2_small.onnx"

if [ ! -s "$model" ]; then
  echo "缺少单目先验模型：$model" >&2
  echo "先运行：bash scripts/download_models.sh" >&2
  echo "或从已有部署复制：" >&2
  echo "  cp \"/home/serin/rebot_ref/test/双目测距、深度图、标定代码/双目测距、深度图、标定代码/Depth（深度图）/models/depth_anything_v2_small.onnx\" $model" >&2
  exit 1
fi

exec python3 depth/mono_fusion.py --live --web --port "$PORT" "$@"