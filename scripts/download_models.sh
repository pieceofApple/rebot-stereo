#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p depth/models
out="depth/models/depth_anything_v2_small.onnx"

if [ -s "$out" ]; then
  echo "already exists: $out"
  exit 0
fi

# 1) 本机其它目录里已有模型时直接复用（离线最快）
for src in \
  ../rebot_ref/test/*/*/Depth*/models/depth_anything_v2_small.onnx \
  /home/serin/rebot_ref/test/*/*/Depth*/models/depth_anything_v2_small.onnx; do
  if [ -s "$src" ]; then
    echo "reusing local model: $src"
    cp "$src" "$out"
    ls -lh "$out"
    exit 0
  fi
done

# 2) 下载：官方 -> HF 镜像 -> hf-mirror.com
urls=(
  "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"
  "https://hf-mirror.com/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"
  "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx?download=true"
)

for url in "${urls[@]}"; do
  echo "downloading (~95 MB): $url"
  # -C - 断点续传；失败后换下一个源继续
  if curl -L --fail --retry 3 --retry-delay 2 --connect-timeout 15 \
       -C - -o "$out" "$url"; then
    if [ -s "$out" ]; then
      ls -lh "$out"
      echo "done"
      exit 0
    fi
  fi
  echo "source failed, trying next..."
done

rm -f "$out"
cat >&2 <<'EOF'
下载失败。可选方案：

1. 从已有部署复制：
   cp "/home/serin/rebot_ref/test/双目测距、深度图、标定代码/双目测距、深度图、标定代码/Depth（深度图）/models/depth_anything_v2_small.onnx" \
      depth/models/depth_anything_v2_small.onnx

2. 手动下载后放到 depth/models/depth_anything_v2_small.onnx

3. 用代理后重试：
   HTTPS_PROXY=http://127.0.0.1:7890 bash scripts/download_models.sh
EOF
exit 1