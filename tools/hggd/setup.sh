#!/usr/bin/env bash
# Fetch the HGGD checkpoint (40 MB) and FastSAM-s (23 MB) if missing.
set -euo pipefail
cd "$(dirname "$0")"
root="$(cd ../.. && pwd)"

dst="vendor/hggd_checkpoint.pth"
if [ -s "$dst" ]; then
  echo "already exists: $dst"
else
  mkdir -p vendor
  url="https://raw.githubusercontent.com/ThomasVroom/HGGD-MCU/master/resources/checkpoint"
  echo "downloading $url"
  curl -L --fail --retry 3 --connect-timeout 15 -o "$dst" "$url"
  ls -lh "$dst"

  python3 - <<'EOF'
import torch
ck = torch.load("vendor/hggd_checkpoint.pth", map_location="cpu", weights_only=False)
print("keys:", list(ck.keys()))
EOF
fi

fastsam="$root/yolo/FastSAM-s.pt"
if [ -s "$fastsam" ]; then
  echo "already exists: $fastsam"
else
  mkdir -p "$root/yolo"
  url="https://github.com/ultralytics/assets/releases/download/v8.4.0/FastSAM-s.pt"
  echo "downloading $url"
  curl -L --fail --retry 3 --connect-timeout 15 -o "$fastsam" "$url"
  ls -lh "$fastsam"
fi