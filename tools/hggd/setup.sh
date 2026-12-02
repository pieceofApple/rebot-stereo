#!/usr/bin/env bash
# Fetch the HGGD checkpoint (40 MB) if it was not shipped with the repo.
set -euo pipefail
cd "$(dirname "$0")"

dst="vendor/hggd_checkpoint.pth"
if [ -s "$dst" ]; then
  echo "already exists: $dst"
  exit 0
fi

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