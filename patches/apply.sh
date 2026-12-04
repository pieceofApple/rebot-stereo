#!/usr/bin/env bash
# Apply the local submodule fixes (see patches/README.md).
# Safe to run more than once; already-applied patches are skipped.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

apply_one() {
  local name="$1"
  local sub="ros2_ws/third_party/$name"
  local patch="$ROOT/patches/$name.patch"
  if [ ! -d "$sub/.git" ] && [ ! -f "$sub/.git" ]; then
    echo "$name: submodule missing (run git submodule update --init)" >&2
    return 0
  fi
  if git -C "$sub" apply --reverse --check "$patch" >/dev/null 2>&1; then
    echo "$name: already applied"
  elif git -C "$sub" apply --check "$patch" >/dev/null 2>&1; then
    git -C "$sub" apply "$patch"
    echo "$name: applied"
  else
    echo "$name: cannot apply (working tree already differs); inspect manually" >&2
  fi
}

apply_one reBotArmController_ROS2
apply_one reBotArm_control_py
