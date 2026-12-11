#!/usr/bin/env bash
set -euo pipefail

container="${RS_DRIVER_CONTAINER:-rebot-arm-driver}"
exec docker exec -e RS_JOINT3_VERIFY_MAX_C="${RS_JOINT3_VERIFY_MAX_C:-}" \
    -w /workspace/tools/grasp_servo "$container" bash -c '
    set -e
    source /opt/ros/jazzy/setup.bash
    source /build/install/setup.bash
    exec flock -n -E 75 /tmp/rs_segmented_pick.lock python3 -u strategies/rs_orange_pick/rs_pick_cycle.py "$@"
' _ "$@"
