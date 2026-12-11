#!/usr/bin/env bash
set -euo pipefail

container="${RS_DRIVER_CONTAINER:-rebot-arm-driver}"
exec docker exec -w /workspace/tools/grasp_servo "$container" bash -c '
    set -e
    source /opt/ros/jazzy/setup.bash
    source /build/install/setup.bash
    exec python3 -u strategies/rs_orange_pick/rs_pick_cycle.py "$@"
' _ "$@"
