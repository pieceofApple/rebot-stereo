#!/usr/bin/env bash
# Run a grasp_servo python script inside the driver container.
#
# Usage:
#   bash tools/grasp_servo/run.sh servo_node.py status
#   bash tools/grasp_servo/run.sh servo_node.py pick
#   bash tools/grasp_servo/run.sh servo_node.py trackonly 364 294 64 64 600
#   bash tools/grasp_servo/run.sh servo_node.py trackobj 0 600
#   bash tools/grasp_servo/run.sh moveit_joint.py 0 0 0 0 0 0
#
# Host path ~/project/rebot-stereo is mounted at /workspace in the container.
set -euo pipefail
NAME="${NAME:-rebot-arm-driver}"

if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
  echo "container $NAME is not running." >&2
  echo "start it first: bash tools/grasp_servo/start_session.sh" >&2
  exit 1
fi

exec docker exec "$NAME" bash -lc \
  'source /opt/ros/jazzy/setup.bash; source /workspace/ros2_ws/install/setup.bash 2>/dev/null; exec python3 "/workspace/tools/grasp_servo/$1" "${@:2}"' \
  _ "$@"