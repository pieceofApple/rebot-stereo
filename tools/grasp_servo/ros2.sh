#!/usr/bin/env bash
# Run a ros2 CLI command inside the driver container with ROS already sourced.
# No need to define $RUN or type docker exec by hand.
#
# Usage:
#   bash tools/grasp_servo/ros2.sh topic list
#   bash tools/grasp_servo/ros2.sh service call /rebotarm/enable std_srvs/srv/Trigger '{}'
#   bash tools/grasp_servo/ros2.sh action send_goal /rebotarm/gripper/command \
#     control_msgs/action/GripperCommand '{command: {position: -2.965, max_effort: 1.0}}'
#
# Env:
#   NAME  container name (default: rebot-arm-driver)
set -euo pipefail
NAME="${NAME:-rebot-arm-driver}"

if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
  echo "container $NAME is not running." >&2
  echo "start it first: bash tools/grasp_servo/start_session.sh" >&2
  exit 1
fi

exec docker exec "$NAME" bash -lc \
  'source /opt/ros/jazzy/setup.bash; source /workspace/ros2_ws/install/setup.bash 2>/dev/null; exec ros2 "$@"' \
  _ "$@"
