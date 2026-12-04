#!/usr/bin/env bash
# Stop the grasp session safely:
#   pipeline/web -> safe_home -> motor disable.
#
# Usage:
#   bash tools/grasp_servo/stop_session.sh              # safe_home + disable
#   NO_HOME=1 bash tools/grasp_servo/stop_session.sh    # only disable
#   STOP_CONTAINER=1 bash tools/grasp_servo/stop_session.sh
set -uo pipefail
cd "$(dirname "$0")/../.."

NAME="${NAME:-rebot-arm-driver}"
NO_HOME="${NO_HOME:-0}"
STOP_CONTAINER="${STOP_CONTAINER:-0}"

if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
  echo "container $NAME is not running"
  exit 0
fi

ROS='source /opt/ros/jazzy/setup.bash; source /workspace/ros2_ws/install/setup.bash 2>/dev/null;'

echo "== stop pipeline / web =="
docker exec "$NAME" bash -lc "ps -eo pid,args | grep -E '[p]ick_and_place.launch|[s]tereo_camera|[g]rasp_bridge|[g]rasp_executor|[c]am_web.py|[s]tate_writer.py' | awk '{print \$1}' | xargs -r kill -9" || true

if [ "$NO_HOME" != "1" ]; then
  echo "== safe_home =="
  docker exec "$NAME" bash -lc "$ROS timeout 30 ros2 service call /rebotarm/safe_home std_srvs/srv/Trigger '{}'" | tail -2 || true
fi

echo "== disable =="
docker exec "$NAME" bash -lc "$ROS timeout 10 ros2 service call /rebotarm/disable std_srvs/srv/Trigger '{}'" | tail -2 || true

if [ "$STOP_CONTAINER" = "1" ]; then
  echo "== stop container =="
  docker stop -t 20 "$NAME" >/dev/null 2>&1 || true
fi
echo "done"