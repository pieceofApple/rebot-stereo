#!/usr/bin/env bash
# Start the B601-RS driver and matching MoveIt/TF and FK state writer.
# MODEL=dm brings up the original full grasp session:
#   driver container -> motor enable -> MoveIt2 (TF) -> fused-depth pipeline
#   -> web panel -> state writer
#
# Usage:
#   bash tools/grasp_servo/start_session.sh
#   MODEL=dm ARM_DEV=/dev/ttyACM0 CAM_DEV=/dev/video1 bash tools/grasp_servo/start_session.sh
#   SKIP_DRIVER=1 bash tools/grasp_servo/start_session.sh   # driver already up
#
# Safety: the driver enables and holds the current pose; it does not home.
# Make sure the workspace is clear before running.
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$PWD"

IMAGE="${IMAGE:-rebotarm-ros2:jazzy-vision}"
NAME="${NAME:-rebot-arm-driver}"
MODEL="${MODEL:-rs}"
ARM_DEV="${ARM_DEV:-}"
CAM_DEV="${CAM_DEV:-}"
SKIP_DRIVER="${SKIP_DRIVER:-0}"
SERVO_MODE="${SERVO_MODE:-hardware}"
ROS='source /opt/ros/jazzy/setup.bash && source /workspace/ros2_ws/install/setup.bash &&'

case "$MODEL" in
  rs)
    if [[ "$SKIP_DRIVER" != 1 ]]; then
      MODEL=rs CHANNEL="${ARM_DEV:-${CHANNEL:-can0}}" IMAGE="$IMAGE" NAME="$NAME" DETACH=1 \
        bash scripts/start_arm.sh >/dev/null
    fi
    driver_model=
    for _ in $(seq 1 15); do
      if driver_model=$(docker exec "$NAME" bash -lc "$ROS timeout 3 ros2 param get /reBotArmController model" 2>/dev/null); then
        break
      fi
      sleep 1
    done
    if [[ "$driver_model" != "String value is: rs" ]]; then
      echo "Expected an RS driver in $NAME, got: $driver_model" >&2
      exit 1
    fi
    docker exec -d "$NAME" bash -lc "$ROS exec ros2 launch rebotarm_moveit_config hardware.launch.py model:=rs use_rviz:=false > /tmp/moveit.log 2>&1"
    docker exec -d "$NAME" bash -lc "$ROS exec python3 /workspace/tools/grasp_servo/state_writer.py --model rs > /tmp/state_writer.log 2>&1"
    echo "Started B601-RS MoveIt and FK state writer. Logs: /tmp/moveit.log, /tmp/state_writer.log"
    exit 0
    ;;
  dm) ;;
  *) echo "MODEL must be rs or dm" >&2; exit 2 ;;
esac

if [[ "$SERVO_MODE" != hardware && "$SERVO_MODE" != legacy ]]; then
  echo "SERVO_MODE must be hardware or legacy" >&2; exit 2
fi

if [ -z "$ARM_DEV" ]; then
  if [ -e /dev/ttyACM1 ]; then ARM_DEV=/dev/ttyACM1
  elif [ -e /dev/ttyACM0 ]; then ARM_DEV=/dev/ttyACM0
  else echo "no /dev/ttyACM* found; check USB/power" >&2; exit 1; fi
fi
if [ -z "$CAM_DEV" ]; then
  if [ -e /dev/video1 ]; then CAM_DEV=/dev/video1
  elif [ -e /dev/video0 ]; then CAM_DEV=/dev/video0
  else echo "no /dev/video* found" >&2; exit 1; fi
fi
echo "arm=$ARM_DEV  camera=$CAM_DEV"

if [ "$SKIP_DRIVER" != "1" ]; then
  echo "== driver container =="
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  docker run -d --rm --name "$NAME" --network host \
    -v "$ROOT:/workspace" -w /workspace/ros2_ws \
    -e PYTHONPATH=/workspace/ros2_ws/arm_bootstrap \
    -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}" \
    -e REBOT_ARM_MCU_SERIAL=1 \
    -e REBOT_ARM_CHANNEL=/dev/ttyACM0 \
    -e REBOT_STEREO_ROOT=/workspace \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
    --device="$ARM_DEV:/dev/ttyACM0" \
    --device="$CAM_DEV:/dev/video0" \
    "$IMAGE" bash -lc "source /opt/ros/jazzy/setup.bash; source install/setup.bash; \
      exec ros2 launch rebotarm_bringup driver.launch.py \
      model:=dm channel:=/dev/ttyACM0 cmd_arbitration:=reject joint_state_rate:=30.0" \
    >/dev/null
  echo "waiting for joint_states..."
  for _ in $(seq 1 30); do
    if docker exec "$NAME" bash -lc "$ROS timeout 3 ros2 topic echo /rebotarm/joint_states --once >/dev/null 2>&1"; then
      break
    fi
    sleep 1
  done
fi

echo "== motor enable =="
docker exec "$NAME" bash -lc "$ROS timeout 8 ros2 service call /rebotarm/enable std_srvs/srv/Trigger '{}'" | tail -2

echo "== MoveIt2 (TF + planning) =="
docker exec -d "$NAME" bash -lc "$ROS exec ros2 launch rebotarm_moveit_config hardware.launch.py model:=dm use_rviz:=false > /tmp/moveit.log 2>&1"
sleep 12

if [ "$SERVO_MODE" = hardware ]; then
  echo "== hardware wrist camera and read-only monitor =="
  docker exec -d "$NAME" bash -lc "$ROS export CALIB_V_OFFSET_640=72.7; \
    exec ros2 launch rebot_stereo_grasp hardware_camera.launch.py > /tmp/pipeline.log 2>&1"
  docker exec -d "$NAME" bash -lc "$ROS exec python3 /workspace/tools/grasp_servo/cam_web.py --hardware > /tmp/cam_web.log 2>&1"
  docker exec -d "$NAME" bash -lc "$ROS exec python3 /workspace/tools/grasp_servo/state_writer.py --model dm > /tmp/state_writer.log 2>&1"
  echo "Monitor: http://<host-ip>:8080/"
  echo "Read-only preview: bash tools/grasp_servo/run.sh hardware_pick.py"
  exit 0
fi

echo "== fused-depth grasp pipeline =="
docker exec -d "$NAME" bash -lc "$ROS export CALIB_V_OFFSET_640=72.7; \
  exec ros2 launch rebot_stereo_grasp pick_and_place.launch.py \
    dry_run:=false auto_enable:=true camera_frame:=camera_optical \
    depth_topic:=/stereo/depth camera_use_mono:=true camera_rate:=5.0 \
    motion_backend:=moveit moveit_velocity_scaling:=0.12 moveit_acceleration_scaling:=0.1 \
    camera_x:=-0.098817 camera_y:=0.036413 camera_z:=0.099021 \
    camera_roll:=-2.196666 camera_pitch:=-0.030227 camera_yaw:=-1.560548 \
    gripper_close_mode:=force gripper_max_effort:=1.0 \
    refine_at_pregrasp:=true pre_grasp_clearance:=0.08 finger_offset:=0.02 \
    lift_clearance:=0.06 move_duration:=8.0 approach_duration:=6.0 \
    lift_duration:=6.0 approach_tilt_deg:=80.0 > /tmp/pipeline.log 2>&1"
sleep 16

echo "== web panel + state writer =="
docker exec -d "$NAME" bash -lc "$ROS exec python3 /workspace/tools/grasp_servo/cam_web.py > /tmp/cam_web.log 2>&1"
docker exec -d "$NAME" bash -lc "$ROS exec python3 /workspace/tools/grasp_servo/state_writer.py --model dm > /tmp/state_writer.log 2>&1"
sleep 6

docker exec "$NAME" bash -lc 'grep "pub " /tmp/pipeline.log | tail -2' || true
echo
echo "web:  http://<host-ip>:8080/"
echo "next: python3 /workspace/tools/grasp_servo/servo_node.py status"
echo "then: pick -> trackonly -> approach_dist -> align_dist -> detect -> execute"
echo "see docs/grasp_servo_pipeline.md"
