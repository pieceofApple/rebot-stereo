#!/usr/bin/env bash
# Start the B601-DM ROS driver through the ESP32 MCU-serial bridge.
#
# Safety: the driver only *enables and holds* the current pose on startup;
# it does not home automatically.  This script first performs a read-only
# motor scan and prints the current joint angles, then asks for confirmation
# before enabling torque.  Keep the workspace clear during the first run.
set -euo pipefail
cd "$(dirname "$0")/.."

CHANNEL="${CHANNEL:-/dev/ttyACM0}"
MODEL="${MODEL:-dm}"
IMAGE="${IMAGE:-rebotarm-ros2:jazzy-vision}"
ASSUME_YES="${ASSUME_YES:-0}"
BAUD="${BAUD:-921600}"

if [ ! -e "$CHANNEL" ]; then
  echo "arm serial device not found: $CHANNEL" >&2
  echo "check the USB cable / power, then: ls -l /dev/ttyACM*" >&2
  exit 1
fi

# The B601-DM here enumerates as an Espressif USB-JTAG CDC device and uses
# the mcu-serial protocol (the upstream SDK defaults to dm-serial).
echo "== read-only motor scan =="
scan_log=$(mktemp)
trap 'rm -f "$scan_log"' EXIT
docker run --rm --device="$CHANNEL" "$IMAGE" bash -lc \
  "python3 -m motorbridge scan --vendor damiao --transport mcu-serial \
     --serial-port $CHANNEL --serial-baud $BAUD --model 4340P \
     --start-id 1 --end-id 7 --timeout-ms 300" | tee "$scan_log"
if grep -q "0 motor(s) found" "$scan_log" ||
   ! grep -q "motor(s) found" "$scan_log"; then
  echo "no motors replied; check power/cabling (driver not started)." >&2
  exit 2
fi

echo "== current pose (read-only, motors stay disabled) =="
docker run --rm --device="$CHANNEL" \
  -v "$PWD:/workspace" -w /workspace/ros2_ws \
  -e PYTHONPATH=/workspace/ros2_ws/arm_bootstrap \
  -e REBOT_ARM_MCU_SERIAL=1 \
  -e REBOT_ARM_CHANNEL="$CHANNEL" \
  -e PYTHONDONTWRITEBYTECODE=1 \
  "$IMAGE" python3 /workspace/scripts/read_arm_pose.py

if [ "$ASSUME_YES" != "1" ]; then
  echo
  read -r -p "Enable and hold this pose? [y/N] " answer
  case "$answer" in
    y|Y|yes|YES) ;;
    *) echo "aborted; motors were not enabled."; exit 3 ;;
  esac
fi

echo "== starting driver (Ctrl+C: safe home, then motors disable) =="
docker_args=(
  --device="$CHANNEL"
)
if [ -e /dev/video0 ]; then
  docker_args+=(--device=/dev/video0)
fi
docker_args+=(
  --network host
  -v "$PWD:/workspace" -w /workspace/ros2_ws
  -e PYTHONPATH=/workspace/ros2_ws/arm_bootstrap
  -e REBOT_ARM_MCU_SERIAL=1
  -e REBOT_ARM_CHANNEL="$CHANNEL"
  -e REBOT_STEREO_ROOT=/workspace
  -e PYTHONDONTWRITEBYTECODE=1
)
driver_cmd="
    source /opt/ros/jazzy/setup.bash
    source install/setup.bash
    exec ros2 launch rebotarm_bringup driver.launch.py \
      model:=$MODEL channel:=$CHANNEL cmd_arbitration:=reject
  "
name="${NAME:-rebot-arm-driver}"
if [ "${DETACH:-0}" = "1" ]; then
  docker run -d --rm --name "$name" "${docker_args[@]}" "$IMAGE" \
    bash -lc "$driver_cmd"
  echo "driver running detached: $name"
  echo "follow logs: docker logs -f $name"
else
  exec docker run --rm -it "${docker_args[@]}" "$IMAGE" bash -lc "$driver_cmd"
fi