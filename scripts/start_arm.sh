#!/usr/bin/env bash
# Start the B601-RS ROS driver over SocketCAN. MODEL=dm selects MCU-serial.
#
# The driver enables the arm on startup. For DM, first scan and read the
# current pose through the serial bridge.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-rs}"
IMAGE="${IMAGE:-rebotarm-ros2:jazzy-vision}"
ASSUME_YES="${ASSUME_YES:-0}"
BAUD="${BAUD:-921600}"
name="${NAME:-rebot-arm-driver}"

case "$MODEL" in
  rs)
    CHANNEL="${CHANNEL:-can0}"
    if [[ ! -e "/sys/class/net/$CHANNEL" ]]; then
      echo "RS CAN interface not found: $CHANNEL" >&2
      exit 1
    fi
    if [[ "$ASSUME_YES" != 1 ]]; then
      read -r -p "Start the RS driver and enable torque on $CHANNEL? [y/N] " answer
      case "$answer" in
        y|Y|yes|YES) ;;
        *) echo "aborted; driver was not started." >&2; exit 3 ;;
      esac
    fi
    run_args=(--rm --name "$name" --network host
      -v "$PWD:/workspace" -w /workspace/ros2_ws
      -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}" -e PYTHONDONTWRITEBYTECODE=1)
    if [[ "${DETACH:-0}" == 1 ]]; then
      run_args+=(-d)
    else
      run_args+=(-it)
    fi
    exec docker run "${run_args[@]}" "$IMAGE" bash -c '
      set -e
      source /opt/ros/jazzy/setup.bash
      source install/setup.bash
      exec ros2 launch rebotarm_bringup driver.launch.py \
        model:=rs "channel:=$1" cmd_arbitration:=reject
    ' bash "$CHANNEL"
    ;;
  dm) CHANNEL="${CHANNEL:-/dev/ttyACM0}" ;;
  *) echo "MODEL must be rs or dm" >&2; exit 2 ;;
esac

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
if [ "${DETACH:-0}" = "1" ]; then
  docker run -d --rm --name "$name" "${docker_args[@]}" "$IMAGE" \
    bash -lc "$driver_cmd"
  echo "driver running detached: $name"
  echo "follow logs: docker logs -f $name"
else
  exec docker run --rm -it "${docker_args[@]}" "$IMAGE" bash -lc "$driver_cmd"
fi
