#!/usr/bin/env bash
# Scan motor IDs on the arm bus.
#
# IMPORTANT: the scan needs exclusive access to the serial port. While the
# driver is running it holds /dev/ttyACM0, so motorbridge fails with
#   "open mcu-serial port /dev/ttyACM0 failed: Device or resource busy"
# (the CLI then prints a misleading "controller has no motor" error).
# This script stops the driver, scans in a one-off container, then restarts.
#
# Usage:
#   bash tools/grasp_servo/scan_motors.sh
#   ASSUME_YES=1 bash tools/grasp_servo/scan_motors.sh
#   RESTART=0 bash tools/grasp_servo/scan_motors.sh          # stay stopped
#
# Env:
#   IMAGE, NAME, ARM_DEV, START_ID, END_ID, MODEL, BAUD, TIMEOUT_MS
set -euo pipefail
cd "$(dirname "$0")/../.."

IMAGE="${IMAGE:-rebotarm-ros2:jazzy-vision}"
NAME="${NAME:-rebot-arm-driver}"
ARM_DEV="${ARM_DEV:-}"
ASSUME_YES="${ASSUME_YES:-0}"
RESTART="${RESTART:-1}"
START_ID="${START_ID:-1}"
END_ID="${END_ID:-7}"
MODEL="${MODEL:-4340P}"
BAUD="${BAUD:-921600}"
TIMEOUT_MS="${TIMEOUT_MS:-300}"

if [ -z "$ARM_DEV" ]; then
  for d in /dev/ttyACM1 /dev/ttyACM0; do
    [ -e "$d" ] && ARM_DEV="$d" && break
  done
fi
if [ -z "$ARM_DEV" ]; then
  echo "no /dev/ttyACM* found; check USB/power" >&2
  exit 1
fi

echo "arm device : $ARM_DEV"
echo "id range   : $START_ID..$END_ID   model=$MODEL baud=$BAUD"
echo
echo "The driver must be stopped (it currently owns the serial port)."
echo "This will: safe_home -> disable -> stop container -> scan -> restart."

if [ "$ASSUME_YES" != "1" ]; then
  read -r -p "Continue? [y/N] " answer
  case "$answer" in
    y|Y|yes|YES) ;;
    *) echo "aborted"; exit 3 ;;
  esac
fi

if docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
  echo
  echo "== safe stop =="
  bash tools/grasp_servo/stop_session.sh || true
  echo "== stop container =="
  docker stop -t 20 "$NAME" >/dev/null 2>&1 || true
fi

echo
echo "== scan =="
docker run --rm --network host \
  --device="$ARM_DEV:$ARM_DEV" \
  "$IMAGE" \
  python3 -m motorbridge scan --vendor damiao --transport mcu-serial \
    --serial-port "$ARM_DEV" --serial-baud "$BAUD" --model "$MODEL" \
    --start-id "$START_ID" --end-id "$END_ID" --timeout-ms "$TIMEOUT_MS"

if [ "$RESTART" = "1" ]; then
  echo
  echo "== restart session =="
  ARM_DEV="$ARM_DEV" bash tools/grasp_servo/start_session.sh
else
  echo
  echo "driver left stopped; run start_session.sh when ready"
fi
