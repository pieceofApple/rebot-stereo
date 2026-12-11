#!/usr/bin/env bash
set -euo pipefail

stage="${1:-}"
if [[ -z "$stage" ]]; then
  echo "usage: $0 --bbox X Y W H | prepare | pick --bbox X Y W H [options]" >&2
  exit 2
fi
shift
container="${RS_DRIVER_CONTAINER:-rebot-arm-driver}"
case "$stage" in
  --bbox)
    script="pick_selected.py"
    set -- --auto-start --bbox "$@"
    ;;
  prepare)
    script="prepare_target.py"
    ;;
  pick)
    script="pick_selected.py"
    ;;
  *)
    echo "unknown stage '$stage'; use prepare or pick" >&2
    exit 2
    ;;
esac
exec docker exec -e RS_JOINT3_VERIFY_MAX_C="${RS_JOINT3_VERIFY_MAX_C:-}" \
    -e FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-/workspace/tools/grasp_servo/fastdds_stereo_udp.xml}" \
    -w /workspace/tools/grasp_servo "$container" bash -c '
    set -e
    source /opt/ros/jazzy/setup.bash
    source /build/install/setup.bash
    exec flock -n -E 75 /tmp/rs_segmented_pick.lock python3 -u "strategies/rs_segmented_pick/$1" "${@:2}"
' _ "$script" "$@"
