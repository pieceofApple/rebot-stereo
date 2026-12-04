#!/usr/bin/env python3
"""Print the current reBotArm joint pose without enabling the motors.

Run inside the ``rebotarm-ros2:jazzy`` container with the SDK workspace
mounted at ``/workspace``.  It only connects, requests feedback and then
disconnects (which disables the motors), so it cannot move the arm.
"""
import sys

import numpy as np

SDK = "/workspace/ros2_ws/third_party/reBotArm_control_py"
sys.path.insert(0, SDK)

from reBotArm_control_py.actuator import RebotArm  # noqa: E402


def main() -> int:
    arm = RebotArm(SDK + "/config/rebotarm_dm.yaml")
    arm.connect()
    try:
        pos, vel, torq = arm.get_state()
    finally:
        arm.disconnect()
    np.set_printoptions(precision=3, suppress=True)
    print("joints :", " ".join(arm.joint_names))
    print("pos deg:", " ".join("%7.2f" % v for v in np.degrees(pos)))
    print("vel    :", " ".join("%7.3f" % v for v in vel))
    print("torque :", " ".join("%7.3f" % v for v in torq))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())