"""Read-only native MuJoCo viewer for the simulation's ROS 2 state stream."""
import argparse
import os
from pathlib import Path
import time

os.environ["MUJOCO_GL"] = "glfw"
if os.environ.get("DISPLAY"):
    os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")

import glfw
import mujoco
import mujoco.viewer
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

from mujoco_gemini import GEMINI_VISUAL_GROUP


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="scene.mjb produced by mujoco_approach.py --gui")
    view = parser.add_mutually_exclusive_group()
    view.add_argument("--focus-wrist", action="store_true", help="Open a close-up tracked view of the B601 wrist")
    view.add_argument("--focus-bench", action="store_true", help="Open a closer view of the workbench objects")
    args = parser.parse_args()
    rclpy.init()
    node = Node("b601_native_viewer")
    model = mujoco.MjModel.from_binary_path(str(args.model))
    data = mujoco.MjData(model)
    state = None

    def receive(message):
        nonlocal state
        if len(message.data) == 1 + model.nq + model.nv:
            state = np.asarray(message.data)

    node.create_subscription(Float64MultiArray, "/mujoco/state", receive, 10)
    if os.environ.get("DISPLAY") and hasattr(glfw, "PLATFORM_X11"):
        glfw.init_hint(glfw.PLATFORM, glfw.PLATFORM_X11)
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                viewer.cam.lookat[:] = [0.34, 0.02, 0.09]
                viewer.cam.distance = 1.24
                viewer.cam.azimuth = 145
                viewer.cam.elevation = -26
                if args.focus_wrist:
                    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                    viewer.cam.trackbodyid = model.body("end_link").id
                    viewer.cam.distance = 0.48
                if args.focus_bench:
                    viewer.cam.lookat[:] = model.geom("worktop").pos + [0., 0., 0.06]
                    viewer.cam.distance = 0.88
                    viewer.cam.azimuth = 120
                    viewer.cam.elevation = -39
                viewer.opt.geomgroup[3] = 0
                viewer.opt.geomgroup[GEMINI_VISUAL_GROUP] = 1
            while viewer.is_running() and rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.015)
                if state is not None:
                    with viewer.lock():
                        data.time = state[0]
                        data.qpos[:] = state[1:1 + model.nq]
                        data.qvel[:] = state[1 + model.nq:]
                        mujoco.mj_forward(model, data)
                    viewer.sync()
                time.sleep(0.01)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
