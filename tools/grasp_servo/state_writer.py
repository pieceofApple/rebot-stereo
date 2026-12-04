"""Write the arm FK state (joints + end_link pose) to .handeye/state.json.

Used by the hand-eye calibration tooling.  Run inside the driver container:
    python3 /workspace/tools/grasp_servo/state_writer.py
"""
import json
import os
import time

import numpy as np
import pinocchio as pin
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState

SDK = "/workspace/ros2_ws/third_party/reBotArm_control_py"
URDF = SDK + "/urdf/DM/urdf/ReBot_Arm_DM.urdf"
OUT = "/workspace/.handeye/state.json"

model = pin.buildModelFromUrdf(URDF)
data = model.createData()
fid = model.getFrameId("end_link")


class StateWriter(Node):
    def __init__(self):
        super().__init__("handeye_state_writer")
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        self.q = None
        self.stamp = 0.0
        self.create_subscription(
            JointState, "/rebotarm/joint_states", self.on_js, qos_profile_sensor_data
        )
        self.create_timer(0.05, self.tick)

    def on_js(self, msg):
        if len(msg.position) < 6:
            return
        self.q = np.array(msg.position[:6], dtype=np.float64)
        self.stamp = time.time()

    def tick(self):
        if self.q is None:
            return
        qq = np.zeros(model.nq)
        qq[:6] = self.q
        pin.forwardKinematics(model, data, qq)
        pin.updateFramePlacements(model, data)
        M = data.oMf[fid]
        T = np.eye(4)
        T[:3, :3] = M.rotation
        T[:3, 3] = M.translation
        payload = {
            "stamp": self.stamp,
            "joints": [round(float(v), 6) for v in self.q],
            "T": [round(float(v), 8) for v in T[:3, :].reshape(-1)],
        }
        tmp = OUT + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp, OUT)


def main():
    rclpy.init()
    n = StateWriter()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()