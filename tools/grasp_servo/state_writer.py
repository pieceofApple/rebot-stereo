"""Write the arm FK state (joints and tool frame pose) to .handeye/state.json.

Used by the hand-eye calibration tooling.  Run inside the driver container:
    python3 /workspace/tools/grasp_servo/state_writer.py
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import pinocchio as pin
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState

SDK = Path(__file__).resolve().parents[2] / "ros2_ws/third_party/reBotArm_control_py"
OUT = "/workspace/.handeye/state.json"
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))


class StateWriter(Node):
    def __init__(self, arm_model, arm_namespace="rebotarm"):
        super().__init__("handeye_state_writer")
        variant = arm_model.upper()
        urdf = SDK / "urdf" / variant / "urdf" / f"ReBot_Arm_{variant}.urdf"
        self.model = pin.buildModelFromUrdf(str(urdf))
        self.data = self.model.createData()
        self.frame = "gripper_end" if arm_model == "rs" else "end_link"
        self.frame_id = self.model.getFrameId(self.frame)
        self.arm_indices = [self.model.joints[self.model.getJointId(name)].idx_q for name in ARM_JOINTS]
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        self.q = None
        self.stamp = 0.0
        self.create_subscription(
            JointState, f"/{arm_namespace.strip('/')}/joint_states",
            self.on_js, qos_profile_sensor_data
        )
        self.create_timer(0.05, self.tick)

    def on_js(self, msg):
        positions = dict(zip(msg.name, msg.position))
        if not all(name in positions for name in ARM_JOINTS):
            return
        self.q = np.array([positions[name] for name in ARM_JOINTS], dtype=np.float64)
        self.stamp = time.time()

    def tick(self):
        if self.q is None:
            return
        qq = pin.neutral(self.model)
        qq[self.arm_indices] = self.q
        pin.forwardKinematics(self.model, self.data, qq)
        pin.updateFramePlacements(self.model, self.data)
        M = self.data.oMf[self.frame_id]
        T = np.eye(4)
        T[:3, :3] = M.rotation
        T[:3, 3] = M.translation
        payload = {
            "stamp": self.stamp,
            "frame": self.frame,
            "joints": [round(float(v), 6) for v in self.q],
            "T": [round(float(v), 8) for v in T[:3, :].reshape(-1)],
        }
        tmp = OUT + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp, OUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("rs", "dm"), default="dm")
    parser.add_argument("--arm-namespace", default="rebotarm")
    args = parser.parse_args()
    rclpy.init()
    n = StateWriter(args.model, args.arm_namespace)
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
