#!/usr/bin/env python3
"""Executor smoke test with fake arm action servers (no hardware).

Run the real executor in another terminal/process:

    ros2 run rebot_stereo_grasp grasp_executor --ros-args \
        -p dry_run:=false -p auto_detect:=false \
        -p pre_grasp_clearance:=0.08 -p finger_offset:=0.02 \
        -p lift_clearance:=0.06 -p gripper_open_margin:=0.02

Then:

    python3 test/executor_smoke_test.py

It checks the exact order and targets of the MoveToPose / GripperCommand
goals, so it validates the whole DETECT -> OPEN -> PRE -> APPROACH -> CLOSE
-> LIFT chain without a robot.
"""
import math
import time

import numpy as np
import rclpy
from control_msgs.action import GripperCommand
from geometry_msgs.msg import PoseStamped
from rclpy.action import ActionServer
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Float32
from std_srvs.srv import Trigger

try:
    from rebotarm_msgs.action import MoveToPose
    from rebotarm_msgs.msg import JointMotorState
except ImportError as exc:  # pragma: no cover
    raise SystemExit("rebotarm_msgs is not built in this workspace: %s" % exc)


def _top_down_rotation():
    # end_link X = approach = world -Z, Y = closing = world +Y, Z = world +X
    return np.array([[0.0, 0.0, 1.0],
                     [0.0, 1.0, 0.0],
                     [-1.0, 0.0, 0.0]])


def _quat_from_matrix(R):
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        w, x = 0.25 * s, (R[2, 1] - R[1, 2]) / s
        y, z = (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x = (R[2, 1] - R[1, 2]) / s, 0.25 * s
        y, z = (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    else:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s
        y, z = 0.25 * s, (R[1, 2] + R[2, 1]) / s
    return x, y, z, w


class FakeArm(Node):
    def __init__(self):
        super().__init__("fake_arm")
        self.group = ReentrantCallbackGroup()
        self.moves = []
        self.grippers = []
        self.move_server = ActionServer(
            self, MoveToPose, "/rebotarm/move_to_pose",
            execute_callback=self.on_move, callback_group=self.group,
        )
        self.gripper_server = ActionServer(
            self, GripperCommand, "/rebotarm/gripper/command",
            execute_callback=self.on_gripper, callback_group=self.group,
        )
        self.pose_pub = self.create_publisher(
            PoseStamped, "/rebot_stereo_grasp/target_pose", 10
        )
        self.width_pub = self.create_publisher(
            Float32, "/rebot_stereo_grasp/width", 10
        )
        self.execute_client = self.create_client(
            Trigger, "/rebot_stereo_grasp/execute", callback_group=self.group
        )
        self.gripper_state_pub = self.create_publisher(
            JointMotorState, "/rebotarm/gripper/state", 10
        )
        self._gripper_pos = -5.0
        self._gripper_torque = 0.0
        self.create_timer(0.05, self._publish_state,
                          callback_group=self.group)
        self.publish_grasp()

    def _publish_state(self):
        msg = JointMotorState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.joint_name = "gripper"
        msg.position = float(self._gripper_pos)
        msg.velocity = 0.0
        msg.torque = float(self._gripper_torque)
        msg.status_code = 0
        self.gripper_state_pub.publish(msg)

    def publish_grasp(self):
        R = _top_down_rotation()
        x, y, z, w = _quat_from_matrix(R)
        msg = PoseStamped()
        msg.header.frame_id = "base_link"
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x = 0.30
        msg.pose.position.y = 0.0
        msg.pose.position.z = 0.20
        msg.pose.orientation.x = x
        msg.pose.orientation.y = y
        msg.pose.orientation.z = z
        msg.pose.orientation.w = w
        self.pose_pub.publish(msg)
        self.width_pub.publish(Float32(data=0.05))

    def on_move(self, goal_handle):
        import time as _t
        p = goal_handle.request.target_pose.position
        self.moves.append((p.x, p.y, p.z, goal_handle.request.duration))
        self.get_logger().info(
            "[FAKE-ARM] move #%d -> (%.3f, %.3f, %.3f) %.1fs"
            % (len(self.moves), p.x, p.y, p.z, goal_handle.request.duration)
        )
        _t.sleep(0.2)
        goal_handle.succeed()
        result = MoveToPose.Result()
        result.success = True
        result.message = "fake move done"
        result.final_pose = goal_handle.request.target_pose
        return result

    def on_gripper(self, goal_handle):
        import time as _t
        cmd = goal_handle.request.command
        self.grippers.append((cmd.position, cmd.max_effort))
        # Simulate: opening reaches the target, closing stalls on the object.
        closing = cmd.position > -1.0
        _t.sleep(0.2)
        goal_handle.succeed()
        result = GripperCommand.Result()
        result.position = -1.15 if closing else cmd.position
        result.effort = 0.75 if closing else 0.05
        result.stalled = closing
        result.reached_goal = not closing
        self._gripper_pos = result.position
        self._gripper_torque = result.effort
        self.get_logger().info(
            "[FAKE-ARM] gripper #%d pos=%.3f effort=%.2f stalled=%s"
            % (len(self.grippers), cmd.position, cmd.max_effort, closing)
        )
        return result


def main():
    rclpy.init()
    node = FakeArm()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    import threading
    stop = threading.Event()

    def spin():
        while not stop.is_set() and rclpy.ok():
            executor.spin_once(timeout_sec=0.1)

    spinner = threading.Thread(target=spin, daemon=True)
    spinner.start()

    def finish(code):
        stop.set()
        spinner.join(timeout=2.0)
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        return code

    deadline = time.monotonic() + 10.0
    while not node.execute_client.wait_for_service(timeout_sec=0.2):
        if time.monotonic() > deadline:
            print("FAIL: /rebot_stereo_grasp/execute not available")
            return finish(1)
        node.publish_grasp()

    for _ in range(5):
        node.publish_grasp()
        time.sleep(0.1)

    future = node.execute_client.call_async(Trigger.Request())
    deadline = time.monotonic() + 60.0
    while not future.done() and time.monotonic() < deadline:
        node.publish_grasp()
        time.sleep(0.05)
    if not future.done():
        print("FAIL: execute timed out")
        return finish(1)

    result = future.result()
    print("\n=== RESULT ===")
    print("execute:", result.success, result.message)
    for i, (x, y, z, d) in enumerate(node.moves, 1):
        print("move %d: (%.4f, %.4f, %.4f) %.2fs" % (i, x, y, z, d))
    for i, (p, e) in enumerate(node.grippers, 1):
        print("gripper %d: pos=%.4f effort=%.3f" % (i, p, e))

    ok = True
    if not result.success:
        print("FAIL: service reported failure")
        ok = False
    if len(node.moves) != 3:
        print("FAIL: expected 3 moves, got %d" % len(node.moves))
        ok = False
    else:
        expect_z = [0.26, 0.18, 0.24]
        labels = ["PRE_GRASP", "APPROACH", "LIFT"]
        for label, (x, y, z, _), ez in zip(labels, node.moves, expect_z):
            if abs(x - 0.30) > 1e-6 or abs(y) > 1e-6 or abs(z - ez) > 1e-6:
                print("FAIL: %s expected (0.30, 0, %.2f), got (%.3f, %.3f, %.3f)"
                      % (label, ez, x, y, z))
                ok = False
    if len(node.grippers) != 2:
        print("FAIL: expected 2 gripper commands, got %d" % len(node.grippers))
        ok = False
    else:
        expect_open = -5.0 * (0.07 / 0.09)
        if abs(node.grippers[0][0] - expect_open) > 1e-4:
            print("FAIL: open expected %.4f, got %.4f"
                  % (expect_open, node.grippers[0][0]))
            ok = False
        if abs(node.grippers[1][0] - 0.0) > 1e-9:
            print("FAIL: close expected 0.0, got %.4f" % node.grippers[1][0])
            ok = False

    print("PASS" if ok else "FAILED")
    return finish(0 if ok else 1)


if __name__ == "__main__":
    raise SystemExit(main())