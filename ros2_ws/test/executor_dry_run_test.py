#!/usr/bin/env python3
"""Dry-run executor test: same input as the smoke test, no arm servers.

    ros2 run rebot_stereo_grasp grasp_executor --ros-args -p dry_run:=true -p auto_detect:=false
    python3 test/executor_dry_run_test.py
"""
import math
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Float32, String
from std_srvs.srv import Trigger


def _quat(R):
    t = R[0, 0] + R[1, 1] + R[2, 2]
    s = math.sqrt(t + 1.0) * 2
    return ((R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s,
            (R[1, 0] - R[0, 1]) / s, 0.25 * s)


class DryRun(Node):
    def __init__(self):
        super().__init__("executor_dry_run_test")
        self.group = ReentrantCallbackGroup()
        self.pose_pub = self.create_publisher(
            PoseStamped, "/rebot_stereo_grasp/target_pose", 10)
        self.width_pub = self.create_publisher(
            Float32, "/rebot_stereo_grasp/width", 10)
        self.client = self.create_client(
            Trigger, "/rebot_stereo_grasp/execute", callback_group=self.group)
        self.events = []
        self.create_subscription(
            String,
            "/rebot_stereo_grasp/executor_events",
            lambda m: self.events.append(m.data), 50,
            callback_group=self.group)

    def publish(self):
        R = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        x, y, z, w = _quat(R)
        msg = PoseStamped()
        msg.header.frame_id = "base_link"
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = 0.3, 0.0, 0.2
        msg.pose.orientation.x = x
        msg.pose.orientation.y = y
        msg.pose.orientation.z = z
        msg.pose.orientation.w = w
        self.pose_pub.publish(msg)
        self.width_pub.publish(Float32(data=0.05))


def main():
    rclpy.init()
    node = DryRun()
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    stop = threading.Event()

    def spin():
        while not stop.is_set() and rclpy.ok():
            ex.spin_once(timeout_sec=0.1)

    spinner = threading.Thread(target=spin, daemon=True)
    spinner.start()

    def finish(code):
        stop.set()
        spinner.join(timeout=2.0)
        ex.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        return code

    deadline = time.monotonic() + 10.0
    while not node.client.wait_for_service(timeout_sec=0.2):
        if time.monotonic() > deadline:
            print("FAIL: execute service not available")
            return finish(1)
        node.publish()
    for _ in range(5):
        node.publish()
        time.sleep(0.1)

    fut = node.client.call_async(Trigger.Request())
    deadline = time.monotonic() + 30.0
    while not fut.done() and time.monotonic() < deadline:
        node.publish()
        time.sleep(0.05)
    res = fut.result() if fut.done() else None
    print("execute:", res.success if res else None, res.message if res else "timeout")
    for e in node.events:
        print(" ", e)
    ok = bool(res and res.success and any("DRY-RUN" in e for e in node.events))
    print("PASS" if ok else "FAILED")
    return finish(0 if ok else 1)


if __name__ == "__main__":
    raise SystemExit(main())