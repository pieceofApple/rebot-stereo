#!/usr/bin/env python3
"""Full chain test: fake camera -> bridge (fake HGGD) -> executor (dry-run).

Start both nodes first:

    ros2 launch rebot_stereo_grasp pick_and_place.launch.py \
        dry_run:=true camera_frame:=camera_optical \
        hggd_script:=$PWD/test/fake_hggd.py hggd_python:=/usr/bin/python3

Then:

    python3 test/full_chain_test.py
"""
import math
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster


class FullChain(Node):
    def __init__(self):
        super().__init__("full_chain_test")
        self.group = ReentrantCallbackGroup()
        self.rgb_pub = self.create_publisher(Image, "/stereo/left/image_raw", 10)
        self.depth_pub = self.create_publisher(Image, "/stereo/depth", 10)
        self.info_pub = self.create_publisher(
            CameraInfo, "/stereo/left/camera_info", 10)
        self.events = []
        self.create_subscription(
            String, "/rebot_stereo_grasp/executor_events",
            lambda m: self.events.append(m.data), 100,
            callback_group=self.group)
        self.client = self.create_client(
            Trigger, "/rebot_stereo_grasp/execute", callback_group=self.group)
        self.tf = StaticTransformBroadcaster(self)
        msg = TransformStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.child_frame_id = "camera_optical"
        msg.transform.translation.x = 0.3
        msg.transform.translation.z = 0.4
        msg.transform.rotation.w = 1.0
        self.tf.sendTransform(msg)

    def publish(self):
        stamp = self.get_clock().now().to_msg()
        h, w = 48, 64
        rgb = Image()
        rgb.header.stamp = stamp
        rgb.header.frame_id = "camera_optical"
        rgb.height, rgb.width, rgb.encoding, rgb.step = h, w, "bgr8", w * 3
        rgb.data = np.zeros((h, w, 3), np.uint8).tobytes()
        self.rgb_pub.publish(rgb)
        depth = Image()
        depth.header.stamp = stamp
        depth.header.frame_id = "camera_optical"
        depth.height, depth.width = h, w
        depth.encoding, depth.step = "16UC1", w * 2
        depth.data = np.full((h, w), 500, np.uint16).tobytes()
        self.depth_pub.publish(depth)
        info = CameraInfo()
        info.header.stamp = stamp
        info.header.frame_id = "camera_optical"
        info.width, info.height = w, h
        info.k = [50.0, 0.0, 32.0, 0.0, 50.0, 24.0, 0.0, 0.0, 1.0]
        self.info_pub.publish(info)


def main():
    rclpy.init()
    node = FullChain()
    ex = MultiThreadedExecutor(num_threads=4)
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

    deadline = time.monotonic() + 15.0
    while not node.client.wait_for_service(timeout_sec=0.2):
        if time.monotonic() > deadline:
            print("FAIL: execute service not available")
            return finish(1)
        node.publish()

    for _ in range(20):
        node.publish()
        time.sleep(0.05)

    fut = node.client.call_async(Trigger.Request())
    deadline = time.monotonic() + 60.0
    while not fut.done() and time.monotonic() < deadline:
        node.publish()
        time.sleep(0.05)
    if not fut.done():
        print("FAIL: execute timed out")
        return finish(1)

    res = fut.result()
    # Drain the event topic: the service returns as soon as the sequence is
    # done, but the subscription callbacks still need a few spin cycles.
    for _ in range(20):
        node.publish()
        time.sleep(0.05)
    print("execute:", res.success, res.message)
    for e in node.events:
        print(" ", e)
    joined = "\n".join(node.events)
    ok = (
        res.success
        and "[EXEC][BEGIN]" in joined
        and "[EXEC][OPEN] DRY-RUN" in joined
        and "[EXEC][PRE_GRASP]" in joined
        and "[EXEC][APPROACH] DRY-RUN" in joined
        and "[EXEC][LIFT] DRY-RUN" in joined
        and "[EXEC][DONE]" in joined
    )
    print("PASS" if ok else "FAILED")
    return finish(0 if ok else 1)


if __name__ == "__main__":
    raise SystemExit(main())