#!/usr/bin/env python3
"""Smoke test for rebot_stereo_grasp without torch / a real camera.

Publishes a tiny RGB + depth + CameraInfo, a static base_link -> camera TF,
calls /rebot_stereo_grasp/detect, and checks the published base_link pose.

Run inside the ROS 2 Jazzy container after:
    colcon build --base-paths src third_party/reBotArmController_ROS2/src
    source install/setup.bash
    ros2 run rebot_stereo_grasp grasp_bridge \
        --ros-args -p hggd_script:=/workspace/ros2_ws/test/fake_hggd.py \
                   -p hggd_python:=/usr/bin/python3
Then:
    python3 test/smoke_test.py
"""
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster


class SmokeTest(Node):
    def __init__(self) -> None:
        super().__init__("grasp_bridge_smoke_test")
        self.poses = []
        self.rgb_pub = self.create_publisher(Image, "/stereo/left/image_raw", 10)
        self.depth_pub = self.create_publisher(Image, "/stereo/depth", 10)
        self.info_pub = self.create_publisher(
            CameraInfo, "/stereo/left/camera_info", 10
        )
        self.create_subscription(
            PoseStamped,
            "/rebot_stereo_grasp/target_pose",
            lambda msg: self.poses.append(msg),
            10,
        )
        self.client = self.create_client(
            Trigger, "/rebot_stereo_grasp/detect"
        )
        self.tf = StaticTransformBroadcaster(self)
        self._publish_tf()

    def _publish_tf(self) -> None:
        msg = TransformStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.child_frame_id = "camera_optical"
        msg.transform.translation.x = 0.3
        msg.transform.translation.y = 0.0
        msg.transform.translation.z = 0.4
        msg.transform.rotation.w = 1.0
        self.tf.sendTransform(msg)

    def _publish_images(self) -> None:
        stamp = self.get_clock().now().to_msg()
        h, w = 48, 64
        rgb = Image()
        rgb.header.stamp = stamp
        rgb.header.frame_id = "camera_optical"
        rgb.height, rgb.width = h, w
        rgb.encoding = "bgr8"
        rgb.step = w * 3
        rgb.data = np.zeros((h, w, 3), np.uint8).tobytes()
        self.rgb_pub.publish(rgb)

        depth = Image()
        depth.header.stamp = stamp
        depth.header.frame_id = "camera_optical"
        depth.height, depth.width = h, w
        depth.encoding = "16UC1"
        depth.step = w * 2
        depth.data = np.full((h, w), 500, np.uint16).tobytes()
        self.depth_pub.publish(depth)

        info = CameraInfo()
        info.header.stamp = stamp
        info.header.frame_id = "camera_optical"
        info.width, info.height = w, h
        info.k = [50.0, 0.0, 32.0, 0.0, 50.0, 24.0, 0.0, 0.0, 1.0]
        self.info_pub.publish(info)

    def run(self) -> bool:
        if not self.client.wait_for_service(timeout_sec=10.0):
            print("FAIL: /rebot_stereo_grasp/detect not available")
            return False

        # Let the bridge receive frames and TF.
        for _ in range(20):
            self._publish_images()
            rclpy.spin_once(self, timeout_sec=0.1)

        future = self.client.call_async(Trigger.Request())
        deadline = time.monotonic() + 30.0
        while not future.done() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
        if not future.done():
            print("FAIL: detect service timed out")
            return False
        result = future.result()
        print("service:", result.success, result.message)
        if not result.success:
            return False

        # The fake grasp is at camera (0, 0, 0.5); TF puts the camera at
        # base (0.3, 0, 0.4), so the base position must be (0.3, 0, 0.9).
        expected = (0.3, 0.0, 0.9)
        for _ in range(20):
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.poses:
                break
        if not self.poses:
            print("FAIL: no target_pose received")
            return False
        p = self.poses[-1].pose.position
        err = math.sqrt(
            (p.x - expected[0]) ** 2
            + (p.y - expected[1]) ** 2
            + (p.z - expected[2]) ** 2
        )
        print("base pose: %.3f %.3f %.3f (err %.3f m)" % (p.x, p.y, p.z, err))
        if err > 1e-3:
            print("FAIL: pose is not in base_link")
            return False
        print("PASS")
        return True


def main() -> None:
    rclpy.init()
    node = SmokeTest()
    ok = node.run()
    node.destroy_node()
    rclpy.shutdown()
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()