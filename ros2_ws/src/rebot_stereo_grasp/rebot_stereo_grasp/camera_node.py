"""Stereo camera node: publishes rectified left RGB, metric depth, CameraInfo.

Reuses the rebot-stereo host pipeline (``depth/camera_config.py`` and
``depth/mono_fusion.py``) so the ROS grasp bridge sees exactly the same
rectified image / fused depth as the web UI.

Topics (defaults):
  /stereo/left/image_raw   sensor_msgs/Image    bgr8, rectified left eye
  /stereo/depth            sensor_msgs/Image    32FC1, metres, 0 = invalid
  /stereo/left/camera_info sensor_msgs/CameraInfo (rectified P1)
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from std_srvs.srv import Trigger


def _find_repo_root() -> Path:
    env = os.environ.get("REBOT_STEREO_ROOT")
    if env:
        root = Path(env).expanduser().resolve()
        if (root / "depth" / "camera_config.py").exists():
            return root
    for parent in Path(__file__).resolve().parents:
        if (parent / "depth" / "camera_config.py").exists():
            return parent
    raise RuntimeError(
        "cannot find rebot-stereo root (depth/camera_config.py); set REBOT_STEREO_ROOT"
    )


class StereoCamera(Node):
    def __init__(self) -> None:
        super().__init__("stereo_camera")
        self.declare_parameter("work_width", 960)
        self.declare_parameter("rate", 5.0)  # Maximum depth rate. Zero enables on-demand depth.
        self.declare_parameter("rgb_rate", 20.0)
        self.declare_parameter("camera_index", 0)
        self.declare_parameter("capture_width", 3840)
        self.declare_parameter("capture_height", 1080)
        self.declare_parameter("stereo_min_depth_mm", 150.0)
        self.declare_parameter("depth_floor_mm", 0.0)
        self.declare_parameter("use_mono", True)
        self.declare_parameter("model_path", "")
        self.declare_parameter("rgb_topic", "/stereo/left/image_raw")
        self.declare_parameter("depth_topic", "/stereo/depth")
        self.declare_parameter("camera_info_topic", "/stereo/left/camera_info")
        self.declare_parameter("right_topic", "/stereo/right/image_raw")
        self.declare_parameter("right_info_topic", "/stereo/right/camera_info")
        self.declare_parameter("stereo_depth_topic", "/stereo/depth_stereo")
        self.declare_parameter("frame_id", "camera_optical")
        self.declare_parameter("depth_mode", "fused")
        self.declare_parameter("reliable_stream", False)

        root = _find_repo_root()
        sys.path.insert(0, str(root / "depth"))
        import camera_config as cc  # noqa: E402
        from mono_fusion import (  # noqa: E402
            MonoDepth, build_disparity, process_rectified_pair, split_frame,
        )

        self._cc = cc
        self._process_pair = process_rectified_pair
        cv2.setNumThreads(2)
        self._split_frame = split_frame
        self._build_disparity = build_disparity

        work_w = int(self._p("work_width"))
        work_h = int(round(work_w * 1080 / 1920.0))
        self._w, self._h = work_w, work_h
        self._rect = cc.build_rectification(work_w, work_h)
        self.get_logger().info(
            "work=%dx%d fx=%.1f baseline=%.1fmm"
            % (work_w, work_h, self._rect["focal_px"], self._rect["baseline_mm"])
        )

        self._mono = None
        if bool(self._p("use_mono")):
            model = str(self._p("model_path") or (root / "depth" / "models"
                                                  / "depth_anything_v2_small.onnx"))
            try:
                self._mono = MonoDepth(model)
                self.get_logger().info("mono prior: %s" % model)
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warn("mono prior disabled: %s" % exc)

        qos = QoSProfile(
            depth=5 if self._p("reliable_stream") else 1,
            history=HistoryPolicy.KEEP_LAST,
            reliability=(ReliabilityPolicy.RELIABLE if self._p("reliable_stream")
                         else ReliabilityPolicy.BEST_EFFORT),
        )
        self._rgb_pub = self.create_publisher(Image, self._p("rgb_topic"), qos)
        self._depth_pub = self.create_publisher(Image, self._p("depth_topic"), qos)
        self._info_pub = self.create_publisher(
            CameraInfo, self._p("camera_info_topic"), qos
        )
        self._right_pub = self.create_publisher(
            Image, self._p("right_topic"), qos
        )
        self._right_info_pub = self.create_publisher(
            CameraInfo, self._p("right_info_topic"), qos
        )
        self._sdepth_pub = self.create_publisher(
            Image, self._p("stereo_depth_topic"), qos
        )

        cap = cv2.VideoCapture(int(self._p("camera_index")), cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError("cannot open /dev/video%d" % int(self._p("camera_index")))
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self._p("capture_width")))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self._p("capture_height")))
        self._rgb_rate = max(0.5, float(self._p("rgb_rate")))
        cap.set(cv2.CAP_PROP_FPS, round(self._rgb_rate))
        # Keep one buffer queued while the previous frame is being read.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        self.cap = cap
        self.get_logger().info(
            "capture %dx%d @%.0f"
            % (cap.get(cv2.CAP_PROP_FRAME_WIDTH),
               cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
               cap.get(cv2.CAP_PROP_FPS))
        )

        self._depth_interval = 1.0 / float(self._p("rate")) if self._p("rate") > 0 else float("inf")
        self._depth_ready = threading.Condition()
        self._latest_pair = None
        self._request_pending = False
        self._request_anchor = None
        self._stopping = False
        self._rgb_count = 0
        self._rgb_started = time.monotonic()
        self._depth_worker = threading.Thread(target=self._run_depth, name="stereo-depth")
        self._depth_worker.start()
        depth_namespace = str(self._p("depth_topic")).rpartition("/")[0]
        self.create_service(Trigger, f"{depth_namespace}/request_depth", self._request_depth)
        self._rgb_worker = threading.Thread(target=self._run_rgb, name="stereo-rgb")
        self._rgb_worker.start()

    def _p(self, name: str):
        return self.get_parameter(name).value

    def _image(self, stamp, array, encoding):
        msg = Image()
        msg.header.stamp = stamp
        msg.header.frame_id = str(self._p("frame_id"))
        msg.height, msg.width = array.shape[:2]
        msg.encoding = encoding
        msg.is_bigendian = 0
        msg.step = array.strides[0]
        msg.data = array.tobytes()
        return msg

    def _camera_info(self, header, frame, projection):
        msg = CameraInfo()
        msg.header = header
        msg.height, msg.width = frame.shape[:2]
        msg.distortion_model = "plumb_bob"
        msg.d = [0.0] * 5
        msg.k = projection[:, :3].ravel().tolist()
        msg.p = projection.ravel().tolist()
        return msg

    def _run_rgb(self):
        while not self._stopping and rclpy.ok():
            self._capture_rgb()

    def _capture_rgb(self):
        ok, frame = self.cap.read()
        if self._stopping or not rclpy.ok():
            return
        if not ok or frame is None:
            self.get_logger().warn("camera read failed", throttle_duration_sec=2.0)
            time.sleep(0.02)
            return
        stamp = self.get_clock().now().to_msg()
        left0, right0 = self._split_frame(frame)
        left = cv2.resize(left0, (self._w, self._h), interpolation=cv2.INTER_AREA)
        right = cv2.resize(right0, (self._w, self._h), interpolation=cv2.INTER_AREA)
        left = cv2.remap(left, self._rect["left_map1"], self._rect["left_map2"], cv2.INTER_LINEAR)
        right = cv2.remap(right, self._rect["right_map1"], self._rect["right_map2"], cv2.INTER_LINEAR)
        left_msg = self._image(stamp, left, "bgr8")
        right_msg = self._image(stamp, right, "bgr8")
        self._rgb_pub.publish(left_msg)
        self._right_pub.publish(right_msg)
        self._info_pub.publish(self._camera_info(left_msg.header, left, self._rect["P1"]))
        right_projection = self._rect["P2"].copy()
        right_projection[:, 3] *= 0.001  # Rectification uses a baseline in mm.
        self._right_info_pub.publish(self._camera_info(right_msg.header, right, right_projection))
        with self._depth_ready:
            rate = float(self._p("rate"))
            self._depth_interval = 1.0 / rate if rate > 0 else float("inf")
            self._latest_pair = (stamp, left, right)
            self._depth_ready.notify()
        self._rgb_count += 1
        now = time.monotonic()
        if now - self._rgb_started >= 5.0:
            self.get_logger().info(f"Published RGB pairs at {self._rgb_count / (now - self._rgb_started):.1f} Hz")
            self._rgb_count = 0
            self._rgb_started = now

    def _request_depth(self, _request, response):
        with self._depth_ready:
            self._request_pending = True
            self._request_anchor = self._latest_pair
            self._depth_ready.notify()
        response.success = True
        response.message = "Depth requested; results carry the original RGB stamp"
        return response

    def _run_depth(self):
        previous_pair = None
        started = None
        while True:
            with self._depth_ready:
                self._depth_ready.wait_for(lambda: self._stopping or (
                    self._latest_pair is not None and self._latest_pair is not previous_pair
                    and ((self._request_pending and self._latest_pair is not self._request_anchor)
                         or (np.isfinite(self._depth_interval)
                         and (started is None or time.monotonic() - started >= self._depth_interval)))))
                if self._stopping:
                    return
                previous_pair = self._latest_pair
                if previous_pair is not self._request_anchor:
                    self._request_pending = False
            started = time.monotonic()
            try:
                self._publish_depth(*previous_pair)
            except Exception as exc:
                self.get_logger().error(f"depth pipeline failed: {exc}", throttle_duration_sec=2.0)

    def _publish_depth(self, stamp, left, right):
        minimum = float(self._p("stereo_min_depth_mm"))
        if self._mono is not None:
            result = self._process_pair(left, right, self._mono, self._rect,
                                        min_depth_mm=minimum, fit_mode="monotone")
            mode = str(self._p("depth_mode")).lower()
            disparity = result["d_fused"] if mode == "fused" else result["d_refined"]
            stereo = result["d_stereo"]
        else:
            count = max(16, min(256, self._cc.disparities_for_min_depth(self._rect["focal_px"], minimum)))
            disparity = stereo = self._build_disparity(left, right, count)
        for values, publisher in ((disparity, self._depth_pub), (stereo, self._sdepth_pub)):
            depth = np.zeros(values.shape, dtype=np.float32)
            valid = values > 0.1
            depth[valid] = self._rect["focal_px"] * self._rect["baseline_mm"] / (1000.0 * values[valid])
            depth[depth < float(self._p("depth_floor_mm")) / 1000.0] = 0.0
            publisher.publish(self._image(stamp, depth, "32FC1"))

    def close(self):
        with self._depth_ready:
            self._stopping = True
            self._depth_ready.notify()
        self._rgb_worker.join()
        self._depth_worker.join()
        self.cap.release()


def main() -> None:
    rclpy.init()
    node = StereoCamera()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.close()
        except Exception:  # noqa: BLE001
            pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
