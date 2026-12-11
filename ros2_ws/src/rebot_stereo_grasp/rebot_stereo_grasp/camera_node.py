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
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image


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
        self.declare_parameter("rate", 5.0)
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
            MonoDepth, build_disparity, process_pair, split_frame,
        )

        self._cc = cc
        self._process_pair = process_pair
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
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap = cap
        self.get_logger().info(
            "capture %dx%d @%.0f"
            % (cap.get(cv2.CAP_PROP_FRAME_WIDTH),
               cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
               cap.get(cv2.CAP_PROP_FPS))
        )

        self._frames = 0
        self._t_last = time.time()
        self._fps = 0.0
        rate = max(0.5, float(self._p("rate")))
        self.create_timer(1.0 / rate, self._tick)

    # ------------------------------------------------------------------
    def _p(self, name: str):
        return self.get_parameter(name).value

    def _stamp(self):
        return self.get_clock().now().to_msg()

    def _publish(self, stamp, rgb, depth_m, info_k) -> None:
        msg = Image()
        msg.header.stamp = stamp
        msg.header.frame_id = str(self._p("frame_id"))
        msg.height, msg.width = rgb.shape[:2]
        msg.encoding = "bgr8"
        msg.is_bigendian = 0
        msg.step = msg.width * 3
        msg.data = rgb.tobytes()
        self._rgb_pub.publish(msg)

        dmsg = Image()
        dmsg.header = msg.header
        dmsg.height, dmsg.width = depth_m.shape[:2]
        dmsg.encoding = "32fc1"
        dmsg.is_bigendian = 0
        dmsg.step = dmsg.width * 4
        dmsg.data = depth_m.astype(np.float32).tobytes()
        self._depth_pub.publish(dmsg)

        info = CameraInfo()
        info.header = msg.header
        info.width, info.height = dmsg.width, dmsg.height
        info.distortion_model = "plumb_bob"
        info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        info.k = [float(v) for v in np.asarray(info_k, dtype=np.float64).reshape(-1)]
        p = np.zeros((3, 4), dtype=np.float64)
        p[:3, :3] = np.asarray(info_k, dtype=np.float64)
        info.p = [float(v) for v in p.reshape(-1)]
        self._info_pub.publish(info)

    def _publish_extra(self, stamp, right, d_stereo) -> None:
        """Right (rectified) image + stereo-only depth + right camera info."""
        msg = Image()
        msg.header.stamp = stamp
        msg.header.frame_id = str(self._p("frame_id"))
        msg.height, msg.width = right.shape[:2]
        msg.encoding = "bgr8"
        msg.is_bigendian = 0
        msg.step = msg.width * 3
        msg.data = right.tobytes()
        self._right_pub.publish(msg)

        ds = np.zeros(d_stereo.shape, dtype=np.float32)
        valid = d_stereo > 0.1
        ds[valid] = (
            self._rect["focal_px"] * self._rect["baseline_mm"] / d_stereo[valid]
        ) / 1000.0
        ds[ds < float(self._p("depth_floor_mm")) / 1000.0] = 0
        dmsg = Image()
        dmsg.header = msg.header
        dmsg.height, dmsg.width = ds.shape[:2]
        dmsg.encoding = "32fc1"
        dmsg.is_bigendian = 0
        dmsg.step = dmsg.width * 4
        dmsg.data = ds.tobytes()
        self._sdepth_pub.publish(dmsg)

        info = CameraInfo()
        info.header = msg.header
        info.width, info.height = dmsg.width, dmsg.height
        info.distortion_model = "plumb_bob"
        info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        p2 = np.asarray(self._rect["P2"], dtype=np.float64).reshape(3, 4).copy()
        p2[:, 3] *= 0.001  # rect matrices carry the baseline in mm
        info.k = [float(v) for v in p2[:3, :3].reshape(-1)]
        info.p = [float(v) for v in p2.reshape(-1)]
        self._right_info_pub.publish(info)

    def _tick(self) -> None:
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.get_logger().warn("camera read failed", throttle_duration_sec=2.0)
            return
        try:
            left0, right0 = self._split_frame(frame)
            if self._mono is not None:
                res = self._process_pair(
                    left0, right0, self._mono, self._w, self._h, self._rect,
                    min_depth_mm=float(self._p("stereo_min_depth_mm")),
                    fit_mode="monotone",
                )
                mode = str(self._p("depth_mode")).lower()
                disp = res["d_fused"] if mode == "fused" else res["d_refined"]
                rgb = res["left"]
                right = res["right"]
                d_stereo = res["d_stereo"]
            else:
                # Stereo-only fallback (no mono ONNX model available).
                left = cv2.resize(left0, (self._w, self._h),
                                  interpolation=cv2.INTER_AREA)
                right = cv2.resize(right0, (self._w, self._h),
                                   interpolation=cv2.INTER_AREA)
                rgb = cv2.remap(left, self._rect["left_map1"],
                                self._rect["left_map2"], cv2.INTER_LINEAR)
                rr = cv2.remap(right, self._rect["right_map1"],
                               self._rect["right_map2"], cv2.INTER_LINEAR)
                nd = max(16, min(256, self._cc.disparities_for_min_depth(
                    self._rect["focal_px"],
                    float(self._p("stereo_min_depth_mm")))))
                disp = self._build_disparity(rgb, rr, nd)
                right = rr
                d_stereo = disp
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error("depth pipeline failed: %s" % exc,
                                    throttle_duration_sec=2.0)
            return

        depth_m = np.zeros(disp.shape, dtype=np.float32)
        valid = disp > 0.1
        depth_m[valid] = (
            self._rect["focal_px"] * self._rect["baseline_mm"] / disp[valid]
        ) / 1000.0

        depth_m[depth_m < float(self._p("depth_floor_mm")) / 1000.0] = 0
        stamp = self._stamp()
        self._publish(stamp, rgb, depth_m, self._rect["P1"][:3, :3])
        self._publish_extra(stamp, right, d_stereo)
        self._frames += 1
        now = time.time()
        if now - self._t_last >= 2.0:
            self._fps = self._frames / (now - self._t_last)
            valid_ratio = float(valid.mean())
            self.get_logger().info(
                "pub %.1f Hz  valid=%.0f%%" % (self._fps, valid_ratio * 100.0)
            )
            self._frames = 0
            self._t_last = now


def main() -> None:
    rclpy.init()
    node = StereoCamera()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.cap.release()
        except Exception:  # noqa: BLE001
            pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()