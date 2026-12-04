"""ROS 2 bridge: stereo frame -> HGGD grasp -> base_link pose.

The heavy lifting stays in ``rebot-stereo`` (``tools/hggd/stereo_hggd.py``).
This node only:
  1. caches the latest RGB / depth / CameraInfo,
  2. writes them to a temporary directory on ``/rebot_stereo_grasp/detect``,
  3. runs the existing HGGD CLI,
  4. transforms the best grasp from the camera optical frame to ``base_link``.

Execution (MoveIt / /rebotarm/move_to_pose) is intentionally not wired yet;
the published pose + width is the contract the executor will consume.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Float32, String
from std_srvs.srv import Trigger
from tf2_ros import (
    Buffer,
    ConnectivityException,
    ExtrapolationException,
    LookupException,
    TransformListener,
)

from .geometry import matrix_to_quat, transform_to_matrix


def _find_repo_root() -> Path:
    """Find the rebot-stereo root from source, install or an env override."""
    env = os.environ.get("REBOT_STEREO_ROOT")
    if env:
        root = Path(env).expanduser().resolve()
        if (root / "tools" / "hggd" / "stereo_hggd.py").exists():
            return root
    for parent in Path(__file__).resolve().parents:
        if (parent / "tools" / "hggd" / "stereo_hggd.py").exists():
            return parent
    raise RuntimeError(
        "cannot find tools/hggd/stereo_hggd.py; set REBOT_STEREO_ROOT"
    )


class GraspBridge(Node):
    def __init__(self) -> None:
        super().__init__("rebot_stereo_grasp")

        self.declare_parameter("rgb_topic", "/stereo/left/image_raw")
        self.declare_parameter("depth_topic", "/stereo/depth")
        self.declare_parameter("camera_info_topic", "/stereo/left/camera_info")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("camera_frame", "")
        self.declare_parameter("roi", "0.15,0.20,0.75,1.00")
        self.declare_parameter("max_width", 0.09)
        self.declare_parameter("min_width", 0.010)
        # Wrist-mounted (eye-in-hand) camera: the gripper is fixed in the
        # image.  Exclude it from class-agnostic segmentation and drop
        # clipped border segments (gripper/background) before grasp ranking.
        self.declare_parameter("exclude_gripper", True)
        self.declare_parameter("gripper_roi", "0.50,0.68,1.00,1.00")
        self.declare_parameter("drop_border", True)
        # Optional operator-selected object point in normalized image coords
        # ("u,v"); empty = automatic ranking.
        self.declare_parameter("target_point", "")
        self.declare_parameter("hggd_script", "")
        self.declare_parameter("hggd_python", "")
        self.declare_parameter("hggd_timeout", 180.0)
        self.declare_parameter("tf_fallback_latest", True)
        self.declare_parameter("fx", 0.0)
        self.declare_parameter("fy", 0.0)
        self.declare_parameter("cx", 0.0)
        self.declare_parameter("cy", 0.0)

        self._rgb = None
        self._depth = None
        self._camera_info = None
        self._busy = False

        qos = QoSProfile(
            depth=10,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.create_subscription(
            Image, self._p("rgb_topic"), self._on_rgb, qos
        )
        self.create_subscription(
            Image, self._p("depth_topic"), self._on_depth, qos
        )
        self.create_subscription(
            CameraInfo, self._p("camera_info_topic"), self._on_camera_info, qos
        )

        self.create_service(
            Trigger, "/rebot_stereo_grasp/detect", self._on_detect
        )
        self._pose_pub = self.create_publisher(
            PoseStamped, "/rebot_stereo_grasp/target_pose", 10
        )
        self._width_pub = self.create_publisher(
            Float32, "/rebot_stereo_grasp/width", 10
        )
        self._status_pub = self.create_publisher(
            String, "/rebot_stereo_grasp/status", 10
        )
        self._debug_pub = self.create_publisher(
            String, "/rebot_stereo_grasp/debug", 10
        )

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self.get_logger().info(
            "grasp bridge ready: %s + %s -> %s"
            % (self._p("rgb_topic"), self._p("depth_topic"), self._p("base_frame"))
        )

    # ------------------------------------------------------------------ #
    def _p(self, name):
        return self.get_parameter(name).value

    def _status(self, text: str) -> None:
        self._status_pub.publish(String(data=text))
        self.get_logger().info(text)

    # ------------------------------------------------------------------ #
    def _on_rgb(self, msg: Image) -> None:
        self._rgb = msg

    def _on_depth(self, msg: Image) -> None:
        self._depth = msg

    def _on_camera_info(self, msg: CameraInfo) -> None:
        self._camera_info = msg

    # ------------------------------------------------------------------ #
    @staticmethod
    def _image_array(msg: Image) -> np.ndarray:
        encoding = msg.encoding.lower()
        if encoding in ("bgr8", "rgb8"):
            dtype, channels = np.uint8, 3
        elif encoding in ("16uc1", "mono16"):
            dtype, channels = np.uint16, 1
        elif encoding == "32fc1":
            dtype, channels = np.float32, 1
        else:
            raise ValueError("unsupported image encoding %r" % msg.encoding)

        itemsize = np.dtype(dtype).itemsize
        row = msg.step // itemsize
        arr = np.frombuffer(msg.data, dtype=dtype).reshape(msg.height, row)
        arr = arr[:, : msg.width * channels]
        if channels == 3:
            arr = arr.reshape(msg.height, msg.width, 3)
        return arr.copy()

    def _depth_mm(self) -> np.ndarray:
        arr = self._image_array(self._depth)
        if self._depth.encoding.lower() == "32fc1":
            depth = arr.astype(np.float32) * 1000.0
        else:
            depth = arr.astype(np.float32)
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        depth[depth < 0.0] = 0.0
        return depth

    def _intrinsics(self):
        if self._camera_info is not None:
            k = list(self._camera_info.k)
            if k and k[0] > 0.0 and k[4] > 0.0:
                return k[0], k[4], k[2], k[5]
        fx, fy = float(self._p("fx")), float(self._p("fy"))
        cx, cy = float(self._p("cx")), float(self._p("cy"))
        if fx <= 0.0 or fy <= 0.0:
            raise RuntimeError(
                "no CameraInfo and no fx/fy parameters; publish %s"
                % self._p("camera_info_topic")
            )
        return fx, fy, cx, cy

    # ------------------------------------------------------------------ #
    def _run_hggd(self, rgb: np.ndarray, depth_mm: np.ndarray, fx, fy, cx, cy):
        root = _find_repo_root()
        script = Path(self._p("hggd_script") or root / "tools/hggd/stereo_hggd.py")
        if not script.exists():
            raise RuntimeError("HGGD script not found: %s" % script)
        python = self._p("hggd_python") or sys.executable

        tmp = tempfile.mkdtemp(prefix="rebot_grasp_")
        rgb_path = os.path.join(tmp, "left.npy")
        depth_path = os.path.join(tmp, "depth.npy")
        out_dir = os.path.join(tmp, "out")
        os.makedirs(out_dir, exist_ok=True)

        np.save(rgb_path, rgb)
        np.save(depth_path, np.clip(depth_mm, 0, 65535).astype(np.uint16))

        cmd = [
            python,
            str(script),
            "--rgb", rgb_path,
            "--depth", depth_path,
            "--fx", "%.6f" % fx,
            "--fy", "%.6f" % fy,
            "--cx", "%.6f" % cx,
            "--cy", "%.6f" % cy,
            "--roi", self._p("roi"),
            "--max-width", "%.4f" % float(self._p("max_width")),
            "--min-width", "%.4f" % float(self._p("min_width")),
            "--segment-all",
            "--no-exclude-person",
            "--out", out_dir,
        ]
        if bool(self._p("exclude_gripper")):
            roi = str(self._p("gripper_roi") or "").strip()
            if roi:
                cmd += ["--exclude-instances-roi", roi]
        if bool(self._p("drop_border")):
            cmd.append("--drop-border")
        tp = str(self._p("target_point") or "").strip()
        if tp:
            cmd += ["--target-point", tp]
        proc = subprocess.run(
            cmd,
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=float(self._p("hggd_timeout")),
        )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "")[-2000:]
            raise RuntimeError("HGGD failed:\n" + tail)
        with open(os.path.join(out_dir, "grasps.json")) as fp:
            data = json.load(fp)
        grasps = data.get("grasps") or []
        if len(grasps) > 1:
            # HGGD/geo poses are all built from the segment + depth cloud; the
            # metric scale therefore already comes from SAM/depth.  For a thin
            # bar the segment roi has a high aspect ratio, so prefer it.
            def _elong(g):
                r = g.get("roi") or [0, 0, 1, 1]
                w = max(1.0, abs(float(r[2]) - float(r[0])))
                h = max(1.0, abs(float(r[3]) - float(r[1])))
                return max(w, h) / min(w, h)
            # prefer a learned HGGD pose; only fall back to geometric
            grasps.sort(
                key=lambda g: (
                    1 if str(g.get("source", "")).lower() == "hggd" else 0,
                    float(g.get("score", 0.0)),
                    _elong(g),
                ),
                reverse=True,
            )
        return (grasps[0] if grasps else None), data

    # ------------------------------------------------------------------ #
    def _lookup_base_from_camera(self, frame: str, stamp_msg):
        when = Time.from_msg(stamp_msg)
        if when.nanoseconds == 0:
            when = Time()
        try:
            return self._tf_buffer.lookup_transform(
                self._p("base_frame"), frame, when,
                timeout=Duration(seconds=1.0),
            )
        except (LookupException, ConnectivityException, ExtrapolationException):
            if not self._p("tf_fallback_latest"):
                raise
            return self._tf_buffer.lookup_transform(
                self._p("base_frame"), frame, Time(),
                timeout=Duration(seconds=1.0),
            )

    def _to_base(self, grasp: dict):
        frame = self._p("camera_frame") or self._rgb.header.frame_id
        if not frame:
            raise RuntimeError("RGB image has no frame_id and camera_frame is empty")

        tf_msg = self._lookup_base_from_camera(frame, self._rgb.header.stamp)
        T_base_cam = transform_to_matrix(tf_msg.transform)

        T_cam_grasp = np.eye(4, dtype=np.float64)
        T_cam_grasp[:3, :3] = np.asarray(grasp["rotation"], dtype=np.float64)
        T_cam_grasp[:3, 3] = np.asarray(grasp["translation"], dtype=np.float64)
        T_base_grasp = T_base_cam @ T_cam_grasp

        pose = PoseStamped()
        pose.header.stamp = self._rgb.header.stamp
        pose.header.frame_id = self._p("base_frame")
        pose.pose.position.x = float(T_base_grasp[0, 3])
        pose.pose.position.y = float(T_base_grasp[1, 3])
        pose.pose.position.z = float(T_base_grasp[2, 3])
        qx, qy, qz, qw = matrix_to_quat(T_base_grasp[:3, :3])
        pose.pose.orientation.x = qx
        pose.pose.orientation.y = qy
        pose.pose.orientation.z = qz
        pose.pose.orientation.w = qw
        return pose, frame, T_base_cam

    # ------------------------------------------------------------------ #
    def _on_detect(self, _request, response):
        if self._busy:
            response.success = False
            response.message = "detection already running"
            return response
        if self._rgb is None or self._depth is None:
            response.success = False
            response.message = "waiting for RGB and depth images"
            return response

        self._busy = True
        rgb = self._rgb
        try:
            fx, fy, cx, cy = self._intrinsics()
            self._status("running HGGD on %dx%d" % (rgb.width, rgb.height))
            rgb_arr = self._image_array(rgb)
            if rgb.encoding.lower() == "rgb8":
                rgb_arr = rgb_arr[:, :, ::-1].copy()
            top, data = self._run_hggd(
                rgb_arr, self._depth_mm(), fx, fy, cx, cy
            )
            if top is None:
                response.success = False
                response.message = "no 6-DoF grasp survived filtering"
                self._status(response.message)
                return response

            pose, frame, T_base_cam = self._to_base(top)
            # the wrist camera is rigid with the arm, so a pose measured a few
            # seconds ago is still valid; stamp it now for the executor
            pose.header.stamp = self.get_clock().now().to_msg()
            self._pose_pub.publish(pose)
            self._width_pub.publish(Float32(data=float(top["width"])))
            response.success = True
            response.message = (
                "score %.3f width %.1f mm source %s frame %s"
                % (
                    float(top.get("score", 0.0)),
                    float(top["width"]) * 1000.0,
                    top.get("source", "?"),
                    frame,
                )
            )
            self._status(response.message)

            debug = {
                "score": float(top.get("score", 0.0)),
                "width_m": float(top["width"]),
                "source": top.get("source"),
                "camera_frame": frame,
                "base_frame": self._p("base_frame"),
                "camera_translation": top.get("translation"),
                "base_position": [
                    pose.pose.position.x,
                    pose.pose.position.y,
                    pose.pose.position.z,
                ],
                "camera_to_base": T_base_cam.tolist(),
                "segments": data.get("segments"),
                "rejected": data.get("rejected"),
            }
            self._debug_pub.publish(
                String(data=json.dumps(debug, ensure_ascii=False))
            )
            return response
        except Exception as exc:  # noqa: BLE001
            response.success = False
            response.message = str(exc)
            self._status("grasp failed: %s" % exc)
            return response
        finally:
            self._busy = False


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GraspBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()