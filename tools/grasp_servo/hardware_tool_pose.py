"""Independent end-link observation using a calibrated fixed camera and an AprilTag."""
from collections import deque
import time

import cv2
import numpy as np
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from rebot_stereo_grasp.geometry import rpy_to_matrix, transform_to_matrix


def image_array(msg, encoding):
    """Read the active pixels, skipping ROS row padding."""
    msg_encoding = msg.encoding.lower()
    channels = 3 if encoding == "bgr8" else 1
    if channels == 3 and msg_encoding not in ("bgr8", "rgb8"):
        raise ValueError(f"unsupported color encoding {msg.encoding}")
    if channels == 1 and msg_encoding not in ("32fc1", "16uc1"):
        raise ValueError(f"unsupported depth encoding {msg.encoding}")
    dtype = (np.uint8 if channels == 3 else
             np.dtype((">" if msg.is_bigendian else "<") + ("f4" if msg_encoding == "32fc1" else "u2")))
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    active = np.ascontiguousarray(rows[:, :msg.width * channels * np.dtype(dtype).itemsize]).view(dtype)
    if channels == 3:
        frame = active.reshape(msg.height, msg.width, channels)
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if msg_encoding == "rgb8" else frame
    depth = active.reshape(msg.height, msg.width).astype(np.float32)
    return depth * 0.001 if msg_encoding == "16uc1" else depth


class ToolPoseObserver:
    def __init__(self, node, image_topic, info_topic, tag_id, tag_size, tag_to_end):
        self.node = node
        self.tag_id = tag_id
        half = tag_size / 2
        self.corners = np.array([[-half, half, 0], [half, half, 0],
                                 [half, -half, 0], [-half, -half, 0]], dtype=np.float64)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        self.detector = cv2.aruco.ArucoDetector(dictionary)
        self.tag_to_end = np.eye(4)
        self.tag_to_end[:3, 3] = tag_to_end[:3]
        self.tag_to_end[:3, :3] = rpy_to_matrix(*tag_to_end[3:])
        self.info = None
        self.latest = None
        self.history = deque(maxlen=30)
        self.received_image = False
        node.create_subscription(CameraInfo, info_topic, self._on_info, qos_profile_sensor_data)
        node.create_subscription(Image, image_topic, self._on_image, qos_profile_sensor_data)

    def _on_info(self, msg):
        self.info = msg

    def _on_image(self, msg):
        self.received_image = True
        info = self.info
        if info is None or msg.header.frame_id != info.header.frame_id:
            return
        if (msg.width, msg.height) != (info.width, info.height):
            return
        if info.distortion_model not in ("", "plumb_bob", "rational_polynomial"):
            return
        stamp = Time.from_msg(msg.header.stamp)
        if stamp.nanoseconds == 0:
            return
        try:
            gray = (np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width]
                    if msg.encoding == "mono8" else cv2.cvtColor(image_array(msg, "bgr8"), cv2.COLOR_BGR2GRAY))
            corners, ids, _ = self.detector.detectMarkers(gray)
            if ids is None:
                return
            index = np.flatnonzero(ids.ravel() == self.tag_id)
            if index.size != 1:
                return
            pixels = corners[index[0]].reshape(4, 2)
            intrinsics = np.array(info.k).reshape(3, 3)
            if not np.isfinite(intrinsics).all() or min(intrinsics[0, 0], intrinsics[1, 1]) <= 0:
                return
            distortion = np.array(info.d, dtype=float)
            ok, rotation, point = cv2.solvePnP(self.corners, pixels, intrinsics, distortion,
                                               flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok or point[2, 0] <= 0:
                return
            projected, _ = cv2.projectPoints(self.corners, rotation, point, intrinsics, distortion)
            if np.max(np.linalg.norm(projected.reshape(4, 2) - pixels, axis=1)) > 2:
                return
            tf = self.node.buf.lookup_transform("base_link", msg.header.frame_id, stamp)
        except (ValueError, cv2.error):
            return
        except self.node.tf_errors:
            return
        camera_to_tag = np.eye(4)
        camera_to_tag[:3, :3] = cv2.Rodrigues(rotation)[0]
        camera_to_tag[:3, 3] = point.ravel()
        self.latest = stamp, transform_to_matrix(tf.transform) @ camera_to_tag @ self.tag_to_end
        self.history.append(self.latest)

    def pose_near(self, stamp, tolerance=0.12):
        """Find an independently observed pose for a frozen wrist image."""
        if not self.history:
            return None
        sample = min(self.history, key=lambda value: abs(value[0].nanoseconds - stamp.nanoseconds))
        return sample[1].copy() if abs(sample[0].nanoseconds - stamp.nanoseconds) <= tolerance * 1e9 else None

    def measure_after_settle(self):
        """Require a newly captured tag pose after settling at the waypoint."""
        time.sleep(0.25)
        after = self.node.get_clock().now()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            sample = self.latest
            if sample is not None and sample[0].nanoseconds > after.nanoseconds:
                age = (self.node.get_clock().now().nanoseconds - sample[0].nanoseconds) / 1e9
                if 0 <= age <= 0.35:
                    return sample[1].copy()
            time.sleep(0.02)
        raise RuntimeError("no fresh, calibrated external tag pose after settling")
