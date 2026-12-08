"""Measure target-relative tool translation with the calibrated wrist stereo pair."""
from dataclasses import dataclass

import cv2
import numpy as np

from rebot_stereo_grasp.hardware_limits import WRIST_MIN_DEPTH_M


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



@dataclass
class WristFrame:
    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: np.ndarray
    header: object


def lifted_features(keypoints, depth, intrinsics):
    """Back-project features with reliable local stereo depth."""
    points = np.full((len(keypoints), 3), np.nan)
    for i, keypoint in enumerate(keypoints):
        u, v = keypoint.pt
        x, y = round(u), round(v)
        window = depth[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
        samples = window[(window >= WRIST_MIN_DEPTH_M) & (window < 1.5)]
        if samples.size < 5 or np.ptp(samples) > 0.020:
            continue
        z = np.median(samples)
        points[i] = z * np.array([(u - intrinsics[0, 2]) / intrinsics[0, 0],
                                  (v - intrinsics[1, 2]) / intrinsics[1, 1], 1.])
    return points


class WristTargetReference:
    """Keep features attached to the selected object throughout the final approach."""

    def __init__(self, frame, mask, camera_in_base):
        self.detector = cv2.SIFT_create(nfeatures=1200)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        interior = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8))
        keys, descriptors = self.detector.detectAndCompute(
            cv2.cvtColor(frame.rgb, cv2.COLOR_BGR2GRAY), interior)
        points = lifted_features(keys, frame.depth, frame.intrinsics)
        valid = np.isfinite(points).all(axis=1)
        if descriptors is None or valid.sum() < 6:
            raise RuntimeError("selected target has too few stereo-backed visual features for wrist feedback")
        self.descriptors = descriptors[valid]
        self.points = points[valid] @ camera_in_base[:3, :3].T + camera_in_base[:3, 3]

    def observed_end(self, frame, end_in_base, camera_in_end):
        keys, descriptors = self.detector.detectAndCompute(
            cv2.cvtColor(frame.rgb, cv2.COLOR_BGR2GRAY), None)
        if descriptors is None or len(keys) < 6:
            raise RuntimeError("wrist cannot re-identify enough target features")
        pairs = self.matcher.knnMatch(self.descriptors, descriptors, k=2)
        matches = [pair[0] for pair in pairs if len(pair) == 2 and
                   pair[0].distance < 0.75 * pair[1].distance]
        unique = {}
        for match in sorted(matches, key=lambda value: value.distance):
            unique.setdefault(match.trainIdx, match)
        matches = list(unique.values())
        points = lifted_features([keys[m.trainIdx] for m in matches], frame.depth, frame.intrinsics)
        valid = np.isfinite(points).all(axis=1)
        rotation = end_in_base[:3, :3]
        camera_rotation = rotation @ camera_in_end[:3, :3]
        anchor = self.points[[m.queryIdx for m in matches]][valid]
        end_estimates = anchor - points[valid] @ camera_rotation.T - rotation @ camera_in_end[:3, 3]
        nominal = end_in_base[:3, 3]
        end_estimates = end_estimates[np.linalg.norm(end_estimates - nominal, axis=1) <= 0.060]
        if len(end_estimates) < 6:
            raise RuntimeError("target occluded, below the 177 mm stereo range, or too few consistent wrist matches")
        center = np.median(end_estimates, axis=0)
        inliers = np.linalg.norm(end_estimates - center, axis=1) < 0.008
        if inliers.sum() < 6 or inliers.mean() < 0.60:
            raise RuntimeError("wrist matches do not agree on a single target translation")
        observed = end_in_base.copy()
        observed[:3, 3] = np.median(end_estimates[inliers], axis=0)
        return observed
