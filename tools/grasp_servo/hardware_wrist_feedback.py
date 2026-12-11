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
    right: np.ndarray | None = None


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

class MaskedTextureReference:
    """Track target position and relative depth at fixed camera orientation."""

    def __init__(self, image, mask, center, intrinsics):
        self.detector = cv2.SIFT_create(nfeatures=1200, contrastThreshold=0.015)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        interior = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8))
        keys, self.descriptors = self.detector.detectAndCompute(
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), interior)
        self.pixels = np.asarray([key.pt for key in keys], dtype=np.float32)
        self.depth = center[2]
        self.pixel = (intrinsics @ center)[:2] / self.depth

    def center(self, image, box, intrinsics):
        if self.descriptors is None or len(self.descriptors) < 6:
            return None
        x, y, width, height = box
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        mask[y:y + height, x:x + width] = 255
        keys, descriptors = self.detector.detectAndCompute(
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), mask)
        if descriptors is None or len(descriptors) < 6:
            return None
        unique = {}
        for pair in self.matcher.knnMatch(self.descriptors, descriptors, k=2):
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                match = pair[0]
                if match.trainIdx not in unique or match.distance < unique[match.trainIdx].distance:
                    unique[match.trainIdx] = match
        matches = list(unique.values())
        if len(matches) < 6:
            return None
        source = self.pixels[[match.queryIdx for match in matches]]
        target = np.float32([keys[match.trainIdx].pt for match in matches])
        affine, inliers = cv2.estimateAffinePartial2D(
            source, target, method=cv2.RANSAC, ransacReprojThreshold=2.0)
        if affine is None or inliers.sum() < 6 or inliers.mean() < 0.6:
            return None
        if np.min(np.ptp(source[inliers.ravel().astype(bool)], axis=0)) < 8:
            return None
        scale = np.linalg.norm(affine[:, 0])
        if not 0.7 <= scale <= 2.5:
            return None
        pixel = affine @ np.r_[self.pixel, 1.]
        if not (x <= pixel[0] < x + width and y <= pixel[1] < y + height):
            return None
        return np.linalg.solve(intrinsics, np.r_[pixel, 1.]) * (self.depth / scale)
