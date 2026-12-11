"""Track verified stereo correspondences through the terminal approach."""

import cv2
import numpy as np


class TerminalTrack:
    def __init__(self, left, right, centers, pairs, focal, baseline, depth):
        self.frames = self.gray_pair(left, right)
        self.centers = np.asarray(centers, dtype=float)
        self.pairs = np.asarray(pairs, dtype=np.float32)
        self.baseline = baseline
        self.focal_baseline = focal * baseline
        self.depth = depth

    @staticmethod
    def gray_pair(left, right):
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return tuple(clahe.apply(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)) for image in (left, right))

    @staticmethod
    def match_patch(previous, current, point, guess, *, search=18):
        radius = 5
        x, y = np.rint(point).astype(int)
        cx, cy = np.rint(guess).astype(int)
        h, w = current.shape
        if not (radius <= x < w - radius and radius <= y < h - radius
                and radius + search <= cx < w - radius - search
                and radius + search <= cy < h - radius - search):
            return None
        patch = previous[y-radius:y+radius+1, x-radius:x+radius+1]
        if patch.std() < 8:
            return None
        window = current[cy-search-radius:cy+search+radius+1, cx-search-radius:cx+search+radius+1]
        scores = cv2.matchTemplate(window, patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, (col, row) = cv2.minMaxLoc(scores)
        scores[max(0, row-2):row+3, max(0, col-2):col+3] = -1
        if score < 0.75 or score - scores.max() < 0.05:
            return None
        return np.array([cx-search+col, cy-search+row], dtype=np.float32)

    def view_warps(self, intrinsics, previous_pose, current_pose):
        relative = np.linalg.solve(current_pose, previous_pose)
        rotation, translation = relative[:3, :3], relative[:3, 3]
        inverse = np.linalg.inv(intrinsics)
        for eye in range(2):
            offset = np.array([eye * self.baseline, 0.0, 0.0])
            shift = rotation @ offset + translation - offset
            yield intrinsics @ (rotation + np.outer(shift, [0, 0, 1]) / self.depth) @ inverse

    def reproject(self, left, right, intrinsics, previous_pose, current_pose, *, maximum_depth=0.36):
        """Warp the verified patches to the new view before a longer arm move."""
        if len(self.pairs) < 6:
            raise RuntimeError("Too few stereo correspondences to reproject")
        frames, points, centers = [], [], []
        for eye, (frame, homography) in enumerate(zip(
                self.frames, self.view_warps(intrinsics, previous_pose, current_pose))):
            frames.append(cv2.warpPerspective(frame, homography, frame.shape[::-1]))
            points.append(cv2.perspectiveTransform(
                np.ascontiguousarray(self.pairs[:, eye].reshape(-1, 1, 2)), homography)[:, 0])
            centers.append(cv2.perspectiveTransform(self.centers[eye].reshape(1, 1, 2), homography)[0, 0])
        original = self.frames, self.pairs, self.centers
        self.frames, self.pairs, self.centers = frames, np.stack(points, axis=1), np.asarray(centers)
        try:
            return self.update(left, right, refresh_depth=True, maximum_depth=maximum_depth)
        except RuntimeError:
            self.frames, self.pairs, self.centers = original
            raise

    def update(self, left, right, *, refresh_depth=False, maximum_depth=0.30):
        frames = self.gray_pair(left, right)
        points = []
        valid = np.ones(len(self.pairs), dtype=bool)
        for eye, (previous, current) in enumerate(zip(self.frames, frames)):
            moved = self.pairs[:, eye].copy()
            for index, initial in enumerate(self.pairs[:, eye]):
                result = self.match_patch(previous, current, initial, initial)
                if result is None:
                    valid[index] = False
                    continue
                back = self.match_patch(current, previous, result, initial, search=8)
                if back is None or np.linalg.norm(back - initial) > 1.5:
                    valid[index] = False
                    continue
                moved[index] = result
            points.append(moved)
        pairs = np.stack(points, axis=1)
        disparity = pairs[:, 0, 0] - pairs[:, 1, 0]
        valid &= (abs(pairs[:, 0, 1] - pairs[:, 1, 1]) <= 3.0)
        valid &= (disparity >= self.focal_baseline / maximum_depth) & (disparity <= self.focal_baseline / 0.12)
        if valid.sum() < 6:
            raise RuntimeError("Too few tracked stereo correspondences")
        # Keep only correspondences that agree with the target motion in both eyes.
        joint_inliers = valid.copy()
        for eye in range(2):
            matrix, inliers = cv2.estimateAffinePartial2D(self.pairs[valid, eye], pairs[valid, eye],
                                                          method=cv2.RANSAC, ransacReprojThreshold=2.0)
            if matrix is None:
                raise RuntimeError("Tracked features do not form a coherent target in both eyes")
            joint_inliers[valid] &= inliers.ravel().astype(bool)
        if joint_inliers.sum() < 6:
            raise RuntimeError("Too few shared target-motion inliers")
        old_disparity = self.pairs[:, 0, 0] - self.pairs[:, 1, 0]
        scale = float(np.median(disparity[joint_inliers] / old_disparity[joint_inliers]))
        if not 0.90 <= scale <= 1.15:
            raise RuntimeError("Terminal target scale changed abruptly")
        centers = []
        for eye in range(2):
            source = self.pairs[joint_inliers, eye]
            target = pairs[joint_inliers, eye]
            if np.any(np.ptp(target, axis=0) < 16):
                raise RuntimeError("Tracked features no longer span the target")
            predictions = target - scale * (source - self.centers[eye])
            center = np.median(predictions, axis=0)
            residual = float(np.median(np.linalg.norm(predictions - center, axis=1)))
            if residual > 3.0:
                raise RuntimeError(f"Tracked features disagree on the target center by {residual:.1f} px")
            centers.append(center)
        center_disparity = centers[0][0] - centers[1][0]
        median = float(np.median(disparity[joint_inliers]))
        if (abs(centers[0][1] - centers[1][1]) > 4.0
                or abs(center_disparity - median) > max(8.0, 0.09 * median)):
            raise RuntimeError("Tracked target centers disagree with stereo correspondence")
        self.frames = frames
        self.centers = np.asarray(centers)
        self.pairs = pairs[joint_inliers]
        if refresh_depth:
            self.depth = self.focal_baseline / center_disparity
        return self.centers, self.depth, len(self.pairs)
