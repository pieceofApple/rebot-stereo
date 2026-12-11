"""Calibrate two physical grasping tips from repeated rectified stereo observations."""

import argparse
import json
from pathlib import Path

import numpy as np


def calibrate_tips(source):
    intrinsics = np.asarray(source["intrinsics"], dtype=float)
    baseline = float(source["baseline_m"])
    size = np.asarray(source["image_size"], dtype=float)
    left = np.asarray(source["left_pixels"], dtype=float)
    right = np.asarray(source["right_pixels"], dtype=float)
    if (intrinsics.shape != (3, 3) or size.shape != (2,) or not np.isfinite(intrinsics).all()
            or not (size > 0).all() or not 0.02 <= baseline <= 0.15
            or left.shape != right.shape or left.ndim != 3 or left.shape[1:] != (2, 2)
            or len(left) < 3 or not np.isfinite([left, right]).all()
            or (left < 0).any() or (right < 0).any() or (left >= size).any() or (right >= size).any()):
        raise ValueError("At least three valid left/right pairs of the same two fingertip landmarks are required")
    opening = np.asarray(source["opening_rad"], dtype=float)
    px_error = float(source["pixel_uncertainty"])
    if (opening.shape != (len(left),) or not np.isfinite(opening).all()
            or np.ptp(opening) > 0.03 or not 0 < px_error <= 10):
        raise ValueError("Record an encoder opening per stereo pair at a consistent opening")
    disparity = left[..., 0] - right[..., 0]
    if (disparity <= 2 * px_error).any() or (abs(left[..., 1] - right[..., 1]) > 3).any():
        raise ValueError("Fingertip landmarks fail rectified stereo correspondence")
    if (left[:, 0, 0] >= left[:, 1, 0]).any() or (right[:, 0, 0] >= right[:, 1, 0]).any():
        raise ValueError("Record the fingertips in left-to-right order in both views")

    def triangulate(pixels, d):
        rays = np.linalg.solve(intrinsics, np.c_[pixels.reshape(-1, 2), np.ones(pixels.size // 2)].T).T
        return rays.reshape(*pixels.shape[:-1], 3) * (intrinsics[0, 0] * baseline / d)[..., None]

    points = triangulate(left, disparity)
    centers = np.median(points, axis=0)
    scatter = np.linalg.norm(points - centers, axis=2).max(axis=0)
    if (scatter > 0.006).any():
        raise ValueError("Repeat measurements of the fingertips differ by more than 6 mm")
    # Keep the most distant permitted reconstruction from all image-coordinate
    # corner perturbations, including the full left/right disparity error.
    uncertainty = scatter.copy()
    for dx in (-px_error, px_error):
        for dy in (-px_error, px_error):
            for dr in (-px_error, px_error):
                shifted = triangulate(left + [dx, dy], disparity + dx - dr)
                uncertainty = np.maximum(uncertainty, np.linalg.norm(shifted - centers, axis=2).max(axis=0))
    return {
        "tip_points_m": centers.tolist(), "tip_uncertainty_m": uncertainty.tolist(),
        "opening_range_rad": [float(opening.min() - 0.01), float(opening.max() + 0.01)],
        "intrinsics": intrinsics.tolist(), "baseline_m": baseline, "image_size": size.tolist(),
    }


def load_calibrated_tips(path, intrinsics, baseline, image_shape, opening):
    stored = json.loads(path.read_text())
    size = np.asarray(stored["image_size"], dtype=float)
    scaled = np.diag([image_shape[1] / size[0], image_shape[0] / size[1], 1.0]) @ stored["intrinsics"]
    if abs(baseline - stored["baseline_m"]) > 0.0005 or not np.allclose(scaled, intrinsics, atol=2.0, rtol=0):
        raise RuntimeError("Fingertip calibration does not match the current stereo camera")
    low, high = stored["opening_range_rad"]
    if not low <= opening <= high:
        raise RuntimeError(f"Gripper opening {opening:.3f} rad is outside the fingertip calibration range")
    points = np.asarray(stored["tip_points_m"], dtype=float)
    uncertainty = np.asarray(stored["tip_uncertainty_m"], dtype=float)
    if (points.shape != (2, 3) or uncertainty.shape != (2,)
            or not np.isfinite(points).all() or not np.isfinite(uncertainty).all()
            or (points[:, 2] <= 0).any() or (uncertainty <= 0).any()):
        raise RuntimeError("Invalid fingertip calibration")
    return points, uncertainty


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = calibrate_tips(json.loads(args.observations.read_text()))
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
