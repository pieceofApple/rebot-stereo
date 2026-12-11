"""Estimate a conservative raised support height near an RS grasp target."""

import cv2
import numpy as np


def fit_tabletop_plane(points, up):
    """Fit and rank spatially supported, upward-facing raw stereo planes."""
    minimum = max(100, 0.55 * len(points))
    if len(points) < minimum:
        raise RuntimeError("Insufficient stereo points to check the tabletop")
    rng = np.random.default_rng(3)
    best = None
    best_count = 0
    candidates = [(points.mean(axis=0), up)]
    for indices in (rng.choice(len(points), 3, replace=False) for _ in range(120)):
        a, b, c = points[indices]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length > 1e-8 and abs(normal @ up) >= 0.85 * length:
            candidates.append((a, normal / length))
    for anchor, normal in candidates:
        inliers = abs((points - anchor) @ normal) < 0.005
        if inliers.sum() < max(100, minimum * 0.85):
            continue
        patch = points[inliers]
        center = patch.mean(axis=0)
        _, _, axes = np.linalg.svd(patch - center, full_matrices=False)
        normal = axes[-1]
        if normal @ up < 0:
            normal = -normal
        if normal @ up < 0.85:
            continue
        patch = points[abs((points - center) @ normal) < 0.005]
        count = len(patch)
        if count >= minimum and count > best_count and np.ptp(patch, axis=0)[:2].min() >= 0.06:
            best = center, normal, patch
            best_count = count
    if best is None:
        raise RuntimeError("Stereo could not verify a tabletop plane with adequate coverage and orientation")
    return best


class RaisedSupportUnresolved(RuntimeError):
    """Local depth exists but cannot establish a raised support top."""


def raised_support_height(points, plane_center, normal, target, rows, cols, image_shape):
    """Find the highest spatially supported patch near the projected target."""
    offsets = points - target
    heights_from_target = offsets @ normal
    planar = offsets - heights_from_target[:, None] * normal
    near = np.linalg.norm(planar, axis=1) <= 0.11
    planar = planar[near]
    rows, cols = rows[near], cols[near]
    heights = (points[near] - plane_center) @ normal
    if heights.size < 100:
        raise RuntimeError("Insufficient stereo coverage around the target support")
    tiles = np.floor(planar / 0.012).astype(int)
    highest = 0.0
    patch = np.zeros(image_shape[:2], dtype=np.uint8)
    radius = max(2, round(5 * image_shape[1] / 960))
    interior_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    for level in np.unique(np.floor(heights / 0.008).astype(int)):
        if level < 1:
            continue
        band = (heights >= level * 0.008) & (heights < (level + 2) * 0.008)
        if band.sum() < 30:
            continue
        patch.fill(0)
        patch[rows[band], cols[band]] = 1
        interior = cv2.erode(patch, interior_kernel).astype(bool)[rows, cols] & band
        if interior.sum() < 30:
            continue
        _, counts = np.unique(tiles[interior], axis=0, return_counts=True)
        if np.count_nonzero(counts >= 4) >= 3:
            highest = max(highest, float(np.quantile(heights[interior], 0.95)))
    if highest == 0.0 and np.count_nonzero(heights > 0.012) >= 100:
        raise RaisedSupportUnresolved("Raised material is visible, but no reliable support interior can be measured")
    return highest



def confirm_raised_support(points, plane_center, normal, target, rows, cols, shape, expected):
    """Observe the same-run support plane even where the object mask merged with it."""
    heights = (points - plane_center) @ normal
    relative = points - target
    lateral = relative - (relative @ normal)[:, None] * normal
    local = np.linalg.norm(lateral, axis=1) <= 0.11
    band = local & (abs(heights - expected) <= 0.006)
    pixels = np.zeros(shape, dtype=np.uint8)
    pixels[rows[band], cols[band]] = 1
    core = cv2.erode(pixels, np.ones((5, 5), dtype=np.uint8))
    interior = band & core[rows, cols].astype(bool)
    tiles = np.floor(lateral[interior] / 0.012).astype(int)
    _, counts = np.unique(tiles, axis=0, return_counts=True)
    if interior.sum() < 50 or np.count_nonzero(counts >= 4) < 3:
        raise RuntimeError("Fresh stereo cannot confirm the earlier support plane")
    # Keep the same-run anchor when the close view merges the platform and target.
    return expected


def local_engagement_height(points, plane_center, normal):
    """Find a supported upper height on both sides of the grasp patch."""
    x = points[:, 0]
    if len(x) < 120:
        raise RuntimeError("Insufficient target depth across the grasp patch")
    q15, q45, q55, q85 = np.quantile(x, [0.15, 0.45, 0.55, 0.85])
    if q85 - q15 < 0.008:
        raise RuntimeError("Target cross-section is too narrow to verify both contact sides")
    heights = (points - plane_center) @ normal
    sides = (heights[(x >= q15) & (x <= q45)], heights[(x >= q55) & (x <= q85)])
    if min(map(len, sides)) < 30:
        raise RuntimeError("Both contact sides need usable target depth")
    # Use the lower supported side to avoid certifying contact on a high
    # corner, a peak on a curved object, or a small depth outlier.
    return min(float(np.quantile(side, 0.75)) for side in sides)


def central_engagement_height(points, plane_center, normal):
    """Measure an aim height from a coherent raw-stereo patch of the target."""
    if len(points) < 50 or not np.isfinite(points).all():
        raise RuntimeError("Insufficient raw stereo samples in the target center")
    heights = (points - plane_center) @ normal
    low, median, high = np.quantile(heights, [0.15, 0.50, 0.85])
    if high - low > 0.020:
        raise RuntimeError("The target center contains inconsistent stereo surface heights")
    return float(median)


def grasp_descent_window(clearance, engagement, minimum_clearance, *, tracking_margin=0.0):
    """Compute the feasible travel along the measured support normal."""
    lower = -engagement
    upper = clearance - minimum_clearance - tracking_margin
    if not np.isfinite([lower, upper]).all():
        raise RuntimeError("Non-finite grasp descent bounds")
    return lower, upper


def select_grasp_descent(clearance, engagement, minimum_clearance, *, tracking_margin=0.0,
                         fallback_insertion=None):
    required, allowed = grasp_descent_window(clearance, engagement, minimum_clearance,
                                              tracking_margin=tracking_margin)
    if fallback_insertion is not None:
        required = fallback_insertion - engagement
        # Allow one millimetre for the terminal step's stopping tolerance.
        return min(max(0.0, required + 0.001), max(0.0, allowed)), required, allowed
    if allowed <= 0.0:
        raise RuntimeError("Current clearance does not allow any further descent")
    descent = min(allowed, max(0.0, required))
    return descent, required, allowed

def clearance_at(guard, position):
    normal = np.asarray(guard["normal_base"], dtype=float)
    origin = np.asarray(guard["origin_base_m"], dtype=float)
    return float(guard["clearance_m"]) + float((np.asarray(position) - origin) @ normal)


def path_clearance(guard, position, displacement):
    normal = np.asarray(guard["normal_base"], dtype=float)
    clearance = clearance_at(guard, position)
    end = clearance + float(np.asarray(displacement) @ normal)
    return float(np.minimum(clearance, end))


def require_clearance(guard, position, displacement):
    minimum = path_clearance(guard, position, displacement)
    if not np.isfinite(minimum) or minimum + 1e-9 < float(guard["minimum_m"]):
        raise RuntimeError(f"Fingertip clearance to table/support would fall to {minimum * 1000:.1f} mm")
    return minimum


def measured_tip_insertion(points, tips, uncertainty, support_normal):
    """Return per-tip insertion along the support normal for a verified planar face."""
    if len(points) < 12:
        raise RuntimeError("Too few stereo points to verify the target face")
    rng = np.random.default_rng(0)
    best = np.zeros(len(points), dtype=bool)
    for _ in range(120):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length <= 1e-8:
            continue
        inliers = abs((points - a) @ (normal / length)) <= 0.002
        if inliers.sum() > best.sum():
            best = inliers
    if best.sum() < max(12, 0.75 * len(points)):
        raise RuntimeError("Target face is not supported by a consistent stereo plane")
    face = points[best]
    center = face.mean(axis=0)
    _, _, axes = np.linalg.svd(face - center, full_matrices=False)
    if np.any(np.ptp((face - center) @ axes[:2].T, axis=0) < 0.020):
        raise RuntimeError("Stereo points do not span the target face")
    normal = axes[-1]
    agreement = float(normal @ support_normal)
    if abs(agreement) < 0.9:
        raise RuntimeError("Target face is too steep for support-normal insertion")
    distances = (center - tips) @ normal / agreement
    face_tips = tips + distances[:, None] * support_normal
    tangent = (face - center) @ axes[:2].T
    projected = (face_tips - center) @ axes[:2].T
    if np.any(projected < tangent.min(axis=0) - 0.025) or np.any(projected > tangent.max(axis=0) + 0.025):
        raise RuntimeError("Fingertips are too far outside the observed target face")
    error = float(np.quantile(abs((face - center) @ normal), 0.95))
    return distances, distances - (uncertainty + error) / abs(agreement)


def measured_descent(guard, position):
    origin = np.asarray(guard["origin_base_m"], dtype=float)
    normal = np.asarray(guard["normal_base"], dtype=float)
    descent = float((origin - np.asarray(position, dtype=float)) @ normal)
    if not np.isfinite(descent) or descent <= 0.0:
        raise RuntimeError("End-effector feedback did not confirm downward movement")
    return descent
