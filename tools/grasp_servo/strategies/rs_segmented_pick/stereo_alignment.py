"""Rectified stereo correspondence for the selected RS target."""

import cv2
import numpy as np


def matched_target_points(left, right, mask, focal, baseline, *, depth_hint=None, feature_mask=None, right_feature_mask=None, return_pairs=False):
    """Return a pair of corresponding target pixels and their reference depth."""
    gray_left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    visible = mask if feature_mask is None else feature_mask
    interior = cv2.erode(visible.astype(np.uint8), np.ones((11, 11), np.uint8))
    right_interior = None
    if right_feature_mask is not None:
        right_interior = cv2.erode(right_feature_mask.astype(np.uint8), np.ones((11, 11), np.uint8))
    corners = cv2.goodFeaturesToTrack(gray_left, maxCorners=100, qualityLevel=0.01,
                                      minDistance=6, mask=interior)
    if corners is None:
        raise RuntimeError("Selected target has no matchable features in the left image")
    min_disparity = round(focal * baseline / 0.45)
    max_disparity = round(focal * baseline / 0.09)
    if depth_hint is not None:
        min_disparity = max(min_disparity, round(focal * baseline / (depth_hint + 0.06)))
        max_disparity = min(max_disparity, round(focal * baseline / max(0.09, depth_hint - 0.06)))
    radius = 5
    matches = []
    for x, y in np.rint(corners[:, 0]).astype(int):
        if not radius + 4 <= y < gray_left.shape[0] - radius - 4:
            continue
        xlo = max(radius, x - max_disparity)
        xhi = x - min_disparity
        if xhi <= xlo or x < radius or x >= gray_left.shape[1] - radius:
            continue
        patch = gray_left[y - radius:y + radius + 1, x - radius:x + radius + 1]
        if patch.std() < 8:
            continue
        strip = gray_right[y - radius - 2:y + radius + 3, xlo - radius:xhi + radius + 1]
        scores = cv2.matchTemplate(strip, patch, cv2.TM_CCOEFF_NORMED)
        if right_interior is not None:
            allowed = right_interior[y - 2:y + 3, xlo:xhi + 1]
            scores[allowed == 0] = -1
        _, best, _, (col, row) = cv2.minMaxLoc(scores)
        scores[:, max(0, col - 4):col + 5] = -1
        if best < 0.78 or best - float(scores.max()) < 0.07:
            continue
        xr, yr = xlo + col, y + row - 2
        reverse_patch = gray_right[yr - radius:yr + radius + 1, xr - radius:xr + radius + 1]
        reverse_start = max(radius, xr + min_disparity)
        reverse_end = min(gray_left.shape[1] - radius - 1, xr + max_disparity)
        reverse_strip = gray_left[yr - radius - 2:yr + radius + 3,
                                  reverse_start - radius:reverse_end + radius + 1]
        reverse = cv2.matchTemplate(reverse_strip, reverse_patch, cv2.TM_CCOEFF_NORMED)
        _, reverse_best, _, (reverse_col, reverse_row) = cv2.minMaxLoc(reverse)
        if reverse_best >= 0.78 and abs(reverse_start + reverse_col - x) <= 2 and abs(yr + reverse_row - 2 - y) <= 2:
            matches.append((x, y, xr, yr))
    if len(matches) < 6:
        raise RuntimeError(f"Only {len(matches)} reciprocal stereo matches on the selected target")
    matches = np.asarray(matches)
    disparity = matches[:, 0] - matches[:, 2]
    median = float(np.median(disparity))
    inliers = matches[np.abs(disparity - median) <= max(8, 0.09 * median)]
    if len(inliers) < 6 or len(inliers) < 0.6 * len(matches):
        raise RuntimeError("Selected target matches do not agree on stereo disparity")
    if np.ptp(inliers[:, 0]) < 20 or np.ptp(inliers[:, 1]) < 20:
        raise RuntimeError("Stereo matches do not span the selected target")
    # Use the selected silhouette centroid as the aiming point. Texture
    # density is uneven and the median matched feature can move between lines
    # of text as the jaw occludes the object. Fit disparity only from matches.
    y, x = np.nonzero(mask)
    left_center = np.array([x.mean(), y.mean()])
    support = inliers[:, :2] - left_center
    if (left_center[0] < inliers[:, 0].min() - 12 or left_center[0] > inliers[:, 0].max() + 12
            or left_center[1] < inliers[:, 1].min() - 35 or left_center[1] > inliers[:, 1].max() + 35):
        raise RuntimeError("Stereo features do not support the selected silhouette center")
    design = np.column_stack((support, np.ones(len(inliers))))
    measured_disparity = inliers[:, 0] - inliers[:, 2]
    fit, _, rank, _ = np.linalg.lstsq(design, measured_disparity, rcond=None)
    center_disparity = float(fit[2])
    if (rank < 3 or abs(center_disparity - median) > max(8, 0.09 * median)
            or np.median(np.abs(design @ fit - measured_disparity)) > 4):
        raise RuntimeError("Matched features do not support a consistent center disparity")
    right_center = left_center - [center_disparity, 0.0]
    if not 0 <= right_center[0] < right.shape[1]:
        raise RuntimeError("Projected target center lies outside the right image")
    depth = focal * baseline / center_disparity
    result = left_center, right_center, float(depth), len(inliers)
    return (*result, inliers.reshape(-1, 2, 2)) if return_pairs else result


def measure_fingertips(left, right, intrinsics, baseline, calibrated_tips):
    """Reobserve both calibrated physical landmarks in the current stereo pair."""
    gray = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in (left, right)]
    radius, search = 5, 4
    points = []
    for tip in calibrated_tips:
        projected = []
        for eye in range(2):
            ray = intrinsics @ (tip - [eye * baseline, 0.0, 0.0])
            projected.append(np.rint(ray[:2] / ray[2]).astype(int))
        (lx, ly), (rx, ry) = projected
        h, w = gray[0].shape
        margin = radius + search + 2
        if any(not (margin <= x < w - margin and margin <= y < h - margin)
               for x, y in projected):
            raise RuntimeError("A calibrated fingertip landmark is out of the current stereo view")
        roi = np.zeros(gray[0].shape, np.uint8)
        roi[ly-search:ly+search+1, lx-search:lx+search+1] = 1
        corners = cv2.goodFeaturesToTrack(gray[0], 8, 0.01, 2, mask=roi)
        matches = []
        if corners is not None:
            for x, y in np.rint(corners[:, 0]).astype(int):
                template = gray[0][y-radius:y+radius+1, x-radius:x+radius+1]
                scan = gray[1][y-radius-2:y+radius+3, rx-search-radius:rx+search+radius+1]
                score_map = cv2.matchTemplate(scan, template, cv2.TM_CCOEFF_NORMED)
                _, score, _, (col, row) = cv2.minMaxLoc(score_map)
                xr, yr = rx-search+col, y-2+row
                if score < 0.82 or abs(yr-ry) > search or template.std() < 10:
                    continue
                score_map[:, max(0, col-1):col+2] = -1
                if score - score_map.max() < 0.06:
                    continue
                patch = gray[1][yr-radius:yr+radius+1, xr-radius:xr+radius+1]
                reverse_strip = gray[0][y-radius-2:y+radius+3, lx-search-radius:lx+search+radius+1]
                _, reverse, _, (back_col, back_row) = cv2.minMaxLoc(
                    cv2.matchTemplate(reverse_strip, patch, cv2.TM_CCOEFF_NORMED))
                if reverse >= 0.82 and abs(lx-search+back_col-x) <= 1 and abs(back_row-2) <= 1:
                    distance = np.hypot(x-lx, y-ly) + np.hypot(xr-rx, yr-ry)
                    matches.append((distance, -score, x, y, xr))
        if not matches:
            raise RuntimeError("A physical fingertip landmark could not be matched in the current stereo pair")
        _, _, x, y, xr = min(matches)
        z = intrinsics[0, 0] * baseline / (x - xr)
        points.append(np.linalg.solve(intrinsics, [x, y, 1.0]) * z)
    return np.asarray(points)


def silhouette_depth_pairs(left_mask, right_mask, depth_map, focal, baseline, *, minimum=0.177):
    """Return measured left-depth pixels whose projections land on the right target."""
    py, px = np.nonzero(left_mask & (depth_map >= minimum) & (depth_map <= 0.65))
    depths = depth_map[py, px]
    rx = np.rint(px - focal * baseline / depths).astype(int)
    inside = (rx >= 0) & (rx < right_mask.shape[1])
    supported = inside.copy()
    supported[inside] = right_mask[py[inside], rx[inside]]
    if supported.sum() < max(100, 0.30 * len(depths)):
        raise RuntimeError("Dense target disparities do not project into the right-eye silhouette")
    pairs = np.stack((np.c_[px[supported], py[supported]], np.c_[rx[supported], py[supported]]), axis=1)
    return pairs, depths[supported], len(depths)
