"""Run the full generic RS pick after a model-selected FastSAM bounding box."""

import argparse
from copy import copy
import json
from itertools import count
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import rclpy
from rclpy.time import Time
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
GRASP_SERVO_DIR = HERE.parents[1]
ORANGE_DIR = HERE.parent / "rs_orange_pick"
sys.path.insert(0, str(ORANGE_DIR))
sys.path.insert(0, str(GRASP_SERVO_DIR))

from rs_pick_cycle import OBSERVATION, HAND_EYE, TIP_MM
from segmented_cycle import DEFAULT_HOLD_TORQUE_NM, MIN_OPEN_TARGET, OPEN_TARGET, POSITION_TOLERANCE
from prepare_target import TargetPrep, image_array, synced_frames
from rs_jaw_axis import axis_point_at_depth, jaw_axis_optical, open_jaw_depth_mask, project_axis_point
from stereo_alignment import matched_target_points, measure_fingertips, silhouette_depth_pairs
from terminal_tracking import TerminalTrack
from rs_support_clearance import clearance_at, measured_descent, measured_tip_insertion, path_clearance
from rs_tip_calibration import load_calibrated_tips


def appearance_histogram(image, mask):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[mask]
    # Ignore hue for nearly achromatic pixels, where small noise makes it unstable.
    hue = hsv[:, 0].astype(int) // 15
    saturation = hsv[:, 1].astype(int)
    value = hsv[:, 2].astype(int)
    bins = np.where(saturation >= 60, hue + 4, value // 64)
    histogram = np.bincount(bins, minlength=16).astype(float)
    return histogram / max(1, len(hsv))


def segment_masks(image, model):
    result = model(image, device="cpu", retina_masks=True, imgsz=640,
                   conf=0.25, iou=0.7, verbose=False)[0]
    if result.masks is None:
        raise RuntimeError("FastSAM found no target mask for grasp verification")
    masks = result.masks.data.cpu().numpy() > 0.5
    if masks.shape[1:] != image.shape[:2]:
        masks = np.stack([cv2.resize(m.astype(np.uint8), (image.shape[1], image.shape[0]),
                                      interpolation=cv2.INTER_NEAREST).astype(bool)
                          for m in masks])
    return masks


def target_color_pixels(image, reference, *, right=False):
    hue_weights = reference[4:16]
    neighboring = hue_weights + np.roll(hue_weights, -1)
    first = int(np.argmax(neighboring))
    if neighboring[first] < 0.65:
        return None
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0].astype(int) // 15
    saturation, value = hsv[:, :, 1], hsv[:, :, 2]
    color_evidence = (saturation >= 155) | ((saturation >= 100) & (value >= 125))
    return (((hue == first) | (hue == (first + 1) % 12)) & color_evidence
            & ~open_jaw_depth_mask(image.shape, right=right))


def target_matches(left, right, mask, intrinsics, baseline, reference, *, depth_hint=None, return_pairs=False):
    right_visible = ~open_jaw_depth_mask(right.shape, right=True)
    left_visible = mask & ~open_jaw_depth_mask(left.shape)
    right_color = target_color_pixels(right, reference, right=True)
    left_color = target_color_pixels(left, reference)
    if right_color is not None:
        # For distinctive colors, require actual target-colored pixels in
        # each eye before comparing texture. This rejects the stand and jaw.
        left_visible &= left_color
        right_visible &= right_color
    return matched_target_points(left, right, mask, intrinsics[0, 0], baseline,
                                 depth_hint=depth_hint, feature_mask=left_visible,
                                 right_feature_mask=right_visible, return_pairs=return_pairs)


def target_signature(image, model, reference, *, candidates_only=False):
    """Find the selected object's mask near the gripper."""
    masks = segment_masks(image, model)
    h, w = image.shape[:2]
    region = np.zeros((h, w), dtype=bool)
    view_center = w // 2
    region[max(0, h // 2 - 110):min(h, h // 2 + 111),
           max(0, view_center - 150):min(w, view_center + 151)] = True
    candidates = []
    for index, mask in enumerate(masks):
        area = int(mask.sum())
        if not 250 <= area <= 0.18 * h * w:
            continue
        overlap = int(np.count_nonzero(mask & region))
        score = overlap / max(1, min(area, int(region.sum())))
        if score >= 0.12:
            appearance = float(np.minimum(reference, appearance_histogram(image, mask)).sum())
            if appearance >= 0.55:
                y, x = np.nonzero(mask)
                candidates.append((score * appearance, index, float(x.mean()), float(y.mean()), area))
    ranked = [(np.array([u, v]), area, index, score, masks[index])
              for score, index, u, v, area in sorted(candidates, reverse=True)]
    # A distinctly colored target can remain recognizable when FastSAM
    # merges its shadow with the support or splits it at a foreground jaw.
    visible = target_color_pixels(image, reference)
    if visible is not None:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        visible = cv2.morphologyEx(visible.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(visible, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        color_candidates = []
        for contour in contours:
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(mask, cv2.convexHull(contour), 1)
            mask = mask.astype(bool)
            y, x = np.nonzero(mask)
            if not 250 <= len(x) <= 0.18 * h * w or np.mean(region[y, x]) < 0.12:
                continue
            coverage = float(np.mean(visible[y, x] != 0))
            if coverage >= 0.55:
                color_candidates.append((np.array([x.mean(), y.mean()]), len(x), -1, coverage, mask))
        ranked = sorted(color_candidates, key=lambda candidate: candidate[1] * candidate[3],
                        reverse=True) + ranked
    if not ranked:
        raise RuntimeError("Selected target appearance was not found near the gripper")
    return ranked if candidates_only else ranked[0]


def lift_target_measurement(left, right, model, reference, intrinsics, baseline, *,
                            left_anchor, right_anchor, anchor_area, anchor_depth):
    candidates = target_signature(left, model, reference, candidates_only=True)
    radius = max(22.0, 0.45 * np.sqrt(anchor_area))
    right_region = np.zeros(right.shape[:2], dtype=np.uint8)
    cv2.circle(right_region, tuple(np.rint(right_anchor).astype(int)), int(np.ceil(2 * radius)), 1, -1)
    right_region = right_region.astype(bool)
    candidates = sorted(candidates, key=lambda candidate: np.linalg.norm(candidate[0] - left_anchor))
    for center, area, instance, _, mask in candidates:
        if np.linalg.norm(center - left_anchor) > radius:
            break
        if not 0.45 <= area / anchor_area <= 2.2:
            continue
        try:
            _, right_center, depth, _ = matched_target_points(
                left, right, mask, intrinsics[0, 0], baseline,
                depth_hint=anchor_depth, right_feature_mask=right_region)
        except RuntimeError:
            continue
        if np.linalg.norm(right_center - right_anchor) <= radius:
            return center, right_center, area, instance, depth
    raise RuntimeError("Stereo could not verify the selected target at its expected position between the jaws")


def save_alignment(path, image, center, axis_projection):
    alignment = image.copy()
    target_row = (axis_projection[0], center[1])

    def point(xy):
        return tuple(np.rint(xy).astype(int))

    cv2.line(alignment, point((axis_projection[0], 0)),
             point((axis_projection[0], image.shape[0] - 1)), (255, 255, 0), 2)
    cv2.line(alignment, point(target_row), point(center), (0, 255, 255), 2)
    cv2.drawMarker(alignment, point(center), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)
    cv2.imwrite(str(path), alignment)
    return float(center[0] - axis_projection[0])


def stereo_offsets(output, label, left, right, lpoint, rpoint, depth, intrinsics, baseline):
    tip, axis = jaw_axis_optical(intrinsics, baseline, left.shape)
    point = axis_point_at_depth(tip, axis, depth)
    left_error = save_alignment(output / f"{label}_left.jpg", left, lpoint,
                                project_axis_point(point, intrinsics))
    right_error = save_alignment(output / f"{label}_right.jpg", right, rpoint,
                                 project_axis_point(point, intrinsics, baseline))
    return left_error, right_error


def stereo_calibration(cycle, shape):
    left_info = cycle.feedback("left_info", age=2.0)
    right_info = cycle.feedback("right_info", age=2.0)
    scale_x = shape[1] / left_info.width
    scale_y = shape[0] / left_info.height
    intrinsics = np.diag([scale_x, scale_y, 1.0]) @ np.asarray(left_info.k).reshape(3, 3)
    baseline = -right_info.p[3] / right_info.p[0]
    if not 0.02 <= baseline <= 0.15:
        raise RuntimeError("Invalid rectified wrist-camera baseline")
    return intrinsics, baseline


class CorrectionProgress:
    """Stop repeated moves only when the measured lateral offset stops improving."""

    def __init__(self):
        self.best = float("inf")
        self.without_progress = 0

    def observe(self, error_m):
        if self.best - error_m >= 0.001:
            self.best = error_m
            self.without_progress = 0
        else:
            self.without_progress += 1
        if self.without_progress >= 5:
            raise RuntimeError("Repeated stand-off retreat did not increase the measured target depth")


class StandoffMatchError(RuntimeError):
    pass


def projected_target_mask(track, shape):
    scale = track.seed_depth / track.depth
    offset = track.centers[0] - scale * track.seed_center
    transform = np.column_stack((scale * np.eye(2), offset))
    return cv2.warpAffine(track.seed_mask, transform, shape[1::-1],
                          flags=cv2.INTER_NEAREST).astype(bool)


def replenish_track(track, left, right, intrinsics, baseline, reference):
    """Add stereo-confirmed points without changing the tracked target center."""
    if len(track.pairs) >= 16:
        return 0
    mask = projected_target_mask(track, left.shape)
    if mask.sum() < 250:
        return 0
    try:
        left_center, right_center, _, _, candidates = target_matches(
            left, right, mask, intrinsics, baseline, reference, depth_hint=track.depth,
            return_pairs=True)
    except RuntimeError:
        return 0
    if np.max(np.abs(np.asarray([left_center, right_center]) - track.centers)) > 8.0:
        return 0
    # Test new points against the disparity of the established tracks.
    # Replenishment never moves the center or discards surviving anchors.
    disparity = track.pairs[:, 0, 0] - track.pairs[:, 1, 0]
    median = float(np.median(disparity))
    candidates = candidates[abs(candidates[:, 0, 0] - candidates[:, 1, 0] - median) <= 6.0]
    added = []
    for pair in candidates:
        if min(np.linalg.norm(track.pairs[:, 0] - pair[0], axis=1)) >= 5.0:
            added.append(pair)
        if len(added) + len(track.pairs) >= 32:
            break
    if added:
        track.pairs = np.concatenate((track.pairs, np.asarray(added, dtype=np.float32)))
    return len(added)


def reanchor_stereo_track(cycle, track, model, label, reference, *, prefer_fused=False):
    left, right, depth_map, stereo_depth = synced_frames(cycle, require_stereo_depth=True)
    intrinsics, baseline = stereo_calibration(cycle, left.shape)
    pose = camera_pose(cycle)
    warp, _ = track.view_warps(intrinsics, track.camera_pose, pose)
    projected = cv2.warpPerspective(projected_target_mask(track, left.shape).astype(np.uint8),
                                    warp, left.shape[1::-1], flags=cv2.INTER_NEAREST).astype(bool)
    point = np.linalg.solve(intrinsics, [*track.centers[0], 1.0]) * track.depth
    predicted = (np.linalg.solve(pose, track.camera_pose) @ [*point, 1.0])[:3]
    anticipated = float(predicted[2])
    if not np.isfinite(predicted).all() or anticipated <= 0:
        raise RuntimeError("Predicted target is outside usable stereo geometry")
    expected_center = project_axis_point(predicted, intrinsics)
    masks = segment_masks(left, model)

    def overlap(candidate):
        return np.count_nonzero(candidate & projected) / max(1, np.count_nonzero(candidate | projected))

    def report(source, center, depth):
        shift = np.asarray(center) - expected_center
        print(f"{label}: {source} depth measured {depth * 1000:.1f} mm, "
              f"predicted {anticipated * 1000:.1f} mm, delta {(depth - anticipated) * 1000:+.1f} mm; "
              f"center delta [{shift[0]:+.1f}, {shift[1]:+.1f}] px "
              f"(distance {np.linalg.norm(shift):.1f} px)", flush=True)
        return float(np.linalg.norm(shift))

    mask = max(masks, key=overlap)
    pairs = None
    if not prefer_fused and overlap(mask) >= 0.45:
        try:
            lp, rp, depth, pairs = seed_from_dense_silhouettes(
                left, right, model, mask, stereo_depth, intrinsics, baseline)
        except RuntimeError:
            try:
                lp, rp, depth, pairs = seed_from_stereo_support(
                    left, right, mask, depth_map, stereo_depth, intrinsics, baseline, minimum=0.177)
            except RuntimeError as exc:
                print(f"{label}: stereo reanchor unavailable ({exc})", flush=True)
        if pairs is not None:
            center_error = report("Stereo candidate", lp, depth)
            if abs(depth - anticipated) > 0.035 or center_error > 24:
                pairs = None
    if pairs is None:
        # A different visible face can move the measured center away from
        # the projected one. Recheck appearance and raw stereo support
        # across a larger search area before replacing the old anchor.
        try:
            lp, rp, depth, mask, pixels, _ = localize_fused_face(
                left, depth_map, stereo_depth, masks, intrinsics, baseline, reference,
                projected, anticipated, search_radius_px=64)
        except RuntimeError:
            print(f"{label}: fused reanchor found no verified candidate; "
                  f"predicted depth {anticipated * 1000:.1f} mm, "
                  f"predicted center [{expected_center[0]:.1f}, {expected_center[1]:.1f}] px",
                  flush=True)
            raise
        report("Validated fused face", lp, depth)
        anchors = (mask & (stereo_depth >= 0.150) & (abs(stereo_depth - depth) <= 0.025))
        pairs = np.empty((0, 2, 2), dtype=np.float32)
        try:
            measured, _, _ = silhouette_depth_pairs(
                anchors, ~open_jaw_depth_mask(right.shape, right=True), stereo_depth,
                intrinsics[0, 0], baseline, minimum=0.150)
            pairs = silhouette_track_points(left, anchors, measured)
        except RuntimeError:
            pass
        print(f"{label}: reanchored the visible fused face using {pixels} depth pixels and "
              f"{len(pairs)} tracked stereo points", flush=True)
    else:
        print(f"{label}: stereo reanchored with {len(pairs)} points", flush=True)
    track.frames = track.gray_pair(left, right)
    track.pairs = pairs.astype(np.float32)
    track.centers = np.array([lp, rp])
    track.seed_center = lp.copy()
    track.seed_mask = mask.astype(np.uint8)
    track.seed_depth = track.depth = depth
    track.seed_bbox_size = np.array(cv2.boundingRect(track.seed_mask)[2:])
    track.camera_pose = pose
    return left, right, mask, intrinsics, baseline, lp, rp, depth, len(pairs)


def localize_fused_face(left, fused, stereo, masks, intrinsics, baseline, reference, projected, hint,
                        *, search_radius_px=32):
    radius = max(1, round(search_radius_px * left.shape[1] / 960))
    width = 2 * radius + 1
    search = cv2.dilate(projected.astype(np.uint8), np.ones((width, width), np.uint8)).astype(bool)
    usable = search & ~open_jaw_depth_mask(left.shape) & np.isfinite(fused) & (fused >= 0.150)
    if hint is not None:
        usable &= abs(fused - hint) <= 0.070
    candidates = []
    appearance_pixels = target_color_pixels(left, reference)
    predicted_area = np.count_nonzero(projected)
    for mask in masks:
        if appearance_pixels is not None:
            # A segmentation can merge a visible face with the tabletop.
            # Use the target-colored part as the new anchor in that case.
            mask = mask & appearance_pixels
        elif mask.sum() > 2.2 * predicted_area:
            continue
        region = mask & usable
        if region.sum() < 150 or region.sum() < 0.25 * mask.sum():
            continue
        similarity = np.minimum(appearance_histogram(left, region), reference).sum()
        if similarity < 0.40:
            continue
        raw_region = region & (stereo >= 0.150)
        if np.count_nonzero(raw_region) < 20:
            continue
        # Seed layers with measured stereo ranges. The median of the entire
        # fused face can land on a different surface after wrist rotation.
        for anchor_depth in np.quantile(stereo[raw_region], [0.20, 0.50, 0.80]):
            layer = region & (abs(fused - anchor_depth) <= 0.025)
            anchored = raw_region & layer & (abs(stereo - anchor_depth) <= 0.025)
            pixels = np.count_nonzero(layer)
            raw_pixels = np.count_nonzero(anchored)
            if pixels >= 150 and raw_pixels >= 20:
                depth = float(np.median(fused[layer]))
                score = similarity * np.sqrt(pixels * raw_pixels)
                candidates.append((score, mask, layer, depth))
    if not candidates:
        raise RuntimeError("No visible fused face matches the target and its raw stereo anchors")
    _, mask, layer, depth = max(candidates, key=lambda sample: sample[0])
    y, x = np.nonzero(layer)
    lp = np.array([np.median(x), np.median(y)])
    rp = lp - [intrinsics[0, 0] * baseline / depth, 0.]
    return lp, rp, depth, mask, len(x), int(np.count_nonzero(layer & (stereo < 0.150)))


def measure_standoff(cycle, model, reference, output, tracked=None):
    if tracked is not None:
        track = tracked[0]
        for _ in range(3):
            left, right, _, _ = synced_frames(cycle, require_depth=False)
            intrinsics, baseline = stereo_calibration(cycle, left.shape)
            try:
                pose = camera_pose(cycle)
                (lpoint, rpoint), depth, inliers = track.reproject(
                    left, right, intrinsics, track.camera_pose, pose)
                track.camera_pose = pose
                added = replenish_track(track, left, right, intrinsics, baseline, reference)
                if added:
                    print(f"Stand-off stereo refresh: added {added} points to {inliers} retained pairs", flush=True)
                return left, right, None, intrinsics, baseline, lpoint, rpoint, depth, inliers + added
            except RuntimeError as exc:
                reason = str(exc)
                cv2.imwrite(str(output / "standoff_left.jpg"), left)
                cv2.imwrite(str(output / "standoff_right.jpg"), right)
        for _ in range(3):
            try:
                return reanchor_stereo_track(cycle, track, model, "Stand-off", reference)
            except RuntimeError as exc:
                reanchor_reason = str(exc)
        raise StandoffMatchError(
            f"Geometric stand-off tracking failed: {reason}; stereo reanchor failed: {reanchor_reason}")

    for _ in range(3):
        left, right, depth_map, raw = synced_frames(cycle, require_stereo_depth=True)
        cv2.imwrite(str(output / "standoff_left.jpg"), left)
        cv2.imwrite(str(output / "standoff_right.jpg"), right)
        intrinsics, baseline = stereo_calibration(cycle, left.shape)
        try:
            candidates = target_signature(left, model, reference, candidates_only=True)
        except RuntimeError as exc:
            reason = str(exc)
            continue
        for _, _, _, _, mask in candidates[:3]:
            feature_mask = mask & ~open_jaw_depth_mask(depth_map.shape)
            samples = depth_map[feature_mask]
            samples = samples[np.isfinite(samples) & (samples >= 0.177) & (samples <= 0.45)]
            # Below the dense depth range, the selected target can still be
            # reobserved by reciprocal stereo matches for an upward recovery.
            hint = float(np.median(samples)) if samples.size >= 20 else None
            try:
                lpoint, rpoint, depth, count = target_matches(
                    left, right, mask, intrinsics, baseline, reference, depth_hint=hint)
            except RuntimeError as exc:
                reason = str(exc)
                try:
                    lpoint, rpoint, depth, mask, count, _ = localize_fused_face(
                        left, depth_map, raw, segment_masks(left, model), intrinsics, baseline,
                        reference, mask, hint)
                except RuntimeError as fused_error:
                    reason = f"{exc}; {fused_error}"
                    continue
            break
        else:
            continue
        return left, right, mask, intrinsics, baseline, lpoint, rpoint, depth, count
    else:
        raise StandoffMatchError(f"No reliable stereo match at stand-off after three fresh frames: {reason}")


def standoff_error(measurement):
    left, _, _, intrinsics, baseline, lpoint, rpoint, depth, _ = measurement
    tip, axis = jaw_axis_optical(intrinsics, baseline, left.shape)
    point = axis_point_at_depth(tip, axis, depth)
    offsets = (lpoint[0] - project_axis_point(point, intrinsics)[0],
               rpoint[0] - project_axis_point(point, intrinsics, baseline)[0])
    return float(np.mean(offsets))


def execute_standoff_steps(cycle, model, reference, output, motion, guard, tracked):
    """Follow the checked stand-off path with fresh stereo between small moves."""
    delta = np.asarray(motion["delta_base_m"], dtype=float)
    target = np.asarray(motion["target_base_m"], dtype=float)
    cycle.sync()
    pose = cycle.end_pose().translation
    start = np.array([pose.x, pose.y, pose.z])
    distance = float(np.linalg.norm(delta))
    if (not np.isfinite([delta, target]).all() or distance < 0.001
            or np.linalg.norm(start + delta - target) > 0.006):
        raise RuntimeError("Stand-off preview expired or is outside its motion bounds")
    end_clearance = path_clearance(guard, start, target - start)
    step_limit = 0.028 if end_clearance >= 0.065 else 0.012
    steps = int(np.ceil(distance / (step_limit - 0.001)))
    track = tracked[0]
    for index in range(steps):
        cycle.sync()
        pose = cycle.end_pose().translation
        position = np.array([pose.x, pose.y, pose.z])
        waypoint = start + (target - start) * ((index + 1) / steps)
        move = waypoint - position
        length = float(np.linalg.norm(move))
        if length > step_limit:
            # Retain the checked path direction when the preceding short
            # trajectory undershot its waypoint.
            move *= step_limit / length
        observation = None
        if length >= 0.001:
            clearance = path_clearance(guard, position, move)
            feedback = MovingStereoFeedback(cycle, track, reference)
            cycle.move_terminal_step(move, max_distance=step_limit, clearance=clearance,
                                     on_feedback=feedback)
            observation = feedback.at_endpoint()
        cycle.sync()
        if observation is None:
            left, right, _, _, _, _, _, depth, inliers = measure_standoff(
                cycle, model, reference, output, tracked)
        else:
            left, right, _, _, _, _, _, depth, inliers = observation
            print("Pre-approach: reused measured stereo from motion", flush=True)
        print(f"Pre-approach {index + 1}/{steps}: {inliers} tracked stereo pairs, "
              f"depth {depth * 1000:.1f} mm", flush=True)
        cv2.imwrite(str(output / f"pre_approach_{index + 1:02d}_left.jpg"), left)
        cv2.imwrite(str(output / f"pre_approach_{index + 1:02d}_right.jpg"), right)


def align_at_standoff(cycle, model, reference, output, guard, *, tracked=None):
    retreat_progress = CorrectionProgress()
    retreating = False
    unmatched_lifts = 0
    moving_observation = None
    for step in count():
        try:
            if moving_observation is not None and abs(standoff_error(moving_observation)) > 14.0:
                measurements = [moving_observation]
                print("Stand-off correction: reused measured stereo from motion", flush=True)
            else:
                measurements = [measure_standoff(cycle, model, reference, output, tracked)]
            moving_observation = None
            if abs(standoff_error(measurements[0])) <= 14.0:
                measurements.extend(measure_standoff(cycle, model, reference, output, tracked) for _ in range(2))
        except StandoffMatchError:
            if unmatched_lifts >= 2:
                raise
            cycle.sync()
            retreat = [0.0, 0.0, 0.012]
            print("Stand-off recovery: lift 12 mm to reobserve the occluded target", flush=True)
            cycle.move_terminal_step(retreat)
            unmatched_lifts += 1
            continue
        measurement = sorted(measurements, key=standoff_error)[len(measurements) // 2]
        left, right, mask, intrinsics, baseline, lpoint, rpoint, depth, inliers = measurement
        if not 0.120 <= depth <= 0.30:
            raise RuntimeError(f"Target depth {depth:.3f} m outside the checked stand-off recovery range")
        left_error, right_error = stereo_offsets(output, f"standoff_{step:02d}", left, right,
                                                 lpoint, rpoint, depth, intrinsics, baseline)
        error = max(abs(left_error), abs(right_error))
        print(f"Stand-off {step}: {inliers} stereo inliers, depth {depth:.3f} m, "
              f"left {left_error:+.1f} px, right {right_error:+.1f} px", flush=True)
        cycle.sync()
        pose = cycle.end_pose().translation
        position = [pose.x, pose.y, pose.z]
        if depth < 0.185 or (retreating and depth < 0.200):
            retreating = True
            retreat_progress.observe(0.200 - depth)
            retreat = [0.0, 0.0, 0.012]
            print(f"Stand-off recovery: lift 12 mm from measured depth {depth * 1000:.1f} mm", flush=True)
            cycle.move_terminal_step(retreat)
            continue
        if retreating:
            retreating = False
            retreat_progress = CorrectionProgress()
        if error <= 14.0:
            clearance = path_clearance(guard, position, [0.0, 0.0, 0.0])
            print(f"Aligned stand-off clearance: {clearance * 1000:.1f} mm", flush=True)
            if tracked is not None:
                track = tracked[0]
                size = track.seed_bbox_size * (tracked[2] / depth)
                x, y = np.maximum(0, np.floor(lpoint - size / 2)).astype(int)
                w, h = np.minimum(np.ceil(size), np.array(left.shape[1::-1]) - [x, y]).astype(int)
                return (int(x), int(y), int(w), int(h)), depth
            return cv2.boundingRect(mask.astype(np.uint8)), depth
        if left_error * right_error < 0 and min(abs(left_error), abs(right_error)) > 14.0:
            raise RuntimeError("Stereo views disagree on the horizontal correction direction")
        tip, axis = jaw_axis_optical(intrinsics, baseline, left.shape)
        desired_x = axis_point_at_depth(tip, axis, depth)[0]
        measured_x = depth * (lpoint[0] - intrinsics[0, 2]) / intrinsics[0, 0]
        horizontal = camera_horizontal(cycle)
        clearance = path_clearance(guard, position, [0.0, 0.0, 0.0])
        edge = min(lpoint[0], rpoint[0], left.shape[1] - max(lpoint[0], rpoint[0]))
        fast_correction = (tracked is not None and depth >= 0.220 and clearance >= 0.065
                           and edge >= 80 and inliers >= 12 and left_error * right_error > 0)
        max_step = 0.018 if fast_correction else 0.006
        amount = float(np.clip(0.65 * (measured_x - desired_x), -max_step, max_step))
        shift = horizontal * amount
        clearance = path_clearance(guard, position, [*shift, 0.0])
        print(f"Horizontal step {amount * 1000:+.1f} mm; estimated clearance {clearance * 1000:.1f} mm",
              flush=True)
        feedback = MovingStereoFeedback(cycle, tracked[0], reference) if tracked is not None else None
        cycle.move_terminal_step([*shift, 0.0], max_distance=max_step, clearance=clearance,
                                 on_feedback=feedback)
        if feedback is not None:
            moving_observation = feedback.at_endpoint()



def camera_pose(cycle, transform=None):
    pose = cycle.end_pose() if transform is None else transform
    q, t = pose.rotation, pose.translation
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    transform[:3, 3] = [t.x, t.y, t.z]
    handeye = np.eye(4)
    handeye[:3] = np.asarray(json.loads(HAND_EYE.read_text())["T"])[:3]
    return transform @ handeye


def camera_horizontal(cycle):
    camera_rotation = np.asarray(json.loads(HAND_EYE.read_text())["T"])[:3, :3]
    origin = cycle.end_pose().rotation
    base_from_end = Rotation.from_quat([origin.x, origin.y, origin.z, origin.w]).as_matrix()
    horizontal = (base_from_end @ camera_rotation[:, 0])[:2]
    if np.linalg.norm(horizontal) < 0.5:
        raise RuntimeError("Camera horizontal direction has insufficient projection onto the tabletop")
    return horizontal / np.linalg.norm(horizontal)


def seed_from_dense_silhouettes(left, right, model, left_mask, depth_map, intrinsics, baseline, *, minimum=0.177):
    x, y, w, h = cv2.boundingRect(left_mask.astype(np.uint8))
    valid = left_mask & (depth_map >= minimum) & (depth_map <= 0.65)
    if valid.sum() < 100:
        raise RuntimeError("Target silhouette has too little measured depth")
    shift = intrinsics[0, 0] * baseline / np.median(depth_map[valid])
    region = np.zeros(left_mask.shape, dtype=bool)
    x0 = max(0, round(x - shift))
    region[y:y+h, x0:x0+w] = True
    masks = segment_masks(right, model)
    right_mask = max(masks, key=lambda m: (m & region).sum() / max(1, (m | region).sum()))
    overlap = int((right_mask & region).sum())
    if overlap < 0.30 * w * h or overlap < 0.55 * right_mask.sum():
        raise RuntimeError("No independent right-eye silhouette matches the tracked target")
    pairs, depths, _ = silhouette_depth_pairs(
        left_mask & ~open_jaw_depth_mask(left.shape),
        right_mask & ~open_jaw_depth_mask(right.shape, right=True),
        depth_map, intrinsics[0, 0], baseline, minimum=minimum)
    selected = silhouette_track_points(left, left_mask, pairs)
    yy, xx = np.nonzero(left_mask)
    lp = np.array([xx.mean(), yy.mean()])
    depth = float(np.median(depths))
    rp = lp - [intrinsics[0, 0] * baseline / depth, 0.0]
    print(f"Geometric seed from stereo silhouettes: {len(selected)} trackable points "
          f"within {len(pairs)} verified depth pixels", flush=True)
    return lp, rp, depth, selected


def silhouette_track_points(left, mask, pairs):
    visible = np.zeros(mask.shape, dtype=np.uint8)
    visible[pairs[:, 0, 1], pairs[:, 0, 0]] = 1
    gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    features = cv2.goodFeaturesToTrack(gray, 64, 0.004, 5, mask=visible)
    if features is None:
        raise RuntimeError("Verified silhouette has no trackable image features")
    keys = np.rint(features[:, 0]).astype(int)
    pair_by_pixel = {tuple(pair[0]): pair for pair in pairs}
    selected = np.asarray([pair_by_pixel[tuple(key)] for key in keys if tuple(key) in pair_by_pixel])
    if len(selected) < 6 or min(np.ptp(selected[:, 0], axis=0)) < 16:
        raise RuntimeError("Features do not span the verified stereo silhouette")
    return selected


def seed_from_stereo_support(left, right, mask, fused, stereo, intrinsics, baseline, *, minimum):
    # Stereo-only pixels have passed the matcher’s left/right consistency
    # check. Use them even when right-eye instance segmentation is occluded.
    visible = mask & ~open_jaw_depth_mask(left.shape)
    right_visible = ~open_jaw_depth_mask(right.shape, right=True)
    focal_baseline = intrinsics[0, 0] * baseline
    pairs, depths, _ = silhouette_depth_pairs(
        visible, right_visible, stereo, intrinsics[0, 0], baseline, minimum=minimum)
    depth = float(np.median(depths))
    # Reject pixels from other surfaces before fitting points and using the
    # interpolated map to recover the visible target outline.
    tolerance = 0.012
    keep = abs(depths - depth) <= tolerance
    if keep.sum() < max(100, 0.5 * len(depths)):
        raise RuntimeError("Measured stereo points do not agree on a target surface")
    pairs = pairs[keep]
    selected = silhouette_track_points(left, visible, pairs)
    supported = np.zeros(mask.shape, dtype=np.uint8)
    supported[pairs[:, 0, 1], pairs[:, 0, 0]] = 1
    region = visible & (abs(fused - depth) <= tolerance)
    _, labels = cv2.connectedComponents(region.astype(np.uint8))
    components = np.unique(labels[supported.astype(bool)])
    components = components[components > 0]
    outline = np.isin(labels, components)
    yy, xx = np.nonzero(outline)
    if not len(xx):
        raise RuntimeError("Fused outline has no connection to measured stereo points")
    lp = np.array([xx.mean(), yy.mean()])
    rp = lp - [focal_baseline / depth, 0.0]
    filled = np.count_nonzero(outline & (stereo <= 0))
    print(f"Geometric seed without right segmentation: {len(selected)} trackable points, "
          f"{len(pairs)} stereo pixels, {filled} interpolated outline pixels", flush=True)
    return lp, rp, depth, selected


def seed_terminal_track(left, right, model, reference, intrinsics, baseline, *, bbox=None, depth_map=None):
    if bbox is None:
        candidates = target_signature(left, model, reference, candidates_only=True)
    else:
        x, y, w, h = bbox
        roi = np.zeros(left.shape[:2], dtype=bool)
        roi[y:y+h, x:x+w] = True
        # Use the handoff's tracked identity to constrain the fresh segmentation.
        candidates = []
        for mask in segment_masks(left, model):
            overlap = int(np.count_nonzero(mask & roi))
            area = int(mask.sum())
            if overlap >= 0.30 * w * h and overlap >= 0.65 * area:
                candidates.append((None, area, None, overlap / (w*h + area - overlap), mask))
        candidates.sort(key=lambda candidate: candidate[3], reverse=True)
        if not candidates:
            raise RuntimeError("No segmentation agrees with the coarse stereo handoff")

    for _, area, _, _, mask in candidates[:3]:
        try:
            lp, rp, depth, _, pairs = target_matches(
                left, right, mask, intrinsics, baseline, reference, return_pairs=True)
        except RuntimeError as exc:
            reason = str(exc)
            if depth_map is None:
                continue
            try:
                lp, rp, depth, pairs = seed_from_dense_silhouettes(
                    left, right, model, mask, depth_map, intrinsics, baseline)
            except RuntimeError as dense_exc:
                reason = f"{exc}; dense stereo seed: {dense_exc}"
                continue
        track = TerminalTrack(left, right, (lp, rp), pairs, intrinsics[0, 0], baseline, depth)
        track.seed_mask = mask.astype(np.uint8)
        track.seed_center = track.centers[0].copy()
        track.seed_depth = depth
        track.seed_bbox_size = np.array(cv2.boundingRect(track.seed_mask)[2:])
        return track, area
    raise RuntimeError(reason)


class TerminalTrackingError(RuntimeError):
    pass


def observe_fused_target(cycle, model, reference, tracked, *, frame_output=None):
    left, right, fused, stereo = synced_frames(cycle, require_stereo_depth=True)
    if frame_output is not None:
        for eye, frame in (("left", left), ("right", right)):
            cv2.imwrite(str(frame_output.with_name(f"{frame_output.name}_{eye}.jpg")), frame)
    intrinsics, baseline = stereo_calibration(cycle, left.shape)
    pose = camera_pose(cycle)
    jaw_mask = open_jaw_depth_mask(left.shape)
    visible_face = None
    if tracked is None:
        _, _, _, _, mask = target_signature(left, model, reference)
    else:
        track = tracked[0]
        warp, _ = track.view_warps(intrinsics, track.camera_pose, pose)
        projected = cv2.warpPerspective(projected_target_mask(track, left.shape).astype(np.uint8),
                                        warp, left.shape[1::-1], flags=cv2.INTER_NEAREST).astype(bool)
        if frame_output is not None:
            _, right_warp = track.view_warps(intrinsics, track.camera_pose, pose)
            disparity = track.focal_baseline / track.depth
            shift = np.array([[1., 0., -disparity], [0., 1., 0.], [0., 0., 1.]])
            projected_right = cv2.warpPerspective(projected_target_mask(track, left.shape).astype(np.uint8),
                                                  right_warp @ shift, right.shape[1::-1],
                                                  flags=cv2.INTER_NEAREST).astype(bool)
            for eye, silhouette, jaws, divider in (
                    ("left", projected, jaw_mask, 0.62),
                    ("right", projected_right, open_jaw_depth_mask(right.shape, right=True), 0.40)):
                split = round(divider * jaws.shape[1])
                covered = silhouette & jaws
                print(f"{frame_output.name}: {eye} eye overlaps jaw masks by "
                      f"{covered[:, :split].sum()}/{covered[:, split:].sum()} px (left/right jaws)", flush=True)

        def overlap(mask):
            return np.count_nonzero(projected & mask) / max(1, np.count_nonzero(projected | mask))

        masks = segment_masks(left, model)
        mask = max(masks, key=overlap)
        point = np.linalg.solve(intrinsics, [*track.centers[0], 1.0]) * track.depth
        expected_depth = (np.linalg.solve(pose, track.camera_pose) @ [*point, 1.0])[2]
        if track.depth <= 0.215:
            visible_prediction = projected & ~jaw_mask
            depth_band = (visible_prediction & np.isfinite(fused) & (fused >= 0.150)
                          & (abs(fused - expected_depth) <= 0.035))
            face_candidates = [segment & depth_band for segment in masks
                               if np.count_nonzero(segment & visible_prediction) >= 0.55 * segment.sum()]
            visible_face = max(face_candidates, key=np.count_nonzero, default=None)
            if visible_face is not None and np.count_nonzero(visible_face) < 100:
                visible_face = None
        if visible_face is None and overlap(mask) < 0.45:
            if frame_output is not None:
                np.savez_compressed(frame_output.with_suffix(".npz"), fused=fused, stereo=stereo,
                                    projected=projected, mask=mask, expected_depth_m=expected_depth)
            lp, rp, depth, mask, pixels, filled = localize_fused_face(
                left, fused, stereo, masks, intrinsics, baseline, reference, projected, expected_depth,
                search_radius_px=64)
            track.frames = track.gray_pair(left, right)
            track.pairs = np.empty((0, 2, 2), dtype=np.float32)
            track.centers = np.array([lp, rp])
            track.depth = track.seed_depth = depth
            track.seed_center = lp.copy()
            track.seed_mask = mask.astype(np.uint8)
            track.seed_bbox_size = np.array(cv2.boundingRect(track.seed_mask)[2:])
            track.camera_pose = pose
            print(f"Terminal fused reanchor at {depth * 1000:.1f} mm with {pixels} face pixels "
                  "and agreeing raw stereo anchors", flush=True)
            return left, right, intrinsics, baseline, (track, int(mask.sum()), depth), pixels, filled

    def binocular_observation(fused_depth=None, pixels=0, filled=0):
        if tracked is None:
            raise RuntimeError("Fused depth cannot initialize the target center")
        try:
            _, stereo_depth, inliers = track.reproject(left, right, intrinsics, track.camera_pose, pose)
        except RuntimeError:
            lp, rp, stereo_depth, inliers, pairs = target_matches(
                left, right, mask, intrinsics, baseline, reference,
                depth_hint=track.depth, return_pairs=True)
            track.frames = track.gray_pair(left, right)
            track.pairs = pairs.astype(np.float32)
            track.centers = np.array([lp, rp])
            track.seed_mask = mask.astype(np.uint8)
            track.seed_center = lp.copy()
            track.seed_depth = stereo_depth
        track.camera_pose = pose
        replenish_track(track, left, right, intrinsics, baseline, reference)
        # A tiny fused fragment can be a background surface at a different
        # distance from the binocular features that establish target identity.
        depth = (fused_depth if fused_depth is not None and abs(fused_depth - stereo_depth) <= 0.025
                 else stereo_depth)
        track.depth = depth
        area = int(mask.sum())
        print(f"Fused layer covers {pixels / area:.0%} of target; "
              f"kept center from {inliers} stereo pairs at {stereo_depth * 1000:.1f} mm", flush=True)
        return left, right, intrinsics, baseline, (track, area, depth), pixels, filled

    visible = visible_face if visible_face is not None else mask & ~jaw_mask
    valid = visible & np.isfinite(fused) & (fused >= 0.150) & (fused <= 0.30)
    if valid.sum() < 100:
        return binocular_observation()
    # Use a current depth layer inside the observed silhouette; prevent pixels
    # from the support or adjacent surfaces from moving the tracking center.
    median_depth = float(np.median(fused[valid]))
    layer = valid & (abs(fused - median_depth) <= 0.025)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(layer.astype(np.uint8))
    if count == 1 or stats[1:, cv2.CC_STAT_AREA].max() < 100:
        return binocular_observation()
    contour = labels == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    depth = float(np.median(fused[contour]))
    yy, xx = np.nonzero(contour)
    area = int(mask.sum())
    filled = int(np.count_nonzero(contour & (stereo <= 0)))
    if visible_face is not None:
        # The centroid of a surviving face can move just because more of the
        # box is hidden. Measure a local offset around the face and apply it
        # to the projected grasp center, preserving the face-to-center offset.
        lp = cv2.perspectiveTransform(track.centers[0].reshape(1, 1, 2), warp)[0, 0]
        window = cv2.dilate(contour.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool)
        projected_local = projected & window & ~jaw_mask
        if np.count_nonzero(projected_local) >= len(xx):
            local_y, local_x = np.nonzero(projected_local)
            lp += np.clip([xx.mean() - local_x.mean(), yy.mean() - local_y.mean()], -6.0, 6.0)
        if not np.isfinite(lp).all() or not (0 <= lp[0] < left.shape[1] and 0 <= lp[1] < left.shape[0]):
            raise RuntimeError("Tracked box center left the camera frame")
        mask = projected
        area = int(mask.sum())
        print(f"Tracking visible box face: {len(xx)} fused pixels at {depth * 1000:.1f} mm", flush=True)
    elif len(xx) < 0.18 * area:
        # Close to the depth floor, the connected layer may contain only
        # a sliver. Prefer stereo when it can still verify the center.
        try:
            return binocular_observation(depth, len(xx), filled)
        except RuntimeError as stereo_error:
            if tracked is None:
                raise
            point = np.linalg.solve(intrinsics, [*track.centers[0], 1.0]) * track.depth
            expected_depth = (np.linalg.solve(pose, track.camera_pose) @ [*point, 1.0])[2]
            supported = np.count_nonzero(contour & projected) / len(xx)
            if supported < 0.70 or abs(depth - expected_depth) > 0.035:
                raise RuntimeError("Fused layer does not match the tracked target") from stereo_error
            predicted_center = cv2.perspectiveTransform(
                track.centers[0].reshape(1, 1, 2), warp)[0, 0]
            projected_y, projected_x = np.nonzero(projected)
            mask_y, mask_x = np.nonzero(mask)
            shift = (np.array([np.median(mask_x), np.median(mask_y)])
                     - np.array([np.median(projected_x), np.median(projected_y)]))
            if not np.isfinite(predicted_center).all() or np.max(np.abs(shift)) > 18:
                raise RuntimeError("Fused target silhouette shifted away from its projection") from stereo_error
            lp = predicted_center + shift
            print(f"Continuing from fused layer at {depth * 1000:.1f} mm: "
                  f"{len(xx)} target pixels, {supported:.0%} inside the tracked silhouette", flush=True)
    else:
        lp = np.array([xx.mean(), yy.mean()])
    # The right projection is for overlays only. Never seed temporal stereo
    # tracking with disparities derived from interpolated pixels.
    rp = lp - [intrinsics[0, 0] * baseline / depth, 0.0]
    pairs = np.empty((0, 2, 2), dtype=np.float32)
    try:
        measured, _, _ = silhouette_depth_pairs(
            contour, ~open_jaw_depth_mask(right.shape, right=True), stereo,
            intrinsics[0, 0], baseline, minimum=0.150)
        pairs = silhouette_track_points(left, contour, measured)
    except RuntimeError:
        pass

    if tracked is None:
        track = TerminalTrack(left, right, (lp, rp), pairs, intrinsics[0, 0], baseline, depth)
    else:
        track.frames = track.gray_pair(left, right)
        track.pairs = pairs.astype(np.float32)
        track.centers = np.array([lp, rp])
        track.depth = depth
    track.seed_mask = mask.astype(np.uint8)
    track.seed_center = lp.copy()
    track.seed_depth = depth
    track.camera_pose = pose
    return left, right, intrinsics, baseline, (track, area, depth), len(xx), filled


def terminal_feedback(cycle, model, reference, output, label, tracked):
    for attempt in range(3):
        try:
            left, right, intrinsics, baseline, tracked, pixels, filled = observe_fused_target(
                cycle, model, reference, tracked, frame_output=output / f"{label}_sample_{attempt + 1}")
            break
        except RuntimeError as exc:
            reason = str(exc)
            print(f"{label}: fused tracking attempt {attempt + 1} failed ({reason})", flush=True)
    else:
        raise TerminalTrackingError(f"Final approach lost fused target tracking: {reason}")

    track = tracked[0]
    errors = stereo_offsets(output, label, left, right, *track.centers, track.depth, intrinsics, baseline)
    print(f"{label}: fused depth {track.depth * 1000:.1f} mm, "
          f"{pixels} target pixels ({filled} interpolated), left offset {errors[0]:+.1f} px", flush=True)
    return errors, track.depth, intrinsics[0, 0], tracked


class MovingStereoFeedback:
    """Consume new synchronized images while the trajectory action is active."""

    def __init__(self, cycle, track, reference):
        self.cycle = cycle
        self.track = track
        self.reference = reference
        self.last_stamp = cycle.get_clock().now().nanoseconds
        self.updated = 0
        self.missed = 0
        self.measurement = None

    def at_endpoint(self):
        if self.measurement is None:
            return None
        stamp, pose, observation = self.measurement
        current = camera_pose(self.cycle)
        age = self.cycle.get_clock().now().nanoseconds - stamp
        relative = pose[:3, :3].T @ current[:3, :3]
        if (0 <= age <= 450_000_000
                and np.linalg.norm(current[:3, 3] - pose[:3, 3]) <= 0.002
                and Rotation.from_matrix(relative).magnitude() <= np.deg2rad(1.0)):
            return observation
        return None

    def __call__(self):
        latest = self.cycle.latest
        if "left" not in latest or "right" not in latest:
            return
        left_msg, right_msg = latest["left"][0], latest["right"][0]
        stamp = Time.from_msg(left_msg.header.stamp)
        right_stamp = Time.from_msg(right_msg.header.stamp)
        if (stamp.nanoseconds - self.last_stamp < 100_000_000
                or abs(stamp.nanoseconds - right_stamp.nanoseconds) > 35_000_000):
            return
        tf = self.cycle.tf
        exact_pose = tf.can_transform("base_link", "gripper_end", stamp)
        if exact_pose:
            transform = tf.lookup_transform("base_link", "gripper_end", stamp)
        elif tf.can_transform("base_link", "gripper_end", Time()):
            transform = tf.lookup_transform("base_link", "gripper_end", Time())
            if abs(Time.from_msg(transform.header.stamp).nanoseconds - stamp.nanoseconds) > 100_000_000:
                return
        else:
            return
        self.last_stamp = stamp.nanoseconds
        self.measurement = None
        left, right = (image_array(msg, "bgr8") for msg in (left_msg, right_msg))
        intrinsics, baseline = stereo_calibration(self.cycle, left.shape)
        pose = camera_pose(self.cycle, transform.transform)
        try:
            (lpoint, rpoint), depth, inliers = self.track.reproject(
                left, right, intrinsics, self.track.camera_pose, pose)
        except RuntimeError:
            self.missed += 1
            return
        self.track.camera_pose = pose
        replenish_track(self.track, left, right, intrinsics, baseline, self.reference)
        self.updated += 1
        if exact_pose and inliers >= 12 and 0.190 <= depth <= 0.350:
            observation = (left, right, None, intrinsics, baseline, lpoint, rpoint, depth, inliers)
            self.measurement = (stamp.nanoseconds, pose, observation)


def level_fingertips(cycle, tracked, reference, guard, calibration):
    """Level the two open fingertips above the measured support plane."""
    cycle.sync()
    left = image_array(cycle.feedback("left", age=0.8), "bgr8")
    intrinsics, baseline = stereo_calibration(cycle, left.shape)
    tips, uncertainty = load_calibrated_tips(calibration, intrinsics, baseline, left.shape,
                                            cycle.health(idle=True).position)
    camera = camera_pose(cycle)
    world_tips = tips @ camera[:3, :3].T + camera[:3, 3]
    normal = np.asarray(guard["normal_base"])
    axis = world_tips[1] - world_tips[0]
    axis /= np.linalg.norm(axis)
    tangent = axis - (axis @ normal) * normal
    tangent /= np.linalg.norm(tangent)
    rotation_axis = np.cross(axis, tangent)
    angle = float(np.arctan2(np.linalg.norm(rotation_axis), axis @ tangent))
    if angle <= np.deg2rad(0.5):
        return guard
    rotation = Rotation.from_rotvec(rotation_axis * (angle / np.linalg.norm(rotation_axis)))
    midpoint = world_tips.mean(axis=0)
    origin = cycle.end_pose()
    t, q = origin.translation, origin.rotation
    position = np.array([t.x, t.y, t.z])
    offset = rotation.apply(position - midpoint) - (position - midpoint)
    orientation = (rotation * Rotation.from_quat([q.x, q.y, q.z, q.w])).as_quat()
    feedback = MovingStereoFeedback(cycle, tracked[0], reference)
    cycle.move_terminal_step(offset, max_distance=float(np.linalg.norm(offset)) + 0.001,
                             orientation=orientation, on_feedback=feedback)
    cycle.sync()
    actual = cycle.end_pose().translation
    current = camera_pose(cycle)
    actual_tips = tips @ current[:3, :3].T + current[:3, 3]
    support = np.asarray(guard["support_plane_point_base_m"])
    previous_tip_clearance = float(np.min((world_tips - support) @ normal - uncertainty))
    residual = max(0.0, previous_tip_clearance - path_clearance(guard, position, np.zeros(3)))
    clearance = float(np.min((actual_tips - support) @ normal - uncertainty)) - residual
    print(f"Leveled fingertips by {np.degrees(angle):.1f} degrees; height difference "
          f"{abs(np.diff(world_tips @ normal)[0]) * 1000:.1f} -> "
          f"{abs(np.diff(actual_tips @ normal)[0]) * 1000:.1f} mm", flush=True)
    return {**guard, "origin_base_m": [actual.x, actual.y, actual.z], "clearance_m": clearance}


def terminal_position_error(goal, measured, normal):
    error = np.asarray(goal, dtype=float) - np.asarray(measured, dtype=float)
    height = float(error @ normal)
    return error - height * normal, height


def execute_terminal_steps(cycle, model, reference, output, planned_delta, planned_target, guard,
                           *, tracked=None, allow_unconfirmed_close=False):
    delta = np.asarray(planned_delta, dtype=float)
    target = np.asarray(planned_target, dtype=float)
    cycle.sync()
    origin = cycle.end_pose().translation
    start = np.array([origin.x, origin.y, origin.z])
    if (not np.isfinite([delta, target]).all() or np.linalg.norm(delta) < 0.001
            or np.linalg.norm(start + delta - target) > 0.008 or delta[2] >= 0):
        raise RuntimeError("Final approach preview expired or is outside its motion bounds")
    norm = np.linalg.norm(delta)
    advance = delta / norm
    normal = np.asarray(guard["normal_base"], dtype=float)
    normal_drop = -float(advance @ normal)
    if normal_drop <= 0.0:
        raise RuntimeError("Final approach does not descend along the measured support normal")
    depth_drop = float(advance @ camera_pose(cycle)[:3, 2])
    middle_advances = 0
    final_advances = 0
    recovery = None
    recovered = False
    prior_terminal_error = None
    moving_observation = None
    for index in count():
        label = f"terminal_step_{index:02d}"
        use_motion = False
        if moving_observation is not None and middle_advances == 1 and moving_observation[-2] >= 0.205:
            current = cycle.end_pose().translation
            position = np.array([current.x, current.y, current.z])
            remaining = float((target - position) @ advance)
            use_motion = remaining > 0.013
        try:
            if use_motion:
                left, right, _, intrinsics, baseline, lpoint, rpoint, depth, inliers = moving_observation
                errors = stereo_offsets(output, label, left, right, lpoint, rpoint, depth, intrinsics, baseline)
                focal = intrinsics[0, 0]
                print(f"{label}: reused measured stereo from motion, {inliers} pairs at {depth * 1000:.1f} mm",
                      flush=True)
            else:
                errors, depth, focal, tracked = terminal_feedback(
                    cycle, model, reference, output, label, tracked)
        except TerminalTrackingError as exc:
            if allow_unconfirmed_close and final_advances > 0 and tracked is not None:
                print(f"Terminal visual confirmation unavailable at the current pose: {exc}", flush=True)
                return tracked, False
            if recovery is None or recovered:
                raise
            previous_position, tracked, middle_advances, final_advances = recovery
            cycle.sync()
            pose = cycle.end_pose().translation
            position = np.array([pose.x, pose.y, pose.z])
            retreat = previous_position - position
            distance = float(np.linalg.norm(retreat))
            if distance < 0.001:
                raise
            clearance = path_clearance(guard, position, retreat)
            print(f"{label}: returning {distance * 1000:.1f} mm to the last verified segment start", flush=True)
            cycle.move_terminal_step(retreat, max_distance=norm + 0.008, clearance=clearance)
            recovered = True
            prior_terminal_error = None
            continue
        moving_observation = None
        recovery = None
        if not 0.120 <= depth <= 0.30:
            raise RuntimeError(f"Target depth {depth:.3f} m outside the final approach range")
        cycle.sync()
        current = cycle.end_pose().translation
        position = [current.x, current.y, current.z]
        tangent, height = terminal_position_error(target, position, normal)
        tangent_error = float(np.linalg.norm(tangent))
        remaining = float((target - position) @ advance)
        clearance = clearance_at(guard, position)
        if remaining > norm + 0.008 or current.z > start[2] + 0.005:
            raise RuntimeError("Final approach no longer follows the checked motion profile")
        snapshot = (copy(tracked[0]), *tracked[1:])
        middle_remaining = max(0.0, remaining - 0.012)
        if depth_drop > 0:
            middle_remaining = min(middle_remaining, (depth - 0.190) / depth_drop)
        if middle_advances < 2 and depth > 0.190 and middle_remaining >= 0.001:
            distance = middle_remaining / (2 - middle_advances)
            step = advance * max(0.001, distance)
            end_clearance = path_clearance(guard, position, step)
            print(f"Intermediate advance {middle_advances + 1}/2: {np.linalg.norm(step) * 1000:.1f} mm, "
                  f"estimated clearance {end_clearance * 1000:.1f} mm", flush=True)
            recovery = (np.asarray(position), snapshot, middle_advances, final_advances)
            feedback = MovingStereoFeedback(cycle, tracked[0], reference)
            cycle.move_terminal_step(step, max_distance=norm + 0.008, clearance=end_clearance,
                                     on_feedback=feedback)
            if middle_advances == 0:
                moving_observation = feedback.at_endpoint()
            print(f"Intermediate stereo in motion: {feedback.updated} accepted, {feedback.missed} unmatched",
                  flush=True)
            middle_advances += 1
            continue
        middle_advances = 2
        print(f"Measured terminal error: plane {tangent_error * 1000:.1f} mm, "
              f"height {height * 1000:+.1f} mm", flush=True)
        if tangent_error <= 0.008 and abs(height) <= 0.004 and clearance >= 0:
            return tracked, True
        position_error = float(np.hypot(tangent_error, height))
        if prior_terminal_error is not None and position_error > prior_terminal_error - 0.001:
            raise RuntimeError("Terminal position correction did not converge")
        prior_terminal_error = position_error

        # Keep the in-plane displacement independent of the remaining height.
        # If height is already satisfied, the next move stays on the plane.
        segments = max(1, 2 - final_advances)
        step = tangent / segments + normal * (height / segments)
        if np.linalg.norm(step) < 0.001:
            raise RuntimeError("Measured grasp location is outside the usable terminal motion")
        end_clearance = path_clearance(guard, position, step)
        if end_clearance < float(guard["minimum_m"]):
            raise RuntimeError(f"Terminal move would cross the measured support plane ({end_clearance * 1000:.1f} mm)")
        print(f"Terminal correction {final_advances + 1}: "
              f"plane {np.linalg.norm(tangent / segments) * 1000:.1f} mm, "
              f"height {height / segments * 1000:+.1f} mm, clearance {end_clearance * 1000:.1f} mm",
              flush=True)
        recovery = (np.asarray(position), snapshot, middle_advances, final_advances)
        feedback = MovingStereoFeedback(cycle, tracked[0], reference)
        cycle.move_terminal_step(step, max_distance=norm + 0.008, clearance=end_clearance,
                                 on_feedback=feedback)
        print(f"Pre-close stereo in motion: {feedback.updated} accepted, {feedback.missed} unmatched",
              flush=True)
        final_advances += 1



def center_contact_line(cycle, model, reference, tracked, guard, calibration):
    """Place the leveled line between the fingertips across the target body."""
    left, _, intrinsics, baseline, tracked, _, _ = observe_fused_target(
        cycle, model, reference, tracked)
    track, _, depth = tracked
    cycle.sync()
    tips, _ = load_calibrated_tips(calibration, intrinsics, baseline, left.shape,
                                   cycle.health(idle=True).position)
    rotation = camera_pose(cycle)[:3, :3]
    normal = np.asarray(guard["normal_base"])
    jaw_axis = rotation @ (tips[1] - tips[0])
    across = np.cross(normal, jaw_axis)
    across /= np.linalg.norm(across)
    body_point = np.linalg.solve(intrinsics, [*track.centers[0], 1.0]) * depth
    offset = float(across @ (rotation @ (body_point - tips.mean(axis=0))))
    if not np.isfinite(offset):
        raise RuntimeError("Target contact-line offset is unavailable")
    if abs(offset) >= 0.002:
        shift = across * np.clip(offset, -0.014, 0.014)
        position, _ = cycle.measured_tool_pose()
        clearance = path_clearance(guard, position, shift)
        print(f"Body contact-line offset {offset * 1000:+.1f} mm, "
              f"tangent correction {np.linalg.norm(shift) * 1000:.1f} mm", flush=True)
        feedback = MovingStereoFeedback(cycle, track, reference)
        cycle.move_terminal_step(shift, max_distance=0.014, clearance=clearance, on_feedback=feedback)
    return tracked


def preclose_lateral_step(center, depth, intrinsics, baseline, shape, rotation, normal):
    """Convert wrist-image horizontal error into a support-parallel move."""
    tip, axis = jaw_axis_optical(intrinsics, baseline, shape)
    axis_point = axis_point_at_depth(tip, axis, depth)
    error = float(center[0] - project_axis_point(axis_point, intrinsics)[0])
    # The relevant error is against the jaw axis evaluated at the target's
    # depth, so an optical Z displacement also changes the required X.
    optical_slope = np.array([1.0, 0.0, -axis[0] / axis[2]])
    tangent = rotation @ optical_slope
    tangent -= normal * (tangent @ normal)
    gain = float(tangent @ tangent)
    if not np.isfinite(error) or not np.isfinite(gain) or gain < 1e-6:
        raise RuntimeError("Pre-close lateral displacement is unavailable")
    shift = tangent * (error * depth / intrinsics[0, 0] / gain)
    return error, shift


def reference_from_bbox(image, bbox):
    x, y, w, h = bbox
    if image is None or x + w > image.shape[1] or y + h > image.shape[0]:
        raise RuntimeError("Selected bbox falls outside the left observation image")
    dx, dy = w // 6, h // 6
    crop = image[y + dy:y + h - dy, x + dx:x + w - dx]
    return appearance_histogram(crop, np.ones(crop.shape[:2], dtype=bool))


def prepare_bbox_run(cycle, model, bbox, output):
    joints = cycle.joint_position()
    at_observation = np.max(np.abs(joints - OBSERVATION)) <= 0.035
    if not at_observation and np.max(np.abs(joints)) > 0.060:
        raise RuntimeError("Automatic pick starts from the verified zero or observation pose")
    # Opening is checked by the driver and its independent encoder feedback.
    cycle.open_gripper(OPEN_TARGET)
    if not at_observation:
        cycle.raise_to_observation()
    left, right, depth, stamp = synced_frames(cycle)
    cv2.imwrite(str(output / "left_rgb.jpg"), left)
    cv2.imwrite(str(output / "right_rgb.jpg"), right)
    reference_from_bbox(left, bbox)  # Check bounds before using the selected region.
    x, y, w, h = bbox
    candidates = []
    for mask in segment_masks(left, model):
        overlap = int(mask[y:y + h, x:x + w].sum())
        area = int(mask.sum())
        if overlap >= max(80, 0.20 * w * h) and overlap >= 0.55 * area:
            candidates.append((overlap / (w * h + area - overlap), mask))
    if not candidates:
        raise RuntimeError("Selected bbox contains no supported target in the fresh observation frame")
    mask = max(candidates, key=lambda candidate: candidate[0])[1]
    values = depth[mask]
    usable = np.isfinite(values) & (values >= 0.177) & (values < 0.60)
    if np.count_nonzero(usable) < 20:
        raise RuntimeError("Selected observation target has insufficient stereo depth")
    (output / "selection.json").write_text(json.dumps({
        "bbox": list(bbox), "stamp": stamp, "median_depth_m": float(np.median(values[usable])),
    }))
    return appearance_histogram(left, mask)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bbox", nargs=4, type=int, required=True,
                        metavar=("X", "Y", "W", "H"),
                        help="target bbox chosen from prepare_target.py's FastSAM image")
    parser.add_argument("--auto-start", action="store_true",
                        help="prepare from zero or observation and use a freshly captured observation frame")
    parser.add_argument("--fraction", type=float, default=1.0,
                        help="fraction of measured target-to-tip displacement to execute")
    parser.add_argument("--lift-mm", type=float, default=30.0)
    parser.add_argument("--handoff-near-mm", type=float, default=280.0,
                        help="Nearest optical depth accepted for the IBVS handoff")
    parser.add_argument("--handoff-far-mm", type=float, default=320.0,
                        help="Farthest optical depth accepted for the IBVS handoff")
    parser.add_argument("--bias-mm", nargs=2, type=float, default=(10.0, 0.0),
                        metavar=("X", "Y"),
                        help="Terminal aim offset in the left camera optical frame (positive X points right)")
    parser.add_argument("--require-live-tip-measurement", action="store_true",
                        help="Require both physical tip landmarks and target face in the final stereo pair")
    parser.add_argument("--tip-calibration", type=Path, help="Use a specific fingertip calibration for this run")
    parser.add_argument("--tip-target-insertion-mm", type=float,
                        help="Plan this insertion below the observed side surfaces with calibrated tips")
    parser.add_argument("--tip-pixels", nargs=8, type=float,
                        help="Verified left-image then right-image fingertip x/y pairs at the current pose")
    parser.add_argument("--support-height-mm", type=float,
                        help="Measured upper bound of local support height above the table")
    parser.add_argument("--min-open-rad", type=float, default=OPEN_TARGET - POSITION_TOLERANCE)
    parser.add_argument("--hold-torque-nm", type=float, default=DEFAULT_HOLD_TORQUE_NM,
                        help="motor torque limit during contact hold, in N·m (default: %(default)s)")
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume-close-at-target", action="store_true",
                        help="resume at an already reached relative grasp point; skip both approach stages")
    resume.add_argument("--resume-at-standoff", action="store_true",
                        help="remeasure a stopped stand-off using its saved clearance model")
    resume.add_argument("--resume-at-handoff", action="store_true",
                        help="resume a stopped approach after revalidating the selected target in both eyes")
    parser.add_argument("--output", type=Path, default=Path("/workspace/out/rs_segmented_pick"))
    parser.add_argument("--stop-before-close", action="store_true",
                        help="finish the measured approach and leave the gripper open")
    parser.add_argument("--handheld-follow", action="store_true",
                        help="follow a hand-held target and stop at a measured stand-off")
    args = parser.parse_args()
    x, y, w, h = args.bbox
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        parser.error("--bbox must have nonnegative origin and positive dimensions")
    if not 0.05 <= args.fraction <= 1.0:
        parser.error("--fraction must be in [0.05, 1.0]")
    if not 10.0 <= args.lift_mm <= 50.0:
        parser.error("--lift-mm must be in [10, 50]")
    if not 0.25 <= args.hold_torque_nm <= 0.45:
        parser.error("--hold-torque-nm must be in [0.25, 0.45]")
    if args.support_height_mm is not None and not 0 <= args.support_height_mm <= 250:
        parser.error("--support-height-mm must be in [0, 250]")
    if not MIN_OPEN_TARGET - POSITION_TOLERANCE <= args.min_open_rad <= OPEN_TARGET:
        parser.error(f"--min-open-rad must be in [{MIN_OPEN_TARGET - POSITION_TOLERANCE:.2f}, {OPEN_TARGET:.2f}]")
    if not 177.0 <= args.handoff_near_mm < args.handoff_far_mm <= 450.0:
        parser.error("--handoff-near-mm must be within 177 mm and below --handoff-far-mm")

    if args.auto_start and (args.resume_close_at_target or args.resume_at_handoff or args.resume_at_standoff):
        parser.error("--auto-start and the resume options cannot be combined")
    if args.handheld_follow and (args.resume_close_at_target or args.resume_at_handoff or args.resume_at_standoff):
        parser.error("--handheld-follow must start from the observation workflow")
    if args.auto_start:
        args.output.mkdir(parents=True, exist_ok=True)
        args.output = Path(tempfile.mkdtemp(prefix="run_", dir=args.output))
        print(f"Run output: {args.output}", flush=True)
    else:
        reference_image = cv2.imread(str(args.output / "left_rgb.jpg"))
        reference = reference_from_bbox(reference_image, args.bbox)

    from ultralytics import FastSAM
    model = FastSAM("/workspace/yolo/FastSAM-s.pt")
    rclpy.init()
    cycle = TargetPrep()
    cycle.hold_torque_nm = args.hold_torque_nm
    try:
        cycle.sync()
        if args.auto_start:
            reference = prepare_bbox_run(cycle, model, args.bbox, args.output)
            cycle.sync()
        if cycle.health(idle=True).position < args.min_open_rad:
            raise RuntimeError(f"Pick stage requires the gripper open at least {args.min_open_rad:.2f} rad")
        guard_file = args.output / "support_guard.json"
        tracked = None
        approach_started = None
        terminal_goal = None
        terminal_confirmed = True
        if args.resume_close_at_target:
            if not guard_file.is_file():
                raise RuntimeError("A measured table/support clearance is required before resuming closure")
            print("RESUME: using current grasp point; skipping approach", flush=True)
        else:
            standoff_guard = args.output / "standoff_support_guard.json"
            if args.resume_at_standoff:
                if args.fraction != 1.0:
                    raise RuntimeError("Stand-off resume requires a full terminal approach")
                if standoff_guard.is_file():
                    left, right, fused, raw = synced_frames(cycle, require_stereo_depth=True)
                    intrinsics, baseline = stereo_calibration(cycle, left.shape)
                    try:
                        track, area = seed_terminal_track(left, right, model, reference, intrinsics, baseline,
                                                          bbox=args.bbox, depth_map=raw)
                    except RuntimeError as exc:
                        print(f"Stand-off resume will reacquire from appearance ({exc})", flush=True)
                    else:
                        track.camera_pose = camera_pose(cycle)
                        tracked = (track, area, track.depth)
                    near_bbox, depth = align_at_standoff(cycle, model, reference, args.output,
                                                          json.loads(standoff_guard.read_text()), tracked=tracked)
                else:
                    # Reconstruct from current synchronized stereo when a previous
                    # process stopped before persisting its clearance model.
                    left, right, _, _ = synced_frames(cycle)
                    _, _, _, _, mask = target_signature(left, model, reference)
                    mask &= ~open_jaw_depth_mask(left.shape)
                    intrinsics, baseline = stereo_calibration(cycle, left.shape)
                    lp, rp, depth, _ = matched_target_points(left, right, mask, intrinsics[0, 0], baseline)
                    offsets = stereo_offsets(args.output, "standoff_resume", left, right, lp, rp,
                                             depth, intrinsics, baseline)
                    if not 0.185 <= depth <= 0.30 or max(map(abs, offsets)) > 14.0:
                        raise RuntimeError("Stand-off resume needs verified stereo alignment before replanning")
                    near_bbox = cv2.boundingRect(mask.astype(np.uint8))
            elif args.resume_at_handoff:
                handoff_file = args.output / "handoff.json"
                if handoff_file.is_file():
                    handoff = json.loads(handoff_file.read_text())
                    near_bbox = handoff.get("bbox")
                    if not isinstance(near_bbox, list) or len(near_bbox) != 4:
                        raise RuntimeError("Saved handoff has no target region for fresh stereo confirmation")
                else:
                    left, _, _, _ = synced_frames(cycle, require_depth=False)
                    _, _, _, _, mask = target_signature(left, model, reference)
                    near_bbox = cv2.boundingRect(mask.astype(np.uint8))
            else:
                if np.max(np.abs(cycle.joint_position() - OBSERVATION)) > 0.035:
                    raise RuntimeError("Pick stage requires the verified RS observation pose")
                vision = [sys.executable, str(GRASP_SERVO_DIR / "hardware_pick.py"),
                          "--arm-model", "rs", "--execute", "--bbox",
                          *map(str, args.bbox), "--rs-handeye", str(HAND_EYE)]
                handoff_file = args.output / "handoff.json"
                handoff_file.unlink(missing_ok=True)
                approach_started = time.monotonic()
                near_mm, far_mm = args.handoff_near_mm, args.handoff_far_mm
                print(f"Dual-eye IBVS to the {near_mm:.0f}–{far_mm:.0f} mm handoff", flush=True)
                command = vision + ["--rs-ibvs", "--rs-handoff", "--rs-handoff-save",
                                    str(handoff_file), "--rs-handoff-near-mm", str(near_mm),
                                    "--rs-handoff-far-mm", str(far_mm), "--rs-disparity-only-mm", "230"]
                if args.handheld_follow:
                    command += ["--rs-handheld-follow"]
                subprocess.run(command, cwd=GRASP_SERVO_DIR, check=True)
                if not handoff_file.is_file():
                    raise RuntimeError("IBVS did not create a tracked target handoff")
                handoff = json.loads(handoff_file.read_text())
                near_bbox = handoff.get("bbox")
                depth = handoff.get("depth_m")
                if (not isinstance(near_bbox, list) or len(near_bbox) != 4
                        or not isinstance(depth, (int, float)) or not 0.177 <= depth <= 0.45
                        or handoff.get("valid_depth_px", 0) < 20):
                    raise RuntimeError("IBVS handoff data is incomplete")
            if not args.resume_at_standoff:
                cycle.sync()
                for attempt in range(3):
                    left, right, _, depth_map = synced_frames(cycle, require_stereo_depth=True)
                    intrinsics, baseline = stereo_calibration(cycle, left.shape)
                    try:
                        track, area = seed_terminal_track(
                            left, right, model, reference, intrinsics, baseline,
                            bbox=near_bbox, depth_map=depth_map)
                    except RuntimeError as exc:
                        print(f"Handoff stereo seed attempt {attempt + 1} failed: {exc}", flush=True)
                        if attempt == 2:
                            raise
                        continue
                    break
                if args.resume_at_handoff:
                    depth = track.depth
                    if not 0.270 <= depth <= 0.350:
                        raise RuntimeError(f"Reobserved target at {depth:.3f} m is outside the verified handoff range")
                track.camera_pose = camera_pose(cycle)
                tracked = (track, area, track.depth)
                near_bbox = cv2.boundingRect(track.seed_mask)
                cv2.imwrite(str(args.output / "handoff_track_left.png"), left)
                cv2.imwrite(str(args.output / "handoff_track_right.png"), right)
                print(f"Geometric handoff: {len(track.pairs)} verified stereo pairs, "
                      f"depth {track.depth * 1000:.1f} mm", flush=True)
                if args.handheld_follow:
                    samples = []
                    for _ in range(5):
                        left, right, _, _ = synced_frames(cycle, require_depth=False)
                        pose = camera_pose(cycle)
                        centers, measured_depth, inliers = track.reproject(
                            left, right, intrinsics, track.camera_pose, pose, maximum_depth=0.45)
                        track.camera_pose = pose
                        point = np.linalg.solve(intrinsics, [*centers[0], 1.0]) * measured_depth
                        samples.append({
                            "position_base_m": (pose[:3, :3] @ point + pose[:3, 3]).tolist(),
                            "stereo_pairs": inliers,
                        })
                    (args.output / "handheld_standoff.json").write_text(json.dumps(samples))
                    print("Handheld follow and stand-off stereo observations complete; gripper remains open", flush=True)
                    return
            print("STEP 2/2: segmented approach with a fresh measurement at stand-off", flush=True)
            guard_file.unlink(missing_ok=True)
            near_vision = [sys.executable, str(GRASP_SERVO_DIR / "hardware_pick.py"),
                           "--arm-model", "rs", "--execute", "--rs-relative", "--rs-measure-clearance-only",
                           "--rs-handeye", str(HAND_EYE), "--rs-tip-mm", *TIP_MM,
                           "--rs-min-open-rad", str(args.min_open_rad)]
            tip_calibration = args.tip_calibration or HERE / "tip_calibration.json"
            if args.tip_calibration is not None and not tip_calibration.is_file():
                raise RuntimeError(f"Fingertip calibration file not found: {tip_calibration}")
            if tip_calibration.is_file():
                near_vision += ["--rs-tip-calibration", str(tip_calibration)]
                if args.tip_target_insertion_mm is not None:
                    near_vision += ["--rs-insert-mm", str(args.tip_target_insertion_mm)]
            if args.support_height_mm is not None:
                near_vision += ["--rs-support-height-mm", str(args.support_height_mm)]
            overlays = ("terminal_standoff.jpg", "terminal_target.jpg")
            # Recenter in stereo while the target is still above the jaw
            # silhouettes, before moving into the terminal grasp corridor.
            stages = (0.45, 1.0) if args.fraction == 1.0 else (args.fraction,)
            for index, fraction in enumerate(stages):
                if args.resume_at_standoff and index == 0:
                    continue
                final_stage = index == len(stages) - 1
                overlay = args.output / overlays[1 if final_stage else 0]
                overlay.unlink(missing_ok=True)
                bias = args.bias_mm if index == 0 else (0.0, 0.0)
                measurement_guard = guard_file if final_stage else standoff_guard
                measurement_guard.unlink(missing_ok=True)
                command = near_vision + ["--bbox", *map(str, near_bbox),
                                         "--rs-support-guard-save", str(measurement_guard),
                                         "--rs-bias-mm", *map(str, bias),
                                         "--rs-handoff-depth-m", str(depth),
                                         "--rs-terminal-overlay", str(overlay),
                                         "--rs-relative-fraction", str(fraction)]
                segmented_standoff = not final_stage and tracked is not None
                if index > 0 and standoff_guard.is_file():
                    command += ["--rs-support-reference", str(standoff_guard)]
                if index > 0 or segmented_standoff:
                    preview = args.output / ("standoff_motion.json" if segmented_standoff else "terminal_motion.json")
                    preview.unlink(missing_ok=True)
                    command.remove("--execute")
                    command += ["--rs-relative-preview-save", str(preview)]
                subprocess.run(command, cwd=GRASP_SERVO_DIR, check=True)
                if index > 0:
                    motion = json.loads(preview.read_text())
                    terminal_goal = motion["target_base_m"]
                    tracked, terminal_confirmed = execute_terminal_steps(
                        cycle, model, reference, args.output, motion["delta_base_m"],
                        motion["target_base_m"], json.loads(guard_file.read_text()), tracked=tracked,
                        allow_unconfirmed_close=not args.require_live_tip_measurement and not args.stop_before_close)
                if segmented_standoff:
                    standoff_started = time.monotonic()
                    execute_standoff_steps(cycle, model, reference, args.output,
                                           json.loads(preview.read_text()),
                                           json.loads(standoff_guard.read_text()), tracked)
                if not final_stage:
                    alignment_guard = json.loads(standoff_guard.read_text())
                    if tracked is not None and tip_calibration.is_file():
                        leveled_guard = level_fingertips(cycle, tracked, reference, alignment_guard,
                                                        tip_calibration)
                        if leveled_guard is not alignment_guard:
                            try:
                                reanchor_stereo_track(cycle, tracked[0], model, "After fingertip leveling",
                                                      reference, prefer_fused=True)
                            except RuntimeError as exc:
                                print(f"After fingertip leveling: fused reanchor unavailable ({exc})", flush=True)
                        alignment_guard = leveled_guard
                    near_bbox, depth = align_at_standoff(cycle, model, reference, args.output,
                                                          alignment_guard, tracked=tracked)
                    print(f"Aligned stand-off: bbox={near_bbox}, depth={depth:.3f} m", flush=True)
                    if segmented_standoff:
                        print(f"Pre-approach and stand-off alignment: "
                              f"{time.monotonic() - standoff_started:.1f} s", flush=True)

        calibration = args.tip_calibration or HERE / "tip_calibration.json"
        if terminal_goal is None and tracked is not None and calibration.is_file():
            tracked = center_contact_line(cycle, model, reference, tracked,
                                          json.loads(guard_file.read_text()), calibration)
        cycle.sync()
        before_image, before_right, _, _ = synced_frames(cycle, require_depth=False)
        args.output.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.output / "before_close.jpg"), before_image)
        cv2.imwrite(str(args.output / "before_close_right.jpg"), before_right)
        intrinsics, baseline = stereo_calibration(cycle, before_image.shape)
        if tracked is None:
            before_center, before_area, _, _, mask = target_signature(before_image, model, reference)
            left_center, right_center, depth, count = target_matches(
                before_image, before_right, mask, intrinsics, baseline, reference)
        else:
            correcting_lateral = False
            try:
                before_image, before_right, intrinsics, baseline, tracked, count, filled = observe_fused_target(
                    cycle, model, reference, tracked)
                if terminal_goal is not None and terminal_confirmed:
                    guard = json.loads(guard_file.read_text())
                    normal = np.asarray(guard["normal_base"])
                    previous_error = np.inf
                    for _ in range(2):
                        correcting_lateral = True
                        track, _, depth = tracked
                        cycle.sync()
                        error, shift = preclose_lateral_step(
                            track.centers[0], depth, intrinsics, baseline, before_image.shape,
                            camera_pose(cycle)[:3, :3], normal)
                        distance = float(np.linalg.norm(shift))
                        if distance < 0.001 or abs(error) >= previous_error:
                            break
                        if distance > 0.014:
                            shift *= 0.014 / distance
                        position, _ = cycle.measured_tool_pose()
                        clearance = path_clearance(guard, position, shift)
                        if clearance < float(guard["minimum_m"]):
                            raise RuntimeError("Pre-close lateral move would cross the support clearance")
                        print(f"Pre-close lateral correction: {error:+.1f} px at {depth * 1000:.1f} mm, "
                              f"support-parallel step {np.linalg.norm(shift) * 1000:.1f} mm", flush=True)
                        cycle.move_terminal_step(shift, max_distance=0.014, clearance=clearance,
                                                 on_feedback=MovingStereoFeedback(cycle, track, reference))
                        terminal_goal = np.asarray(terminal_goal) + shift
                        previous_error = abs(error)
                        correcting_lateral = False
                        before_image, before_right, intrinsics, baseline, tracked, count, filled = (
                            observe_fused_target(cycle, model, reference, tracked))
            except RuntimeError as exc:
                if (correcting_lateral or terminal_goal is None
                        or args.require_live_tip_measurement or args.stop_before_close):
                    raise
                terminal_confirmed = False
                count = filled = 0
                print(f"Pre-close visual confirmation unavailable: {exc}; "
                      "retaining the last target observation for lift verification", flush=True)
            track, before_area, depth = tracked
            left_center, right_center = track.centers
            mask = projected_target_mask(track, before_image.shape)
            before_center = left_center
            cv2.imwrite(str(args.output / "before_close.jpg"), before_image)
            cv2.imwrite(str(args.output / "before_close_right.jpg"), before_right)
            if count:
                print(f"Pre-close fused target: {count} pixels ({filled} interpolated), "
                      f"depth {depth * 1000:.1f} mm", flush=True)
        if terminal_confirmed:
            left_error, right_error = stereo_offsets(args.output, "preclose_alignment", before_image, before_right,
                                                     left_center, right_center, depth, intrinsics, baseline)
            print(f"Pre-close lateral offsets: left {left_error:+.1f} px, right {right_error:+.1f} px", flush=True)
        print(f"Target before close: center={before_center.round(1).tolist()}, area={before_area:.0f}", flush=True)

        # FastSAM inference blocks this node's callback processing; refresh
        # motor feedback before sending any gripper command.
        cycle.sync()
        guard = json.loads(guard_file.read_text())
        pose = cycle.end_pose().translation
        clearance = path_clearance(guard, [pose.x, pose.y, pose.z], [0.0, 0.0, 0.0])
        tip_calibration = args.tip_calibration or HERE / "tip_calibration.json"
        descent = measured_descent(guard, [pose.x, pose.y, pose.z])
        if terminal_goal is not None:
            tangent, height = terminal_position_error(
                terminal_goal, [pose.x, pose.y, pose.z], np.asarray(guard["normal_base"]))
            distance = float(np.linalg.norm(tangent))
            print(f"Pre-close measured endpoint: plane error {distance * 1000:.1f} mm, "
                  f"height error {height * 1000:+.1f} mm", flush=True)
            if not np.isfinite(clearance) or clearance < float(guard["minimum_m"]):
                raise RuntimeError("Measured pre-close pose crosses the support clearance")
            if terminal_confirmed and (distance > 0.008 or abs(height) > 0.004):
                raise RuntimeError("Measured pre-close pose has not reached the grasp endpoint")
        if args.require_live_tip_measurement:
            if not tip_calibration.is_file():
                raise RuntimeError("Live fingertip measurement requires a calibrated landmark file")
            try:
                left, right, _, raw = synced_frames(cycle, require_stereo_depth=True)
                cv2.imwrite(str(args.output / "tip_check_left.png"), left)
                cv2.imwrite(str(args.output / "tip_check_right.png"), right)
                calibrated, uncertainty = load_calibrated_tips(
                    tip_calibration, intrinsics, baseline, left.shape, cycle.health(idle=True).position)
                if args.tip_pixels is None:
                    tips = measure_fingertips(left, right, intrinsics, baseline, calibrated)
                else:
                    pixels = np.asarray(args.tip_pixels).reshape(2, 2, 2)
                    disparity = pixels[0, :, 0] - pixels[1, :, 0]
                    if (not args.resume_close_at_target or not np.isfinite(pixels).all()
                            or (disparity <= 0).any() or np.max(abs(pixels[0, :, 1] - pixels[1, :, 1])) > 3):
                        raise RuntimeError("Manually verified tip pixels require a stationary close-only resume")
                    rays = np.linalg.solve(intrinsics, np.c_[pixels[0], np.ones(2)].T).T
                    tips = rays * (intrinsics[0, 0] * baseline / disparity)[:, None]
                    if np.max(np.linalg.norm(tips - calibrated, axis=1)) > 0.010:
                        raise RuntimeError("Observed jaw landmarks disagree with the calibrated fingertips")
                print(f"Pre-close reobserved tips in the optical frame (mm): "
                      f"{(tips * 1000).round(1).tolist()}", flush=True)
                support_normal = camera_pose(cycle)[:3, :3].T @ guard["normal_base"]
                left_color = target_color_pixels(left, reference)
                right_color = target_color_pixels(right, reference, right=True)
                if left_color is not None and right_color is not None:
                    pairs, depths, _ = silhouette_depth_pairs(
                        mask & left_color, right_color, raw, intrinsics[0, 0], baseline, minimum=0.140)
                    rays = np.linalg.solve(intrinsics, np.c_[pairs[:, 0], np.ones(len(pairs))].T).T
                    points = rays * depths[:, None]
                    x = points[:, 0]
                    q15, q45, q55, q85 = np.quantile(x, [0.15, 0.45, 0.55, 0.85])
                    sides = [points[(x >= lo) & (x <= hi)] for lo, hi in ((q15, q45), (q55, q85))]
                    if min(map(len, sides)) < 30 or np.median(sides[1][:, 0]) - np.median(sides[0][:, 0]) < 0.008:
                        raise RuntimeError("Both target sides need measured stereo surface coverage")
                    surfaces = np.array([np.quantile(side @ support_normal, 0.75) for side in sides])
                    measured = surfaces - tips @ support_normal
                    lower = measured - uncertainty
                else:
                    _, _, _, _, pairs = target_matches(left, right, mask,
                        intrinsics, baseline, reference, depth_hint=depth, return_pairs=True)
                    disparities = pairs[:, 0, 0] - pairs[:, 1, 0]
                    rays = np.linalg.solve(intrinsics, np.c_[pairs[:, 0], np.ones(len(pairs))].T).T
                    points = rays * (intrinsics[0, 0] * baseline / disparities)[:, None]
                    measured, lower = measured_tip_insertion(points, tips, uncertainty, support_normal)
            except RuntimeError as exc:
                raise RuntimeError(f"Current stereo did not measure both fingertip insertions: {exc}") from exc
            if np.min(lower) <= 0:
                raise RuntimeError("Live stereo could not verify both fingertips below the target surface")
            jaw_axis = tips[1] - tips[0]
            across = np.cross(support_normal, jaw_axis)
            across /= np.linalg.norm(across)
            span = (points - tips.mean(axis=0)) @ across
            lo, hi = np.quantile(span, [0.10, 0.90])
            print(f"Pre-close measured target span across the fingertips: "
                  f"[{lo * 1000:+.1f}, {hi * 1000:+.1f}] mm", flush=True)
            if not np.isfinite([lo, hi]).all() or lo > 0.008 or hi < -0.008:
                raise RuntimeError("Live stereo shows the fingertips are outside the target footprint")
            print(f"Pre-close measured left/right insertion: {(measured * 1000).round(1).tolist()} mm; "
                  f"conservative bounds: {(lower * 1000).round(1).tolist()} mm", flush=True)
        print(f"Pre-close measured descent: {descent * 1000:.1f} mm; "
              f"estimated clearance: {clearance * 1000:.1f} mm", flush=True)
        if approach_started is not None:
            print(f"Observation-to-pre-close approach: {time.monotonic() - approach_started:.1f} s", flush=True)
        if args.stop_before_close:
            print("Approach complete at the pre-close pose; gripper remains open", flush=True)
            return
        if not terminal_confirmed:
            print("Closing at the current terminal pose without fresh visual confirmation", flush=True)
        cycle.close_on_target()
        contact_left, contact_right, _, _ = synced_frames(cycle, require_depth=False)
        cv2.imwrite(str(args.output / "at_contact_left.jpg"), contact_left)
        cv2.imwrite(str(args.output / "at_contact_right.jpg"), contact_right)
        lift_distance = args.lift_mm / 1000.0
        position, orientation = cycle.measured_tool_pose()
        setdown_file = args.output / "setdown_pose.json"
        pending = setdown_file.with_suffix(".tmp")
        pending.write_text(json.dumps({
            "position_base_m": position.tolist(),
            "orientation_xyzw": orientation.tolist(),
            "requested_lift_m": lift_distance,
        }))
        pending.replace(setdown_file)
        cycle.lift(lift_distance, holding=True)
        cycle.poll(0.5)
        after_image, after_right, _, _ = synced_frames(cycle)
        cv2.imwrite(str(args.output / "after_lift.jpg"), after_image)
        cv2.imwrite(str(args.output / "after_lift_right.jpg"), after_right)
        after_intrinsics, after_baseline = stereo_calibration(cycle, after_image.shape)
        contact_center, contact_right_center, contact_area, _, contact_depth = lift_target_measurement(
            contact_left, contact_right, model, reference, after_intrinsics, after_baseline,
            left_anchor=left_center, right_anchor=right_center, anchor_area=before_area,
            anchor_depth=depth)
        after_center, after_right_center, after_area, after_id, after_depth = lift_target_measurement(
            after_image, after_right, model, reference, after_intrinsics, after_baseline,
            left_anchor=contact_center, right_anchor=contact_right_center, anchor_area=contact_area,
            anchor_depth=contact_depth)
        cycle.sync()
        shift = float(max(np.linalg.norm(after_center - contact_center),
                          np.linalg.norm(after_right_center - contact_right_center)))
        area_ratio = after_area / contact_area
        depth_shift = abs(after_depth - contact_depth)
        print(f"Target after lift relative to closed contact: FastSAM {after_id}, "
              f"center={after_center.round(1).tolist()}, shift={shift:.1f}px, "
              f"depth shift={depth_shift * 1000:.1f} mm, area_ratio={area_ratio:.2f}", flush=True)
        if shift > 22.0 or depth_shift > 0.012 or not 0.45 <= area_ratio <= 2.2:
            raise RuntimeError("Lift did not visually confirm the selected object remained with the gripper")
        grip = cycle.health(idle=True)
        print(f"PICK VERIFIED: lifted {args.lift_mm:.0f} mm, target shift {shift:.1f}px, "
              f"gripper {grip.position:.3f} rad, torque {grip.torque:+.3f} N·m", flush=True)
    finally:
        cycle.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc)) from exc
