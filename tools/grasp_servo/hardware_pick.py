"""B601 hardware workflow. Preview is read-only unless --execute is supplied."""
import argparse
from collections import deque
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from rs_jaw_axis import axis_point_at_depth, jaw_axis_optical, open_jaw_depth_mask, project_axis_point, stereo_target_view
from rs_support_clearance import (RaisedSupportUnresolved, central_engagement_height, confirm_raised_support,
                                  fit_tabletop_plane, local_engagement_height, raised_support_height,
                                  select_grasp_descent)
from rs_tip_calibration import load_calibrated_tips
from rs_temperature import check_joint3_temperature
from strategies.rs_segmented_pick.stereo_alignment import matched_target_points, silhouette_depth_pairs

ROOT = Path(__file__).resolve().parents[2]
OBSERVATION_JOINTS = (0.849, -0.872, -1.097, 1.175, 0.718, 0.947)


def recovery_limit(value):
    if value == "unlimited":
        return None
    count = int(value)
    if count < 0:
        raise argparse.ArgumentTypeError("recovery count must be nonnegative or unlimited")
    return count


class TargetDepthUnavailable(RuntimeError):
    """The selected object is still visible, but stereo support is incomplete."""


@dataclass
class TargetFrame:
    rgb: np.ndarray
    right: np.ndarray
    fused: np.ndarray
    stereo: np.ndarray
    mask: np.ndarray
    bbox: tuple
    intrinsics: np.ndarray
    camera_in_base: np.ndarray
    header: object


def parser_args():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--bbox", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    target.add_argument("--object-id", type=int, help="FastSAM label from a read-only observation")
    target.add_argument("--find-ball", action="store_true", help="Find the orange ball from observation poses")
    parser.add_argument("--pad-depth-rois", nargs=8, type=int, metavar="PX",
                        help="Read-only grasp region check using two left-image x y w h pad boxes")
    parser.add_argument("--mono-terminal", action="store_true",
                        help="Use synchronized left/right RGB feedback for the final orange-ball approach")
    parser.add_argument("--arm-model", choices=("dm", "rs"), default="dm")
    parser.add_argument("--rs-coarse", action="store_true", help="Use depth feedback in the shared approach loop")
    parser.add_argument("--rs-tip-px", nargs=2, type=float, metavar=("U", "V"),
                        help="Left-image pixel of the gripper tip midpoint used as the IBVS setpoint")
    parser.add_argument("--rs-relative", action="store_true",
                        help="Move the open tip toward the segmented visible-surface reference using a camera-frame delta")
    parser.add_argument("--rs-tip-mm", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="One-time tip midpoint in the left optical frame, millimetres")
    parser.add_argument("--rs-relative-fraction", type=float, default=1.0,
                        help="Fraction of the remaining tip-to-center delta to execute")
    parser.add_argument("--rs-insert-mm", type=float,
                        help="Descent below the measured top surface, replacing the measured half height")
    parser.add_argument("--rs-bias-mm", nargs=2, type=float, default=(0.0, 0.0),
                        metavar=("X", "Y"),
                        help="Systematic lateral correction to the terminal aim in the left optical frame")
    parser.add_argument("--rs-max-descent-mm", type=float, default=25.0,
                        help="Cap on how far below the measured top surface the tip is aimed")
    parser.add_argument("--rs-handoff-near-mm", type=float, default=180.0,
                        help="Nearest optical depth accepted for the IBVS handoff")
    parser.add_argument("--rs-handoff-far-mm", type=float, default=220.0,
                        help="Farthest optical depth accepted for the IBVS handoff")
    parser.add_argument("--rs-disparity-only-mm", type=float,
                        help="Below this depth trust the two-eye disparity and skip the dense-depth agreement check")
    parser.add_argument("--rs-min-open-rad", type=float, default=4.50,
                        help="Minimum measured opening for the RS terminal move")
    parser.add_argument("--rs-stop-short-mm", type=float, default=0.0,
                        help="End the RS relative plan this far above its nominal target")
    parser.add_argument("--rs-tip-calibration", type=Path,
                        help="Stereo calibration of the two physical fingertips")
    parser.add_argument("--rs-support-height-mm", type=float,
                        help="Measured upper bound of the raised support height above the table")
    parser.add_argument("--rs-support-reference", type=Path,
                        help="Same-run wide-view support measurement for close-view confirmation")
    parser.add_argument("--rs-support-guard-save", type=Path,
                        help="Check the local raised support and save the fingertip clearance floor")
    parser.add_argument("--rs-measure-clearance-only", action="store_true",
                        help="report support clearance without limiting the RS relative grasp path")
    parser.add_argument("--rs-relative-preview-save", type=Path,
                        help="Save the checked RS relative displacement without moving")
    parser.add_argument("--rs-max-step-mm", type=float,
                        help="Reject an RS relative move longer than this distance")
    parser.add_argument("--rs-handoff-depth-m", type=float,
                        help="Reference depth for the tracked RS target entering the terminal stage")
    parser.add_argument("--rs-terminal-overlay", type=Path,
                        help="Save the RS body mask and terminal aim point")
    parser.add_argument("--rs-ibvs", action="store_true", help="Center the target and approach to 200 mm optical depth")
    parser.add_argument("--track-only", action="store_true", help="Publish live stereo NanoTrack boxes without moving")
    parser.add_argument("--rs-handoff", action="store_true",
                        help="End RS IBVS when a near, centered stereo frame is ready for the terminal approach")
    parser.add_argument("--rs-handoff-save", type=Path,
                        help="write the final tracked bbox/depth after an RS IBVS handoff")
    parser.add_argument("--rs-handheld-follow", action="store_true",
                        help="follow a moving target at reduced speed and wait at stand-off for it to settle")
    parser.add_argument("--rs-target-hsv", nargs=6, type=int, metavar="HSV",
                        help="Lower and upper HSV bounds for an RS IBVS target selected by --bbox")
    parser.add_argument("--rs-coarse-steps", type=int, choices=range(1, 4), default=1)
    parser.add_argument("--rs-handeye", type=Path, help="RS gripper_end-to-optical transform JSON")
    parser.add_argument("--rs-tip-offset-m", type=float, help="Measured RS tip offset along gripper_end +X")
    parser.add_argument("--execute", action="store_true", help="Send motion to the selected real arm")
    parser.add_argument("--direct", action="store_true",
                        help="Use a geometric top grasp for the selected target")
    parser.add_argument("--recover-retries", type=recovery_limit, default=None,
                        help="Enable recoveries in an automatic ball-grasp run (default: unlimited; 0 disables)")
    args = parser.parse_args()
    if not 4.07 <= args.rs_min_open_rad <= 4.70:
        parser.error("--rs-min-open-rad must be in [4.07, 4.70]")
    if not 0 <= args.rs_stop_short_mm <= 20 or (args.rs_stop_short_mm and not args.rs_relative):
        parser.error("--rs-stop-short-mm must be in [0, 20] and requires --rs-relative")
    if args.rs_tip_calibration is not None and args.rs_support_guard_save is None:
        parser.error("--rs-tip-calibration requires --rs-support-guard-save")
    if args.rs_support_height_mm is not None and (args.rs_support_guard_save is None
            or not 0 <= args.rs_support_height_mm <= 250):
        parser.error("--rs-support-height-mm requires --rs-support-guard-save and must be in [0, 250]")
    if args.rs_support_reference is not None and args.rs_support_guard_save is None:
        parser.error("--rs-support-reference requires --rs-support-guard-save")
    if args.rs_support_guard_save is not None and not args.rs_relative:
        parser.error("--rs-support-guard-save requires --rs-relative")
    if args.rs_relative_preview_save is not None and (not args.rs_relative or args.execute):
        parser.error("--rs-relative-preview-save requires --rs-relative without --execute")
    if args.rs_max_step_mm is not None and (not args.rs_relative or not 0.0 < args.rs_max_step_mm <= 300.0):
        parser.error("--rs-max-step-mm requires --rs-relative and must be in (0, 300]")
    if args.rs_handoff_depth_m is not None and (not args.rs_relative
            or not 0.177 <= args.rs_handoff_depth_m <= 0.45):
        parser.error("--rs-handoff-depth-m requires --rs-relative and a valid near-range depth")
    if args.track_only and (args.execute or args.arm_model != "rs" or not args.rs_ibvs or args.bbox is None):
        parser.error("--track-only requires --arm-model rs --rs-ibvs --bbox and forbids --execute")
    if args.rs_tip_px is not None and (args.arm_model != "rs" or not args.rs_ibvs):
        parser.error("--rs-tip-px requires --arm-model rs --rs-ibvs")
    if args.rs_handoff and (args.arm_model != "rs" or not args.rs_ibvs):
        parser.error("--rs-handoff requires --arm-model rs --rs-ibvs")
    if args.rs_handoff_save is not None and not args.rs_handoff:
        parser.error("--rs-handoff-save requires --rs-handoff")
    if args.rs_handheld_follow and args.rs_handoff_save is None:
        parser.error("--rs-handheld-follow requires a saved handoff")
    if args.rs_target_hsv is not None:
        lower, upper = args.rs_target_hsv[:3], args.rs_target_hsv[3:]
        if (args.arm_model != "rs" or not (args.rs_ibvs or args.rs_relative) or args.bbox is None
                or any(not 0 <= lo <= hi <= cap for lo, hi, cap in zip(lower, upper, (179, 255, 255)))):
            parser.error("--rs-target-hsv requires valid HSV bounds with --arm-model rs and --bbox")
    if args.rs_relative and (args.arm_model != "rs" or args.rs_coarse or args.rs_ibvs):
        parser.error("--rs-relative is its own RS mode")
    if not 0.05 <= args.rs_relative_fraction <= 1.0:
        parser.error("--rs-relative-fraction must be within 0.05 and 1.0")
    if args.rs_insert_mm is not None and not (0.0 <= args.rs_insert_mm <= 60.0):
        parser.error("--rs-insert-mm must be within 0 and 60")
    if not (177.0 <= args.rs_handoff_near_mm < args.rs_handoff_far_mm <= 450.0):
        parser.error("--rs-handoff-near-mm must be within 177 and the far depth, and the far depth within 450")
    if args.rs_disparity_only_mm is not None and not (177.0 <= args.rs_disparity_only_mm <= 450.0):
        parser.error("--rs-disparity-only-mm must be within 177 and 450")
    if args.rs_relative and (args.rs_tip_mm is None or args.rs_handeye is None):
        parser.error("--rs-relative requires --rs-tip-mm and --rs-handeye")
    if args.rs_relative and args.bbox is None and not args.find_ball:
        parser.error("generic --rs-relative requires the selected --bbox")
    if args.rs_ibvs and (args.arm_model != "rs" or args.rs_coarse):
        parser.error("--rs-ibvs requires --arm-model rs and has its own stop condition")
    if args.rs_coarse and args.arm_model != "rs":
        parser.error("--rs-coarse requires --arm-model rs")
    if args.arm_model == "rs":
        if (not args.find_ball and args.rs_target_hsv is None and args.bbox is None) or args.direct or args.mono_terminal or args.pad_depth_rois:
            parser.error("RS requires --find-ball or a selected --bbox target")
        if not args.find_ball and args.bbox is None:
            parser.error("generic RS target selection requires --bbox")
        if args.execute and not (args.rs_coarse or args.rs_ibvs or args.rs_relative) and (args.rs_handeye is None or args.rs_tip_offset_m is None):
            parser.error("RS requires --rs-handeye and --rs-tip-offset-m")
        if args.rs_tip_offset_m is not None and (not np.isfinite(args.rs_tip_offset_m) or args.rs_tip_offset_m <= 0):
            parser.error("--rs-tip-offset-m must be finite and positive")
    if args.pad_depth_rois and (args.execute or not (args.find_ball or args.bbox or args.object_id is not None)):
        parser.error("--pad-depth-rois requires a target and runs without --execute")
    if args.mono_terminal and not args.find_ball:
        parser.error("--mono-terminal requires --find-ball")
    if args.execute and args.bbox is None and not args.find_ball:
        parser.error("--execute requires --bbox or --find-ball")
    if args.direct and args.bbox is None and not args.find_ball:
        parser.error("--direct requires --bbox or --find-ball")
    if args.direct and args.find_ball:
        parser.error("--find-ball uses the staged tracking workflow")
    if args.bbox is not None and (min(args.bbox[:2]) < 0 or min(args.bbox[2:]) <= 0):
        parser.error("--bbox requires positive width and height and a nonnegative origin")
    return args


def recover_disabled_motors():
    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
    from rebotarm_msgs.msg import ArmStatus, JointMotorState
    from std_srvs.srv import Trigger

    names = [f"joint{i}" for i in range(1, 7)] + ["gripper"]
    samples = {}
    arm_status = {}
    rclpy.init()
    node = rclpy.create_node("hardware_pick_recovery")
    try:
        node.create_subscription(
            ArmStatus, "/rebotarm/arm_status", lambda msg: arm_status.update(state=msg.state_machine),
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        for name in names:
            topic = "/rebotarm/gripper/state" if name == "gripper" else f"/rebotarm/joints/{name}/state"
            node.create_subscription(
                JointMotorState, topic,
                lambda msg, motor=name: samples.update({motor: (msg, time.monotonic())}),
                qos_profile_sensor_data,
            )

        def wait_for_feedback(require_enabled=False):
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.05)
                if all(name in samples and time.monotonic() - samples[name][1] < 0.25 for name in names):
                    states = {name: samples[name][0].status_code for name in names}
                    if not require_enabled or all(state == 1 for state in states.values()):
                        return states
            raise RuntimeError("recovery did not verify fresh enabled feedback" if require_enabled
                               else "recovery could not read all motor states")

        states = wait_for_feedback()
        if all(state == 1 for state in states.values()):
            return False
        deadline = time.monotonic() + 4.0
        while arm_status.get("state") != "IDLE" and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
        if arm_status.get("state") != "IDLE" or any(state not in (0, 1) for state in states.values()):
            raise RuntimeError(f"cannot recover while the arm is active or a motor reports a fault: {states}")
        print(f"RECOVER: disabled motors {[name for name, state in states.items() if state == 0]}", flush=True)
        enable = node.create_client(Trigger, "/rebotarm/enable")
        if not enable.wait_for_service(timeout_sec=3.0):
            raise RuntimeError("motor enable service unavailable")
        request = enable.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(node, request, timeout_sec=5.0)
        if not request.done() or not request.result().success:
            raise RuntimeError(request.result().message if request.done() else "motor enable service timed out")
        samples.clear()
        wait_for_feedback(require_enabled=True)
        print("RECOVER: six arm motors and gripper verified enabled; restarting observation", flush=True)
        return True
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def run_with_recovery(args):
    if args.arm_model == "rs":
        return run(args)
    remaining = args.recover_retries if args.execute and args.find_ball else 0
    resume_view = remaining != 0 and recover_disabled_motors()
    if resume_view and remaining is not None:
        remaining -= 1
    while True:
        try:
            return run(args, resume_view=resume_view)
        except RuntimeError:
            if remaining == 0 or not recover_disabled_motors():
                raise
            resume_view = True
            if remaining is not None:
                remaining -= 1


def orange_ball_box(image):
    for minimum_value in (105, 40):
        box = orange_ball_contour(image, minimum_value)
        if box is not None:
            return box
    raise RuntimeError("no complete orange ball in the image")


def orange_ball_contour(image, minimum_value):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, (3, 125, minimum_value), (24, 255, 255))
    orange = cv2.morphologyEx(orange, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(orange, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if (min(w, h) >= 12 and area >= 120 and min(w, h) / max(w, h) >= 0.65
                and 4 * np.pi * area >= 0.60 * perimeter**2
                and x > 2 and y > 2 and x + w < image.shape[1] - 2
                and y + h < image.shape[0] - 2):
            boxes.append((area, (x, y, w, h)))
    return max(boxes)[1] if boxes else None


def box_overlap(first, second):
    if first is None:
        return 0.0
    x, y, w, h = first
    a, b, u, v = second
    common = max(0, min(x + w, a + u) - max(x, a)) * max(0, min(y + h, b + v) - max(y, b))
    return common / max(1, w * h + u * v - common)


def stereo_ball_boxes(left, right, focal_length, baseline, min_depth):
    left_box = orange_ball_box(left)
    right_box = orange_ball_box(right)
    x, y, w, h = left_box
    a, b, u, v = right_box
    dx = x + w / 2 - a - u / 2
    dy = y + h / 2 - b - v / 2
    if (abs(dy) >= 0.25 * h or abs(w - u) >= 0.35 * w
            or not focal_length * baseline / 1.5 <= dx <= focal_length * baseline / min_depth):
        raise RuntimeError("orange ball detections disagree in the rectified stereo pair")
    return left_box, right_box


def stereo_ball_center(left, right, intrinsics, baseline, min_depth):
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    (x, y, w, h), (a, _, width_right, _) = stereo_ball_boxes(
        left, right, fx, baseline, min_depth,
    )
    u, v = x + w / 2, y + h / 2
    depth = fx * baseline / (u - a - width_right / 2)
    radius = (w + width_right) * depth / (4 * fx)
    # Disparity is from both silhouette centers, rather than from a depth
    # sample on the visible surface. Do not add a radius along the camera ray.
    center = np.array([(u - cx) / fx, (v - cy) / fy, 1.0]) * depth
    return center, radius


def stereo_ibvs_step(center, desired, baseline):
    """Translation-only IBVS using normalized left x/y and stereo disparity."""
    x, y, z = center
    goal_x, goal_y, goal_z = desired
    features = np.array([x, y, baseline]) / z
    goal = np.array([goal_x, goal_y, baseline]) / goal_z
    # Point interaction matrix from Chaumette and Hutchinson (2006),
    # restricted to translation. The disparity row is L_left_x - L_right_x.
    interaction = np.array([
        [-1.0, 0.0, features[0]],
        [0.0, -1.0, features[1]],
        [0.0, 0.0, features[2]],
    ]) / z
    return -np.linalg.solve(interaction, features - goal)


def rgb_pair_center(left, right, intrinsics, baseline, reference_depth, reference_sizes):
    """Estimate axial depth from both silhouettes and average their rays."""
    boxes = np.asarray([orange_ball_box(left), orange_ball_box(right)], dtype=float)
    pixels = boxes[:, :2] + boxes[:, 2:] / 2
    sizes = np.sqrt(np.prod(boxes[:, 2:], axis=1))
    depths = reference_depth * reference_sizes / sizes
    depth = float(np.mean(depths))
    disparity = pixels[0, 0] - pixels[1, 0]
    if (disparity <= 0 or abs(pixels[0, 1] - pixels[1, 1]) > 0.15 * min(sizes)
            or np.ptp(depths) > 0.15 * depth
            or abs(disparity - intrinsics[0, 0] * baseline / depth) > 0.18 * disparity):
        raise RuntimeError("left and right RGB observations disagree during terminal approach")
    midpoint = pixels.mean(axis=0)
    center = np.linalg.solve(intrinsics, np.r_[midpoint, 1.]) * depth
    center[0] += baseline / 2
    return center


def select_mask(masks, roi=None, object_id=None):
    if object_id is not None:
        if not 0 <= object_id < len(masks) or not masks[object_id].any():
            raise RuntimeError(f"FastSAM target {object_id} was not found")
        return object_id
    if roi is None or not len(masks):
        raise RuntimeError("no FastSAM target to match")
    x, y, w, h = roi
    region = np.zeros(masks.shape[1:], dtype=bool)
    region[max(0, y):max(0, y + h), max(0, x):max(0, x + w)] = True
    intersection = (masks & region).sum(axis=(1, 2))
    overlap = intersection / np.maximum((masks | region).sum(axis=(1, 2)), 1)
    index = int(overlap.argmax())
    if overlap[index] < 0.25:
        raise RuntimeError("FastSAM did not re-identify a target overlapping the selection")
    return index


def select_mask_for_bbox(masks, roi, *, require_body=False):
    """Choose a FastSAM fragment contained in the model-selected target ROI."""
    if not len(masks):
        raise RuntimeError("FastSAM returned no target instances")
    x, y, w, h = map(int, roi)
    region = np.zeros(masks.shape[1:], dtype=bool)
    region[max(0, y):min(region.shape[0], y + h),
           max(0, x):min(region.shape[1], x + w)] = True
    roi_area = int(region.sum())
    if roi_area == 0:
        raise RuntimeError("selected target bbox is outside the image")
    areas = masks.sum(axis=(1, 2))
    overlap = (masks & region).sum(axis=(1, 2))
    # Ignore scene/background masks much larger than the selected object box.
    eligible = (areas >= 80) & (areas <= 3 * roi_area) & (overlap > 0)
    if not eligible.any():
        raise RuntimeError("no FastSAM fragment overlaps the selected target bbox")
    containment = overlap / np.maximum(1, np.minimum(areas, roi_area))
    if require_body:
        # A small label or flap may be fully contained but cannot define the
        # grasp point or the region around the target used for clearance.
        union = np.maximum(1, areas + roi_area - overlap)
        scores = np.where(eligible & (overlap >= 0.08 * roi_area), overlap / union, -1.0)
        index = int(scores.argmax())
        if scores[index] < 0.08:
            raise RuntimeError("no FastSAM body mask covers enough of the tracked bbox")
        return index
    scores = np.where(eligible, containment, -1.0)
    index = int(scores.argmax())
    if scores[index] < 0.20:
        raise RuntimeError("FastSAM masks do not meaningfully cover the selected target bbox")
    return index


def select_rs_body(masks, roi, depth, handoff_depth, minimum_depth):
    """Return a body mask and a depth-supported grasp patch near its middle."""
    x, y, w, h = map(int, roi)
    height, width = depth.shape
    x1, x2 = max(0, x), min(width, x + w)
    y1, y2 = max(0, y), min(height, y + h)
    if x2 - x1 < 15 or y2 - y1 < 15:
        raise RuntimeError("tracked box is too small for terminal body selection")
    roi_masks = masks[:, y1:y2, x1:x2]
    rh, rw = roi_masks.shape[1:]
    near_depth = depth[y1:y2, x1:x2]
    coherent = np.isfinite(near_depth) & (near_depth >= minimum_depth) & (near_depth < 1.)
    if handoff_depth is not None:
        coherent &= abs(near_depth - handoff_depth) <= 0.060
    ranked = []
    rejected = []
    for index, roi_mask in enumerate(roi_masks):
        coverage = roi_mask.mean()
        if coverage < 0.08:
            rejected.append(f"{index}:coverage {coverage:.0%}")
            continue
        # Measure the segmented body, not the tracking box: a box that also
        # covers a base or shadow must not widen the sections being tested.
        rows, cols = np.nonzero(roi_mask)
        left, right = int(cols.min()), int(cols.max()) + 1
        upper, lower = int(rows.min()), int(rows.max()) + 1
        if right - left < 15 or lower - upper < 15:
            rejected.append(f"{index}:body {right - left}x{lower - upper}")
            continue
        top = upper + (lower - upper) // 4
        bottom = lower - (lower - upper) // 4
        third = (right - left) // 3
        band = roi_mask[top:bottom, left:right]
        sections = [band[:, :third], band[:, third:2 * third], band[:, 2 * third:]]
        occupancy = min(section.mean() for section in sections)
        if occupancy < 0.10:
            rejected.append(f"{index}:sections {occupancy:.0%}")
            continue
        patch = roi_mask & coherent
        patch[:top] = False
        patch[bottom:] = False
        patch[:, :left + third] = False
        patch[:, left + 2 * third:] = False
        ys, xs = np.nonzero(patch)
        support = float((roi_mask & coherent).sum()) / max(1, int(roi_mask.sum()))
        if len(xs) < 50 or (roi_mask & coherent).sum() < 0.25 * roi_mask.sum():
            rejected.append(f"{index}:centre {len(xs)}px depth {support:.0%}")
            continue
        overlap = roi_mask.sum()
        iou = overlap / (masks[index].sum() + rh * rw - overlap)
        ranked.append((iou * occupancy, index, ys + y1, xs + x1, coverage, occupancy))
    if not ranked:
        detail = ", ".join(rejected[:6]) if rejected else "no mask at all"
        raise RuntimeError("no FastSAM mask spans both sides and the middle with matching "
                           f"stereo depth ({detail})")
    _, index, ys, xs, coverage, occupancy = max(ranked, key=lambda row: row[0])
    return index, ys, xs, coverage, occupancy


def matrix_to_quaternion(m):
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        return np.array([(m[2, 1] - m[1, 2]) * s, (m[0, 2] - m[2, 0]) * s,
                         (m[1, 0] - m[0, 1]) * s, 0.25 / s])
    if m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        return np.array([0.25 * s, (m[0, 1] + m[1, 0]) / s,
                         (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s])
    if m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        return np.array([(m[0, 1] + m[1, 0]) / s, 0.25 * s,
                         (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s])
    s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
    return np.array([(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s,
                     0.25 * s, (m[1, 0] - m[0, 1]) / s])


def run(args, *, resume_view=False):
    import rclpy
    from geometry_msgs.msg import Pose, PoseArray
    from rebotarm_msgs.msg import JointMotorState
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.parameter import Parameter
    from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    from std_srvs.srv import Trigger
    from tf2_ros import TransformException

    sys.path[:0] = [str(ROOT / "ros2_ws/src/rebot_stereo_grasp"), str(ROOT / "tools/hggd")]
    from hardware_wrist_feedback import MaskedTextureReference, WristFrame, WristTargetReference, image_array
    from rebot_stereo_grasp.executor_node import GraspExecutor
    from rebot_stereo_grasp.geometry import make_pose_stamped, pose_to_matrix, quat_to_matrix, transform_to_matrix
    from rebot_stereo_grasp.hardware_limits import WRIST_MIN_DEPTH_M, WRIST_MIN_DEPTH_MM
    from servo_node import SAFE_LIMITS, Servo
    from visual_approach import L_TIP

    is_rs = getattr(args, "arm_model", "dm") == "rs"
    ibvs = is_rs and getattr(args, "rs_ibvs", False)
    relative = is_rs and getattr(args, "rs_relative", False)
    coarse = is_rs and (args.rs_coarse or ibvs or relative)
    use_handoff_rotation = ibvs and args.rs_handoff and args.rs_handeye is not None
    if is_rs and args.rs_handeye is not None and (args.rs_relative or use_handoff_rotation
                                                   or (args.execute and not coarse)):

        data = json.loads(args.rs_handeye.read_text())
        if data.get("parent") != "gripper_end" or data.get("child") != "rebot_hardware_camera_optical":
            raise ValueError("RS hand-eye JSON must describe gripper_end -> rebot_hardware_camera_optical")
        rs_transform = np.asarray(data["T"], dtype=float)
        if (rs_transform.shape != (4, 4) or not np.isfinite(rs_transform).all()
                or not np.allclose(rs_transform[3], [0, 0, 0, 1])
                or not np.allclose(rs_transform[:3, :3].T @ rs_transform[:3, :3], np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(rs_transform[:3, :3]), 1)):
            raise ValueError("RS hand-eye transform must be a rigid 4x4 matrix")
    tip_clearance = 0.008

    class HardwareServo(Servo):
        min_stereo_depth = WRIST_MIN_DEPTH_M

        def __init__(self):
            self.images = {}
            self.pending_frames = {}
            self.last_frame_stamp = 0
            self.has_fused = False
            self.motor_time = {}
            self.stopped = threading.Event()
            self.wrist_frame = None
            self.rgb_pair = None
            self.wrist_frame_stamp = 0
            stereo_qos = QoSProfile(depth=5)
            super().__init__(stereo_prefix="/rebot_hardware/stereo",
                             track_prefix="/rebot_hardware/servo", stereo_qos=stereo_qos,
                             arm_model="rs" if is_rs else "dm")
            if is_rs:
                from rebotarm_msgs.msg import ArmStatus

                if args.execute and not coarse:
                    self.camera_rotation = rs_transform[:3, :3]
                    self.camera_translation = rs_transform[:3, 3]
                    self.tip_offset = args.rs_tip_offset_m
                self.arm_status = None
                self.create_subscription(ArmStatus, self.arm_namespace + "/arm_status",
                                         self._arm_status, QoSProfile(
                                             depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
            self.fused = None
            self.last_track_box = None
            self.table_top = None
            self.gripper_feedback = None
            self.create_subscription(JointMotorState, self.arm_namespace + "/gripper/state",
                                     self._gripper_state, qos_profile_sensor_data)
            self.create_subscription(Image, "/rebot_hardware/stereo/depth", self._fused, stereo_qos)
            self.depth_request = (self.create_client(Trigger, "/rebot_hardware/stereo/request_depth")
                                  if args.rs_handheld_follow else None)
            self.phase_pub = self.create_publisher(String, "/rebot_hardware/servo/status", 10)
            self.motion_pub = self.create_publisher(PoseArray, "/rebot_hardware/servo/direction", 10)
            self.seg_pub = self.create_publisher(Image, "/rebot_hardware/servo/fastsam", qos_profile_sensor_data)
            self.hggd_pub = self.create_publisher(Image, "/rebot_hardware/servo/hggd", qos_profile_sensor_data)

        def _image(self, name, msg, encoding):
            try:
                stamp = Time.from_msg(msg.header.stamp).nanoseconds
                if stamp <= self.last_frame_stamp:
                    return
                batch = self.pending_frames.setdefault(stamp, {})
                image = image_array(msg, encoding)
                if name in ("sd", "fused"):
                    image[~np.isfinite(image) | (image < self.min_stereo_depth)] = 0
                batch[name] = image, msg.header
                if {"rgb", "right"} <= batch.keys():
                    left, header = batch["rgb"]
                    right, _ = batch["right"]
                    if left.shape == right.shape and (self.rgb_pair is None or stamp > self.rgb_pair[0]):
                        self.rgb_pair = stamp, left, right, header
                # Wrist feedback only needs the stereo triplet. The optional
                # fused depth can arrive later or be dropped by sensor QoS.
                if (stamp > self.wrist_frame_stamp and self.K is not None
                        and {"rgb", "right", "sd"} <= batch.keys()):
                    rgb, header = batch["rgb"]
                    right, _ = batch["right"]
                    depth, _ = batch["sd"]
                    if rgb.shape == right.shape and rgb.shape[:2] == depth.shape:
                        self.wrist_frame = WristFrame(rgb, depth, self.K.copy(), header, right)
                        self.wrist_frame_stamp = stamp
                ready = [key for key, values in self.pending_frames.items()
                         if {"rgb", "right", "sd"} <= values.keys()
                         and ("fused" in values or key < stamp)]
                if ready:
                    newest = max(ready)
                    complete = self.pending_frames[newest]
                    self.has_fused = "fused" in complete
                    complete.setdefault("fused", complete["sd"])
                    for key, (frame, header) in complete.items():
                        setattr(self, key, frame)
                        self.images[key] = header
                    self.last_frame_stamp = newest
                    self.pending_frames = {key: value for key, value in self.pending_frames.items() if key > newest}
                elif len(self.pending_frames) > 32:
                    self.pending_frames.pop(min(self.pending_frames))
            except ValueError as exc:
                self.get_logger().warning(str(exc), throttle_duration_sec=2.0)

        def _rgb(self, msg):
            self._image("rgb", msg, "bgr8")

        def _right(self, msg):
            self._image("right", msg, "bgr8")

        def _sd(self, msg):
            self._image("sd", msg, "depth")

        def _fused(self, msg):
            self._image("fused", msg, "depth")

        def _motor_state(self, msg, index):
            super()._motor_state(msg, index)
            self.motor_time[index] = time.monotonic()

        def _gripper_state(self, msg):
            if is_rs:
                # The rs-00 encoder can report one extra turn after power
                # cycling. Map it back onto the jaw travel before any check.
                centre = 2.5
                msg.position = msg.position + 2.0 * np.pi * round((centre - msg.position) / (2.0 * np.pi))
            self.gripper_feedback = msg, time.monotonic()

        def _arm_status(self, msg):
            self.arm_status = msg, time.monotonic()

        def guard_gripper(self):
            if self.gripper_feedback is None or time.monotonic() - self.gripper_feedback[1] > 1.0:
                raise RuntimeError("fresh gripper feedback is unavailable")
            state, _ = self.gripper_feedback
            lower, upper = (0.0, 5.0) if is_rs else (-5.0, 0.0)
            if state.status_code != self.enabled_status or not lower <= state.position <= upper:
                raise RuntimeError(f"gripper is not ready: status={state.status_code}, position={state.position:+.3f} rad")

        def publish_image(self, image, header, pub):
            image = np.ascontiguousarray(image)
            pub.publish(Image(header=header, height=image.shape[0], width=image.shape[1],
                              encoding="bgr8", step=image.strides[0], data=image.tobytes()))

        def phase(self, text):
            print(text, flush=True)
            self.phase_pub.publish(String(data=text))

        def wait_frames(self, after=None):
            request = self.depth_request
            if request is not None and after is None:
                after = self.get_clock().now()
            deadline = time.monotonic() + (4.0 if request is not None else 10.0)
            # The RS handoff consumes asynchronous depth with the original
            # RGB stamp. Its motion loop separately checks live RGB age.
            max_age_ns = 800_000_000 if use_handoff_rotation else 450_000_000
            next_request = 0.0
            requested = 0
            while time.monotonic() < deadline:
                if self.K is not None and all(k in self.images for k in ("rgb", "right", "sd", "fused")):
                    stamps = [Time.from_msg(h.stamp).nanoseconds for h in self.images.values()]
                    now = self.get_clock().now().nanoseconds
                    same_size = (self.rgb.shape == self.right.shape and
                                 self.rgb.shape[:2] == self.sd.shape == self.fused.shape)
                    if (same_size and min(stamps) > 0 and max(stamps) - min(stamps) <= 50_000_000
                            and 0 <= now - min(stamps) <= max_age_ns
                            and (after is None or min(stamps) > after.nanoseconds)):
                        if request is not None:
                            self.phase(f"RS on-demand depth: synchronized frame age "
                                       f"{(now - min(stamps)) / 1e6:.0f} ms, {requested} requests")
                        return
                if request is not None:
                    check_joint3_temperature()
                    if time.monotonic() >= next_request and request.service_is_ready():
                        request.call_async(Trigger.Request())
                        requested += 1
                        next_request = time.monotonic() + 1.0
                rclpy.spin_once(self, timeout_sec=0.02)
            latest = max(self.pending_frames.values(), key=len, default={})
            age = (self.get_clock().now().nanoseconds - self.last_frame_stamp) / 1e9
            shapes = {name: getattr(self, name).shape for name in self.images}
            state = (f"last complete frame age {age:.2f}s, intrinsics={self.K is not None}, frames={shapes}"
                     if self.last_frame_stamp else f"received {sorted(latest)}")
            raise RuntimeError(f"no fresh synchronized left/right/stereo frames "
                               f"({state}, depth requests={requested})")

        def guard(self, pose=None):
            if is_rs:
                check_joint3_temperature()
            if self.stopped.is_set() or not args.execute:
                raise RuntimeError("hardware motion is stopped")
            if not self.health():
                raise RuntimeError("motion blocked by B601-DM motor health checks")
            if self.q is None or not np.isfinite(self.q).all():
                raise RuntimeError("valid six-axis joint feedback is unavailable")
            within_limits, joint = self.in_limits(self.q)
            if not within_limits:
                raise RuntimeError(f"joint{joint + 1} feedback outside hardware limits: {self.q[joint]:+.3f} rad")
            if is_rs:
                if self.arm_status is None or time.monotonic() - self.arm_status[1] > 2.2:
                    raise RuntimeError("fresh RS arm status is unavailable")
                status = self.arm_status[0]
                if (not status.enabled or not status.control_loop_active or status.error_codes
                        or list(status.per_joint_status_code) != [self.enabled_status] * 6):
                    raise RuntimeError("RS arm is not enabled and healthy")
            disabled = [index for index, (status, _) in self.motor.items() if status != self.enabled_status]
            if disabled:
                raise RuntimeError(f"arm motors are not enabled: {disabled}")
            if len(self.motor_time) != 6 or min(self.motor_time.values()) < time.monotonic() - 1.0:
                raise RuntimeError("motor feedback is stale")
            if pose is not None:
                x, y, z = pose[:3, 3]
                if not (0.10 <= np.hypot(x, y) <= 0.56 and 0.005 <= z <= 0.60):
                    raise RuntimeError("terminal command outside the hardware workspace")
                if self.table_top is not None and z + self.tip_offset * pose[2, 0] < self.table_top + tip_clearance - 1e-6:
                    raise RuntimeError("planned fingertip height is below the table clearance limit")

        def guard_trajectory(self, trajectory):
            joints = list(trajectory.joint_names)
            order = [joints.index(f"joint{i}") for i in range(1, 7)]
            if not trajectory.points:
                raise RuntimeError("MoveIt returned an empty joint trajectory")
            lower, upper = np.array(self.joint_limits).T
            for point in trajectory.points:
                q = np.asarray(point.positions)[order]
                if not np.isfinite(q).all() or np.any(q < lower) or np.any(q > upper):
                    raise RuntimeError("MoveIt trajectory exceeds B601-DM joint limits")

        def show_direction(self, point):
            try:
                tf = self.buf.lookup_transform("base_link", self.end_frame, Time())
            except TransformException:
                return
            translation = tf.transform.translation
            origin = (translation.x, translation.y, translation.z)
            msg = PoseArray()
            msg.header.frame_id = "base_link"
            msg.header.stamp = self.get_clock().now().to_msg()
            for values in (origin, point):
                p = Pose()
                p.position.x, p.position.y, p.position.z = map(float, values)
                p.orientation.w = 1.
                msg.poses.append(p)
            self.motion_pub.publish(msg)

        def move_pose(self, pos, quat, dur=2.0):
            self.wait_frames()
            pose = np.eye(4)
            pose[:3, :3] = quat_to_matrix(*quat)
            pose[:3, 3] = pos
            self.guard(pose)
            self.show_direction(pos)
            if not super().move_pose(pos, quat, dur, validate_plan=True):
                return False
            self.wait_frames(after=self.get_clock().now())
            return True

        def observation(self, roi=None, object_id=None, *, after=None, find_ball=False):
            self.wait_frames(after=after)
            rgb, fused, stereo = self.rgb.copy(), self.fused.copy(), self.sd.copy()
            right = self.right.copy()
            if not self.has_fused:
                self.get_logger().warning("Fused depth missing for frozen frame; using its SGBM depth",
                                          throttle_duration_sec=2.)
            header = self.images["rgb"]
            stamp = Time.from_msg(header.stamp)
            self.publish_image(np.zeros_like(rgb), header, self.hggd_pub)
            self.segment(rgb)
            masks = self.masks
            preview = rgb.copy()
            for i, mask in enumerate(masks):
                if not mask.any():
                    continue
                x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
                cv2.rectangle(preview, (x, y), (x + w, y + h), (255, 230, 120), 1)
                cv2.putText(preview, str(i), (x, max(y, 15)), 0, 0.65, (255, 230, 120), 2)
            self.publish_image(preview, header, self.seg_pub)
            if find_ball:
                ball, ball_right = stereo_ball_boxes(
                    rgb, right, self.K[0, 0], self.baseline, self.min_stereo_depth,
                )
                if roi is not None and select_mask(masks, roi) != select_mask(masks, ball):
                    raise RuntimeError("NanoTrack and orange-ball detection disagree")
                roi = ball
            if roi is None and object_id is None:
                self.phase(f"OBSERVE: {len(masks)} FastSAM masks")
                return None, None
            selected = select_mask(masks, roi, object_id)
            mask = masks[selected]
            preview[mask] = (0.55 * rgb[mask] + 0.45 * np.array([50, 230, 70])).astype(np.uint8)
            self.publish_image(preview, header, self.seg_pub)
            bbox = cv2.boundingRect(mask.astype(np.uint8))
            self.phase(f"FASTSAM: selected object={selected} bbox={bbox}")
            x, y, w, h = bbox
            good = mask & (stereo >= self.min_stereo_depth) & (stereo < 1.5)
            samples = stereo[good]
            if samples.size < 20 or samples.size / mask.sum() < 0.25:
                raise TargetDepthUnavailable("selected FastSAM mask has insufficient stereo depth within the 177 mm optical range")
            z = float(np.median(samples))
            right_x = int(round(x - self.K[0, 0] * self.baseline / z))
            right_box = (max(0, right_x), y, min(w + min(0, right_x), rgb.shape[1] - max(0, right_x)), h)
            if find_ball:
                if box_overlap(right_box, ball_right) < 0.25:
                    raise RuntimeError("right-eye ball does not agree with FastSAM stereo depth")
                right_box = ball_right
            if right_box[2] < 4 or h < 4:
                raise RuntimeError("selected target is outside the right image")
            deadline = time.monotonic() + 0.8
            while True:
                try:
                    wrist_tf = self.buf.lookup_transform("end_link", header.frame_id, stamp)
                    end_tf = self.buf.lookup_transform("base_link", "end_link", stamp)
                    end = transform_to_matrix(end_tf.transform)
                    break
                except TransformException:
                    if time.monotonic() >= deadline:
                        raise
                    self.spin(0.04)
            extrinsic = transform_to_matrix(wrist_tf.transform)
            self.camera_rotation, self.camera_translation = extrinsic[:3, :3], extrinsic[:3, 3]
            frame = TargetFrame(rgb, right, fused, stereo, mask, bbox, self.K.copy(), end @ extrinsic, header)
            return frame, right_box

        def approach_ball_ibvs(self, reference):
            reference_center, reference_radius = stereo_ball_center(
                reference.rgb, reference.right, reference.intrinsics,
                self.baseline, self.min_stereo_depth,
            )
            texture = MaskedTextureReference(
                reference.rgb, reference.mask, reference_center, reference.intrinsics,
            )
            after = self.get_clock().now()
            for stand_off, max_step in ((0.10, 0.025), (0.05, 0.012)):
                desired = self.camera_rotation.T @ (
                    np.array([L_TIP + stand_off, 0., 0.]) - self.camera_translation
                )
                if desired[2] < self.min_stereo_depth:
                    raise RuntimeError("IBVS goal is outside the calibrated stereo depth range")
                for iteration in range(35):
                    self.wait_frames(after=after)
                    center, radius = stereo_ball_center(
                        self.rgb, self.right, self.K, self.baseline, self.min_stereo_depth,
                    )
                    if not 0.75 <= radius / reference_radius <= 1.25:
                        raise RuntimeError("IBVS stereo target size disagrees with the selected ball")
                    texture_center = texture.center(self.rgb, orange_ball_box(self.rgb), self.K)
                    source = "stereo"
                    if texture_center is not None and np.linalg.norm(texture_center - center) <= 0.012:
                        center = texture_center
                        source = "texture"
                    delta_camera = stereo_ibvs_step(center, desired, self.baseline)
                    error = float(np.linalg.norm(delta_camera))
                    self.phase(f"IBVS {stand_off * 1000:.0f} mm step {iteration} ({source}): error {error * 1000:.1f} mm")
                    if error <= 0.008:
                        break
                    rotation, position, quat = self.end_pose()
                    delta = rotation @ self.camera_rotation @ delta_camera
                    target = position + delta * min(0.6, max_step / error)
                    if not self.move_pose(target, quat):
                        raise RuntimeError("IBVS MoveIt step failed")
                    after = self.get_clock().now()
                else:
                    raise RuntimeError(f"IBVS did not converge at {stand_off * 1000:.0f} mm")

        def mono_ball_terminal(self, move, rotation):
            time.sleep(0.25)
            after = self.get_clock().now().nanoseconds
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline and not self.stopped.is_set():
                reference = self.wrist_frame
                if reference is not None and Time.from_msg(reference.header.stamp).nanoseconds > after:
                    break
                time.sleep(0.02)
            else:
                raise RuntimeError("no stereo reference at pregrasp")
            center, _ = stereo_ball_center(
                reference.rgb, reference.right, reference.intrinsics,
                self.baseline, self.min_stereo_depth,
            )
            reference_boxes = stereo_ball_boxes(
                reference.rgb, reference.right, reference.intrinsics[0, 0],
                self.baseline, self.min_stereo_depth,
            )
            reference_sizes = np.sqrt(np.prod(np.asarray(reference_boxes)[:, 2:], axis=1))
            camera = transform_to_matrix(self.buf.lookup_transform(
                "end_link", reference.header.frame_id, Time.from_msg(reference.header.stamp),
            ).transform)
            desired = camera[:3, :3].T @ (np.array([L_TIP, 0., 0.]) - camera[:3, 3])
            if desired[2] <= 0 or np.linalg.norm(center - desired) > 0.13:
                raise RuntimeError("RGB grasp goal is outside the local approach range")
            previous = center
            for attempt in range(25):
                time.sleep(0.25)
                after = self.get_clock().now().nanoseconds
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and not self.stopped.is_set():
                    frame = self.rgb_pair
                    if frame is not None:
                        _, left, right, header = frame
                        stamp = Time.from_msg(header.stamp)
                        age = self.get_clock().now().nanoseconds - stamp.nanoseconds
                        if stamp.nanoseconds > after and 0 <= age <= 450_000_000:
                            try:
                                end = transform_to_matrix(self.buf.lookup_transform(
                                    "base_link", "end_link", stamp,
                                ).transform)
                            except TransformException:
                                time.sleep(0.02)
                                continue
                            break
                    time.sleep(0.02)
                else:
                    raise RuntimeError("no fresh synchronized RGB pair with tool TF")
                observed = rgb_pair_center(
                    left, right, reference.intrinsics, self.baseline, center[2], reference_sizes,
                )
                if np.linalg.norm(observed - previous) > 0.025:
                    raise RuntimeError("orange target jumped during RGB approach")
                previous = observed
                error = observed - desired
                distance = float(np.linalg.norm(error))
                self.phase(f"RGB terminal {attempt}: error {distance * 1000:.1f} mm, "
                           f"optical depth {observed[2] * 1000:.1f} mm, "
                           f"tool lateral {(camera[:3, :3] @ error)[1] * 1000:+.1f} mm")
                if distance <= 0.005:
                    raise RuntimeError(
                        "RGB alignment reached the model target; measured finger-pad contact region unavailable"
                    )
                end[:3, 3] += end[:3, :3] @ camera[:3, :3] @ error * min(0.6, 0.006 / distance)
                end[:3, :3] = rotation
                move(end)
            raise RuntimeError("RGB terminal approach did not converge")

        def measure_relative_end(self, reference, *, ball=False):
            # This is called by the terminal worker; only the main thread spins
            # subscriptions. Wait for a fresh synchronized batch after settling.
            time.sleep(0.25)
            after = self.get_clock().now().nanoseconds
            deadline = time.monotonic() + 2.0
            failure = "no stereo triplet newer than the settling cutoff"
            while time.monotonic() < deadline and not self.stopped.is_set():
                frame = self.wrist_frame
                if frame is not None:
                    stamp = Time.from_msg(frame.header.stamp)
                    age = self.get_clock().now().nanoseconds - stamp.nanoseconds
                    if stamp.nanoseconds > after and 0 <= age <= 450_000_000:
                        try:
                            end = self.buf.lookup_transform("base_link", "end_link", stamp)
                            camera = self.buf.lookup_transform("end_link", frame.header.frame_id, stamp)
                        except TransformException as exc:
                            failure = f"tool TF at the image timestamp: {exc}"
                            time.sleep(0.02)
                            continue
                        end_in_base = transform_to_matrix(end.transform)
                        camera_in_end = transform_to_matrix(camera.transform)
                        if not ball:
                            return reference.observed_end(frame, end_in_base, camera_in_end)
                        center, radius = stereo_ball_center(
                            frame.rgb, frame.right, frame.intrinsics, self.baseline, self.min_stereo_depth,
                        )
                        anchor, reference_radius = reference
                        camera_in_base = end_in_base @ camera_in_end
                        delta = anchor - (camera_in_base[:3, :3] @ center + camera_in_base[:3, 3])
                        shift = float(np.linalg.norm(delta))
                        if not 0.75 <= radius / reference_radius <= 1.25 or shift > 0.03:
                            raise RuntimeError(
                                f"fresh wrist stereo disagrees with the selected ball "
                                f"(center shift {1000 * shift:.1f} mm, "
                                f"radius {1000 * radius:.1f} vs {1000 * reference_radius:.1f} mm)"
                            )
                        end_in_base[:3, 3] += delta
                        return end_in_base
                    if stamp.nanoseconds > after and age > 450_000_000:
                        failure = f"latest stereo triplet is {age / 1e9:.2f}s old"
                time.sleep(0.02)
            raise RuntimeError(f"no fresh synchronized wrist depth and tool TF after settling ({failure})")

        def grasp_candidate(self, frame):
            import torch
            from hggd_core import HGGD
            from stereo_hggd import draw_axes

            torch.set_num_threads(4)
            x, y, w, h = frame.bbox
            model = HGGD(str(ROOT / "tools/hggd/vendor/hggd_checkpoint.pth"))
            detected = model.run(frame.rgb, frame.fused * 1000, frame.intrinsics,
                                 mask=frame.mask, roi=(x-35, y-35, x+w+35, y+h+35),
                                 z_min_mm=WRIST_MIN_DEPTH_MM, z_max_mm=650, topk=10)
            candidates = []
            for grasp in detected["grasps6d"]:
                center = np.asarray(grasp["translation"])
                rotation = np.asarray(grasp["rotation"])
                if (not np.isfinite(center).all() or not np.isfinite(rotation).all()
                        or center[2] <= 0 or not 0.005 <= float(grasp["width"]) <= 0.086):
                    continue
                col, row = np.rint((frame.intrinsics @ center)[:2] / center[2]).astype(int)
                if 0 <= row < frame.mask.shape[0] and 0 <= col < frame.mask.shape[1] and frame.mask[row, col]:
                    candidates.append(grasp)
            if not candidates:
                raise RuntimeError("HGGD found no valid grasp centered in the tracked FastSAM mask")
            # Prefer a top-down approach. Side grasps at table height exceed
            # this arm's joint limits (IK residual ~0.1 m).
            selected = next(
                (g for g in candidates
                 if float(np.asarray(g["rotation"])[2, 0]) <= -0.5),
                candidates[0],
            )
            print("HGGD candidates=%d approach=%s width=%.4f" % (
                len(candidates), np.round(np.asarray(selected["rotation"])[:, 0], 2).tolist(),
                float(selected["width"])), flush=True)
            local = np.eye(4)
            local[:3, :3] = selected["rotation"]
            local[:3, 3] = selected["translation"]
            if not np.isfinite(local).all():
                raise RuntimeError("HGGD candidate contains non-finite values")
            self.publish_image(draw_axes(frame.rgb, [selected], frame.intrinsics), frame.header, self.hggd_pub)
            return make_pose_stamped(frame.camera_in_base @ local, "base_link", frame.header.stamp), selected["width"]

    cv2.setNumThreads(2)
    rclpy.init()
    servo = HardwareServo()

    def ball_measurement(frame):
        ys, xs = np.nonzero(frame.mask)
        if xs.size < 50:
            raise RuntimeError("selected mask is empty")
        u, v = float(xs.mean()), float(ys.mean())
        samples = frame.stereo[frame.mask]
        samples = samples[np.isfinite(samples) & (samples > 0.10) & (samples < 1.0)]
        if samples.size < 30:
            raise RuntimeError("not enough metric depth on the selected target")
        z = float(np.median(samples))
        K = frame.intrinsics
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        radius = 0.5 * float(xs.max() - xs.min() + 1) * z / fx
        p_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0]) * (z + radius)
        p_base = frame.camera_in_base @ np.array([p_cam[0], p_cam[1], p_cam[2], 1.0])
        return u, v, radius, p_base

    def table_surface(frame, u, v, p_base):
        fx, fy = frame.intrinsics[0, 0], frame.intrinsics[1, 1]
        cx, cy = frame.intrinsics[0, 2], frame.intrinsics[1, 2]
        # Fit the nearby work surface from metric stereo outside the object.
        _, _, w, h = frame.bbox
        image_y, image_x = np.indices(frame.stereo.shape)
        outside = (abs(image_x - u) > 0.65 * w) | (abs(image_y - v) > 0.65 * h)
        nearby = (abs(image_x - u) < 2 * w) & (abs(image_y - v) < 2 * h)
        iy, ix = np.nonzero(outside & nearby & (frame.stereo >= servo.min_stereo_depth)
                            & (frame.stereo < 1.0))
        if len(ix) < 100 and (args.rs_support_guard_save is None or args.rs_support_height_mm is not None):
            raise RuntimeError("insufficient stereo coverage around the target to estimate the table")
        depth = frame.stereo[iy, ix]
        camera_points = np.column_stack(((ix - cx) * depth / fx, (iy - cy) * depth / fy, depth))
        points = camera_points @ frame.camera_in_base[:3, :3].T + frame.camera_in_base[:3, 3]
        offsets = points[:, :2] - p_base[:2]
        design = np.column_stack((offsets, np.ones(len(points))))
        # Fingers and checkerboard reflections can include a few large depth
        # outliers. Seed the fit with the best near-horizontal consensus.
        step = max(1, len(points) // 2500)
        sample_design, sample_z = design[::step], points[::step, 2]
        rng = np.random.default_rng(3)
        best_fit, best_support = None, 0
        for _ in range(96):
            rows = rng.choice(len(sample_z), 3, replace=False)
            candidate, _, rank, _ = np.linalg.lstsq(sample_design[rows], sample_z[rows], rcond=None)
            if rank != 3 or np.linalg.norm(candidate[:2]) > 0.18:
                continue
            support = np.count_nonzero(abs(sample_z - sample_design @ candidate) < 0.006)
            if support > best_support:
                best_fit, best_support = candidate, support
        if best_fit is None:
            raise RuntimeError("stereo did not resolve a near-horizontal table around the target")
        inliers = abs(points[:, 2] - design @ best_fit) < 0.008
        if inliers.sum() < 0.7 * len(points):
            raise RuntimeError("stereo table plane has insufficient support")
        fit, *_ = np.linalg.lstsq(design[inliers], points[inliers, 2], rcond=None)
        rms = np.sqrt(np.mean((points[inliers, 2] - design[inliers] @ fit) ** 2))
        if (np.linalg.norm(fit[:2]) > 0.18 or rms > 0.004
                or np.any(offsets[inliers].min(axis=0) >= 0)
                or np.any(offsets[inliers].max(axis=0) <= 0)):
            raise RuntimeError("stereo did not resolve a near-horizontal table around the target")
        # Cover height variation across the finger opening and fit residuals.
        table_top = float(fit[2] + 0.05 * np.linalg.norm(fit[:2]) + 2 * rms)
        return table_top, fit[2]

    def direct_grasp(frame, *, table_floor=None):
        u, v, radius, p_base = ball_measurement(frame)
        table_top, table_height = table_surface(frame, u, v, p_base)
        if table_floor is not None:
            table_top = max(table_top, table_floor)
        x_axis = np.array([0.0, 0.0, -1.0])
        y_axis = np.array([0.0, 1.0, 0.0])
        R = np.column_stack([x_axis, y_axis, np.cross(x_axis, y_axis)])
        T = np.eye(4)
        T[:3, :3] = R
        # end_link sits L_TIP behind the real finger tips, so lift the tool
        # frame by that offset to keep the tips at the ball centre height.
        contact_height = table_height + radius if args.find_ball else p_base[2] + 0.002
        T[:3, 3] = [p_base[0], p_base[1], max(contact_height, table_top + tip_clearance) + L_TIP]
        width = float(np.clip(2 * radius, 0.010, 0.080))
        print("DIRECT target=%.3f,%.3f,%.3f radius=%.1fmm width=%.1fmm" % (
            T[0, 3], T[1, 3], T[2, 3], radius * 1000.0, width * 1000.0), flush=True)
        servo.phase(f"DIRECT: table height {table_height * 1000:.1f} mm, "
                    f"conservative fingertip clearance {(T[2, 3] - L_TIP - table_top) * 1000:.1f} mm")
        return make_pose_stamped(T, "base_link", frame.header.stamp), width, table_top

    try:
        if is_rs:
            target_hsv = getattr(args, "rs_target_hsv", None)

            def color_mask(image):
                hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
                mask = cv2.inRange(hsv, tuple(target_hsv[:3]), tuple(target_hsv[3:]))
                return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

            def stereo_mask_depth(left_box, mask, *, hint):
                x, y, w, h = left_box
                focal_baseline = servo.K[0, 0] * servo.baseline
                try:
                    _, _, _, count, pairs = matched_target_points(
                        servo.rgb, servo.right, mask, servo.K[0, 0], servo.baseline,
                        depth_hint=hint, return_pairs=True)
                    px, py = pairs[:, 0].T
                    dense = servo.sd[py, px]
                    pair_depth = focal_baseline / (px - pairs[:, 1, 0])
                    confirmed = (np.isfinite(dense) & (dense >= servo.min_stereo_depth)
                                 & (pair_depth >= 0.177) & (pair_depth <= 0.65)
                                 & (abs(dense - pair_depth) <= 0.045))
                    if np.count_nonzero(confirmed) < max(4, count // 2):
                        raise RuntimeError("Sparse stereo points disagree with dense depth")
                    depth = float(np.median(pair_depth[confirmed]))
                    servo.phase(f"RS target depth from mask: {depth * 1000:.1f} mm, "
                                f"{count} reciprocal pairs, {np.count_nonzero(confirmed)} agree with dense depth")
                except RuntimeError:
                    if hint is None or not 0.177 <= hint <= 0.65:
                        raise
                    # A steep visible face may not provide enough well-spread
                    # texture. Verify dense disparities against an independent
                    # silhouette in the right eye instead of a box-center patch.
                    search = (int(round(x - focal_baseline / hint)), y, w, h)
                    right_masks = servo.segment(servo.right.copy(), masks_only=True)
                    right_mask = right_masks[select_mask_for_bbox(right_masks, search)].astype(bool)
                    pairs, depths, total = silhouette_depth_pairs(
                        mask, right_mask, servo.sd, servo.K[0, 0], servo.baseline,
                        minimum=servo.min_stereo_depth)
                    if min(np.ptp(pairs[:, 0], axis=0)) < 0.35 * min(w, h):
                        raise RuntimeError("Dense stereo does not cover the selected target silhouette")
                    depth = float(np.median(depths))
                    servo.phase(f"RS target depth from two masks: {depth * 1000:.1f} mm, "
                                f"{len(pairs)}/{total} dense pixels agree")
                disparity = focal_baseline / depth
                right = (int(round(x - disparity)), y, w, h)
                if right[0] < 0 or right[0] + w > servo.right.shape[1]:
                    raise RuntimeError("Measured stereo target falls outside the right image")
                return right, depth

            def stereo_target_boxes():
                if target_hsv is None:
                    if args.find_ball:
                        return stereo_ball_boxes(servo.rgb, servo.right, servo.K[0, 0],
                                                 servo.baseline, servo.min_stereo_depth)
                    # The model-selected ROI is the object identity. FastSAM
                    # confirms it in the current left frame; its valid stereo
                    # depth seeds the corresponding right-eye NanoTrack box.
                    masks = servo.segment(servo.rgb.copy(), masks_only=True)
                    index = select_mask_for_bbox(masks, args.bbox)
                    mask = masks[index].astype(bool)
                    values = servo.sd[mask]
                    values = values[np.isfinite(values) &
                                    (values >= servo.min_stereo_depth) & (values < 1.5)]
                    if values.size < 30:
                        raise RuntimeError("selected FastSAM target has too few valid stereo pixels")
                    z = float(np.median(values))
                    try:
                        right_box, _ = stereo_mask_depth(args.bbox, mask, hint=z)
                        return tuple(args.bbox), right_box
                    except RuntimeError as exc:
                        servo.phase(f"RS sparse stereo seed unavailable: {exc}")
                    disparity = servo.K[0, 0] * servo.baseline / z
                    x, y, w, h = args.bbox
                    right_box = (int(round(x - disparity)), y, w, h)
                    if right_box[0] < 0 or right_box[0] + w >= servo.right.shape[1]:
                        raise RuntimeError("projected target ROI falls outside the right-eye image")
                    return tuple(args.bbox), right_box
                boxes = []
                for image in (servo.rgb, servo.right):
                    contours, _ = cv2.findContours(color_mask(image), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if not contours:
                        raise RuntimeError("selected color is missing from one stereo view")
                    contour = max(contours, key=cv2.contourArea)
                    x, y, w, h = cv2.boundingRect(contour)
                    if (cv2.contourArea(contour) < 300 or x <= 2 or y <= 2
                            or x + w >= image.shape[1] - 2 or y + h >= image.shape[0] - 2):
                        raise RuntimeError("selected color target is too small or clipped")
                    boxes.append((x, y, w, h))
                x, y, w, h = boxes[0]
                a, b, rw, rh = boxes[1]
                disparity = x + w / 2 - a - rw / 2
                scale = servo.K[0, 0] * servo.baseline
                if (abs(y + h / 2 - b - rh / 2) > max(h, rh) * 0.3
                        or not scale / 0.65 <= disparity <= scale / servo.min_stereo_depth):
                    raise RuntimeError("selected color has inconsistent stereo geometry")
                return boxes

            def seed():
                servo.wait_frames(after=servo.get_clock().now())
                if args.execute and not coarse and servo.images["rgb"].frame_id != data["child"]:
                    raise RuntimeError("RS calibration camera frame does not match the image")
                return stereo_target_boxes()

            if not relative:
                left_box, right_box = seed()
            if relative:
                from control_msgs.action import FollowJointTrajectory
                from moveit_msgs.srv import GetCartesianPath

                if not args.execute:
                    servo.phase("RS relative: preview only")
                for attempt in range(5):
                    servo.spin(0.4)
                    servo.wait_frames(after=servo.get_clock().now())
                    depth_image = servo.sd
                    jaw_mask = None
                    if args.rs_support_guard_save is not None:
                        jaw_mask = open_jaw_depth_mask(depth_image.shape)
                        depth_image = np.where(jaw_mask, np.nan, depth_image)
                    masks = servo.segment(servo.rgb, masks_only=True)
                    if not masks.shape[0]:
                        failure = "FastSAM returned no mask"
                        continue
                    if args.find_ball:
                        hsv = cv2.cvtColor(servo.rgb, cv2.COLOR_BGR2HSV)
                        color = cv2.inRange(hsv, (0, 130, 100), (25, 255, 255)) > 0
                        if color.sum() < 800:
                            failure = f"only {int(color.sum())} orange pixels"
                            continue
                        overlap = (masks & color).sum(axis=(1, 2)) / np.maximum(
                            (masks | color).sum(axis=(1, 2)), 1)
                        index = int(overlap.argmax())
                        if overlap[index] < 0.5:
                            failure = f"best FastSAM/color overlap {overlap[index]:.2f}"
                            continue
                    else:
                        # The pick runner passes the final NanoTrack bbox
                        # captured at the IBVS handoff. Select the current
                        # FastSAM fragment from that exact near-view ROI.
                        roi = tuple(args.bbox)
                        try:
                            index, ys, xs, coverage, occupancy = select_rs_body(
                                masks, roi, depth_image, args.rs_handoff_depth_m, servo.min_stereo_depth)
                        except RuntimeError as exc:
                            if jaw_mask is None or not servo.has_fused:
                                failure = str(exc)
                                continue
                            raw_visible = depth_image >= servo.min_stereo_depth
                            filled = np.where(raw_visible, depth_image, servo.fused)
                            filled[jaw_mask] = np.nan
                            try:
                                index, ys, xs, coverage, occupancy = select_rs_body(
                                    masks, roi, filled, args.rs_handoff_depth_m, servo.min_stereo_depth)
                            except RuntimeError as fused_error:
                                failure = str(fused_error)
                                continue
                            measured = raw_visible & masks[index]
                            layer_depth = float(np.median(filled[ys, xs]))
                            anchors = measured & (abs(depth_image - layer_depth) <= 0.025)
                            if np.count_nonzero(anchors) < 20:
                                failure = "Fused target face lacks raw stereo depth anchors"
                                continue
                            servo.phase(f"RS terminal body: fused recovered the face with "
                                        f"{np.count_nonzero(anchors)} agreeing raw stereo pixels")
                            depth_image = filled
                        mask = masks[index]
                        valid = depth_image[ys, xs]
                        servo.phase(f"RS terminal body: bbox coverage {coverage:.0%}, "
                                    f"minimum middle-band section coverage {occupancy:.0%}, "
                                    f"depth-supported center pixels {len(xs)}")
                        break
                    mask = masks[index]
                    ys, xs = np.nonzero(mask)
                    valid_mask = (np.isfinite(depth_image[ys, xs])
                                  & (depth_image[ys, xs] >= servo.min_stereo_depth)
                                  & (depth_image[ys, xs] < 1.0))
                    ys, xs = ys[valid_mask], xs[valid_mask]
                    depth_values = depth_image[ys, xs]
                    valid = depth_values[np.isfinite(depth_values)
                                         & (depth_values >= servo.min_stereo_depth)
                                         & (depth_values < 1.0)]
                    if valid.size < 50:
                        failure = (f"only {int(valid.size)} in-range depth pixels "
                                   f"of {int(mask.sum())}")
                        continue
                    break
                else:
                    raise RuntimeError(f"RS relative measurement failed: {failure}")
                object_points = np.column_stack(((xs - servo.K[0, 2]) * valid / servo.K[0, 0],
                                                 (ys - servo.K[1, 2]) * valid / servo.K[1, 1], valid))
                center = np.median(object_points, axis=0)
                u, v, z = float(np.median(xs)), float(np.median(ys)), float(np.median(valid))
                if args.rs_terminal_overlay is not None:
                    overlay = servo.rgb.copy()
                    if jaw_mask is not None:
                        overlay[jaw_mask] = (overlay[jaw_mask] * 0.55 + np.array([60, 55, 255])).clip(0, 255).astype(np.uint8)
                    overlay[mask] = (0.6 * overlay[mask] + 0.4 * np.array([20, 230, 65])).astype(np.uint8)
                    overlay[ys, xs] = (0, 170, 255)
                    bx, by, bw, bh = args.bbox
                    cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (255, 255, 255), 2)
                    cv2.drawMarker(overlay, (round(u), round(v)), (0, 0, 255), cv2.MARKER_CROSS, 28, 2)
                    args.rs_terminal_overlay.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(args.rs_terminal_overlay), overlay)
                servo.phase(f"RS relative: FastSAM target {int(mask.sum())} px at "
                            f"({u:.0f},{v:.0f}), depth {z * 1000:.1f} mm from {valid.size} pixels")
                servo.phase(f"RS relative: robust visible-surface point {np.round(center * 1000, 1).tolist()} mm")
                _, _, width, height = cv2.boundingRect(mask.astype(np.uint8))
                tip = np.asarray(args.rs_tip_mm, dtype=float) / 1000.0
                rotation, position, quaternion = servo.end_pose()
                yy, xx = np.indices(depth_image.shape)
                if not args.find_ball and target_hsv is None:
                    bx, by, bw, bh = args.bbox
                    roi_x, roi_y = bx + bw / 2, by + bh / 2
                    near = (abs(xx - roi_x) < 2 * max(width, bw)) & (abs(yy - roi_y) < 2 * max(height, bh))
                    outside = (abs(xx - roi_x) > 0.60 * bw) | (abs(yy - roi_y) > 0.60 * bh)
                    outside &= ~mask
                else:
                    near = (abs(xx - u) < 2 * width) & (abs(yy - v) < 2 * height)
                    outside = (abs(xx - u) > 0.65 * width) | (abs(yy - v) > 0.65 * height)
                scene_depth = np.where(jaw_mask, np.nan, servo.sd) if jaw_mask is not None else depth_image
                up = (rotation @ rs_transform[:3, :3])[2, :]
                try:
                    for depth_limit in (0.45, 0.65):
                        iy, ix = np.nonzero(near & outside & (scene_depth >= servo.min_stereo_depth)
                                            & (scene_depth < depth_limit))
                        depth = scene_depth[iy, ix]
                        points = np.column_stack(((ix - servo.K[0, 2]) * depth / servo.K[0, 0],
                                                  (iy - servo.K[1, 2]) * depth / servo.K[1, 1], depth))
                        points = points[::max(1, len(points) // 2400)]
                        try:
                            plane_center, normal, plane_points = fit_tabletop_plane(points, up)
                        except RuntimeError:
                            if depth_limit == 0.65:
                                raise
                            continue
                        break
                except RuntimeError as exc:
                    raise RuntimeError(f"RS tabletop measurement failed: {exc}") from exc
                residual = abs((plane_points - plane_center) @ normal)
                span = np.ptp(plane_points, axis=0)
                current_clearance = float((tip - plane_center) @ normal - np.quantile(residual, 0.95))
                if args.rs_support_guard_save is None and current_clearance < 0.006:
                    raise RuntimeError("RS relative fingertip clearance below 6 mm")
                support_height = 0.0
                grasp_depth = None
                object_normal = None
                minimum_clearance = 0.0 if args.rs_support_guard_save is not None else 0.006
                fallback_insertion = None
                if args.rs_support_guard_save is not None:
                    # Include the ring just outside the target, which may be a raised
                    # stand even if the larger background fits a lower table plane.
                    object_hull = np.zeros_like(scene_depth, dtype=np.uint8)
                    mask_rows, mask_cols = np.nonzero(mask)
                    hull = cv2.convexHull(np.column_stack((mask_cols, mask_rows)).astype(np.int32))
                    cv2.fillConvexPoly(object_hull, hull, 1)
                    margin = 2 * round(14 * scene_depth.shape[1] / 960) + 1
                    object_edge = cv2.dilate(object_hull, np.ones((margin, margin), np.uint8)).astype(bool)
                    sy, sx = np.nonzero(near & (scene_depth >= servo.min_stereo_depth)
                                        & (scene_depth < 0.45))
                    local_depth = scene_depth[sy, sx]
                    surroundings = np.column_stack(((sx - servo.K[0, 2]) * local_depth / servo.K[0, 0],
                                                    (sy - servo.K[1, 2]) * local_depth / servo.K[1, 1],
                                                    local_depth))
                    camera_to_base = rotation @ rs_transform[:3, :3]
                    camera_origin = position + rotation @ rs_transform[:3, 3]
                    outside_target = ~object_edge[sy, sx]
                    if args.rs_support_height_mm is None:
                        previous = (json.loads(args.rs_support_reference.read_text())
                                    if args.rs_support_reference is not None else {})
                        known_raised_support = previous.get("support_height_m", 0.0) >= 0.012
                        try:
                            support_height = raised_support_height(
                                surroundings[outside_target], plane_center, normal, center,
                                sy[outside_target], sx[outside_target], scene_depth.shape)
                        except RaisedSupportUnresolved:
                            support_height = 0.0
                        if known_raised_support:
                            anchor = np.asarray(previous["support_plane_point_base_m"])
                            previous_normal = np.asarray(previous["normal_base"])
                            expected = float((camera_to_base.T @ (anchor - camera_origin) - plane_center) @ normal)
                            same_plane = (0.012 <= expected <= 0.25
                                          and float(previous_normal @ (camera_to_base @ normal)) >= 0.995)
                            if not same_plane and not args.rs_measure_clearance_only:
                                raise RuntimeError("Earlier support plane disagrees with the current tabletop")
                            if not same_plane:
                                servo.phase("RS prior support plane disagrees; using current support measurement")
                                if support_height == 0.0:
                                    fallback_insertion = 0.008
                            elif support_height == 0.0:
                                try:
                                    support_height = confirm_raised_support(
                                        surroundings, plane_center, normal, center, sy, sx,
                                        scene_depth.shape, expected)
                                except RuntimeError:
                                    support_height = expected + 0.006
                                    fallback_insertion = 0.008
                                    servo.phase("RS raised support not reobserved; retaining the same-run "
                                                "height with 6 mm uncertainty for clearance")
                                else:
                                    servo.phase(f"RS support plane reobserved inside merged mask; "
                                                f"conservative height {support_height * 1000:.1f} mm")
                            elif support_height < expected:
                                servo.phase(f"RS close-view support {support_height * 1000:.1f} mm below "
                                            f"the same-run support plane {expected * 1000:.1f} mm; "
                                            "using the higher measurement")
                                support_height = expected
                        elif support_height == 0.0:
                            fallback_insertion = 0.008
                        if fallback_insertion is not None:
                            servo.phase("RS fallback: verified tabletop; target insertion 8 mm below surface")
                    else:
                        support_height = args.rs_support_height_mm / 1000.0
                    support_plane_point = camera_origin + camera_to_base @ (plane_center + normal * support_height)
                    stereo_tip, _ = jaw_axis_optical(servo.K, servo.baseline, servo.rgb.shape)
                    if args.rs_tip_calibration is not None:
                        servo.spin(0.25)
                        servo.guard_gripper()
                        tips, tip_uncertainty = load_calibrated_tips(
                            args.rs_tip_calibration, servo.K, servo.baseline, servo.rgb.shape,
                            servo.gripper_feedback[0].position,
                        )
                        tip = tips.mean(axis=0)
                    else:
                        # Keep the conservative bracket until both physical tips
                        # have been independently measured for this fixture.
                        tips = np.array([tip, stereo_tip])
                        tip_uncertainty = np.zeros(2)
                    tip_heights = (tips - plane_center) @ normal
                    plane_uncertainty = float(np.quantile(residual, 0.95))
                    current_clearance = float(np.min(tip_heights - tip_uncertainty)) - support_height - plane_uncertainty
                    # Use the depth-supported middle band of the selected
                    # silhouette, including both lateral sides of the target.
                    row_min, row_max = np.quantile(ys, [0.05, 0.95])
                    band = (mask & (yy >= row_min) & (yy <= row_max)
                            & (abs(depth_image - z) <= 0.060)
                            & (depth_image >= servo.min_stereo_depth))
                    by, bx = np.nonzero(band)
                    bz = depth_image[by, bx]
                    contact_points = np.column_stack(((bx - servo.K[0, 2]) * bz / servo.K[0, 0],
                                                     (by - servo.K[1, 2]) * bz / servo.K[1, 1], bz))
                    try:
                        engagement_height = local_engagement_height(contact_points, plane_center, normal)
                    except RuntimeError:
                        if args.rs_relative_fraction != 1.0:
                            raise
                        raw_center = scene_depth[ys, xs]
                        agrees = ((raw_center >= servo.min_stereo_depth)
                                  & (abs(raw_center - valid) <= 0.008)
                                  & (abs(raw_center - z) <= 0.025))
                        # Planning needs a measured aim height. Full-width
                        # coverage belongs to contact verification.
                        engagement_height = central_engagement_height(
                            object_points[agrees], plane_center, normal)
                        servo.phase(f"RS terminal aim height from {np.count_nonzero(agrees)} "
                                    "agreeing raw stereo samples in the target center")
                    else:
                        servo.phase(f"RS local two-sided engagement height "
                                    f"{engagement_height * 1000:.1f} mm above table")
                    object_normal = normal
                    upper_tip_height = float(np.max(tip_heights + tip_uncertainty))
                    grasp_depth = engagement_height - float(np.mean(tip_heights))
                    raw_tip_difference = abs(float(tip_heights[1] - tip_heights[0]))
                    servo.phase(f"RS measured target-to-support height {(engagement_height - support_height) * 1000:.1f} mm; "
                                f"tip height difference {raw_tip_difference * 1000:.1f} mm before calibration uncertainty")
                    servo.phase(f"RS fingertip height bounds: {np.min(tip_heights - tip_uncertainty) * 1000:.1f} "
                                f"to {upper_tip_height * 1000:.1f} mm above table")
                    servo.phase(f"RS support {support_height * 1000:.1f} mm above table, "
                                f"minimum fingertip clearance {minimum_clearance * 1000:.0f} mm")
                # Height of the segmented body above the fitted tabletop. The
                # upper silhouette gives the top surface, so the aim point can
                # be placed at the body's mid height for any object size.
                body_heights = (object_points - plane_center) @ normal
                object_height = float(np.quantile(body_heights, 0.85))
                servo.phase(f"RS relative table plane: {len(plane_points)}/{len(points)} inliers, "
                            f"residual p95 {np.quantile(residual, 0.95) * 1000:.1f} mm, "
                            f"span {np.round(span[:2] * 1000, 1).tolist()} mm, "
                            f"up agreement {normal @ up:.2f}")
                servo.phase(f"RS relative body heights above that plane: "
                            f"p15 {np.quantile(body_heights, 0.15) * 1000:.1f} mm, "
                            f"median {np.median(body_heights) * 1000:.1f} mm, "
                            f"p85 {object_height * 1000:.1f} mm")
                if not 0.005 <= object_height <= 0.25:
                    raise RuntimeError(f"measured body height {object_height * 1000:.1f} mm above the "
                                       "tabletop is outside the graspable range")
                if args.rs_insert_mm is not None:
                    descent = args.rs_insert_mm / 1000.0
                elif grasp_depth is not None:
                    descent = (fallback_insertion if fallback_insertion is not None else
                               min(max(0.010, 0.5 * (engagement_height - support_height)),
                                   args.rs_max_descent_mm / 1000.0))
                else:
                    descent = min(0.5 * object_height, args.rs_max_descent_mm / 1000.0)
                    descent = max(descent, 0.006)
                aim = center - normal * descent
                bias = np.array([float(args.rs_bias_mm[0]), float(args.rs_bias_mm[1]), 0.0]) / 1000.0
                aim = aim + bias
                delta_camera = aim - tip
                delta_base = rotation @ rs_transform[:3, :3] @ delta_camera
                remaining = float(np.linalg.norm(delta_base))
                servo.phase(f"RS relative: measured body height {object_height * 1000:.1f} mm, "
                            f"aim {descent * 1000:.1f} mm below the measured top surface")
                if np.any(bias):
                    servo.phase(f"RS relative: lateral bias {np.round(bias[:2] * 1000, 1).tolist()} mm "
                                "applied to the aim point")
                step_camera = delta_camera * args.rs_relative_fraction
                if grasp_depth is not None and args.rs_relative_fraction == 1.0:
                    requested_insertion = descent
                    if args.rs_measure_clearance_only:
                        required = (requested_insertion or 0.0) - grasp_depth
                        desired = max(0.0, required + (0.001 if requested_insertion is not None else 0.0))
                        servo.phase(f"RS descent from measured target: {desired * 1000:.1f} mm")
                    else:
                        desired, required, allowed = select_grasp_descent(
                            current_clearance, grasp_depth, minimum_clearance,
                            tracking_margin=0.004,
                            fallback_insertion=requested_insertion)
                    if desired <= 0.0:
                        raise RuntimeError("No further descent within the verified grasp window")
                    nominal = -float(step_camera @ normal)
                    step_camera -= (desired - nominal) / float(up @ normal) * up
                    if not args.rs_measure_clearance_only and required > allowed:
                        servo.phase(f"RS clearance-limited descent: surface target needs {required * 1000:.1f} mm, "
                                    f"descending up to {allowed * 1000:.1f} mm before rechecking")
                    elif not args.rs_measure_clearance_only:
                        servo.phase(f"RS verified descent window: {required * 1000:.1f}–{allowed * 1000:.1f} mm; "
                                    f"selected {desired * 1000:.1f} mm")
                elif args.rs_stop_short_mm:
                    descent_mm = -float(step_camera @ up) * 1000.0
                    if descent_mm <= args.rs_stop_short_mm:
                        raise RuntimeError("Terminal target has no remaining descent above the stop-short height")
                    step_camera *= 1.0 - args.rs_stop_short_mm / descent_mm
                step_mm = float(np.linalg.norm(step_camera) * 1000.0)
                if args.rs_max_step_mm is not None and step_mm > args.rs_max_step_mm:
                    raise RuntimeError(f"RS relative correction {step_mm:.1f} mm exceeds "
                                       f"the {args.rs_max_step_mm:.1f} mm limit")
                planned_clearance = current_clearance + float(step_camera @ normal)
                if (not args.rs_measure_clearance_only
                        and min(current_clearance, planned_clearance) + 1e-9 < minimum_clearance):
                    raise RuntimeError(f"Fingertip clearance to table/support would fall to "
                                       f"{min(current_clearance, planned_clearance) * 1000:.1f} mm "
                                       f"with a {minimum_clearance * 1000:.0f} mm minimum")
                step_base = rotation @ rs_transform[:3, :3] @ step_camera
                target = np.eye(4)
                target[:3, :3] = rotation
                target[:3, 3] = position + step_base
                servo.phase(f"RS relative: conservative fingertip distance to the support plane "
                            f"{current_clearance * 1000:.1f} -> {planned_clearance * 1000:.1f} mm")
                servo.phase(f"RS relative: remaining {remaining * 1000:.1f} mm, "
                            f"this step {np.linalg.norm(step_base) * 1000:.1f} mm")
                servo.phase(f"RS relative surface point {np.round(center * 1000, 1).tolist()} mm, "
                            f"mid-height aim {np.round(aim * 1000, 1).tolist()} mm, "
                            f"tip delta {np.round(delta_camera * 1000, 1).tolist()} mm, "
                            f"base delta {np.round(delta_base * 1000, 1).tolist()} mm")
                servo.spin(0.3)
                if args.execute:
                    servo.guard(target)
                elif not (0.10 <= np.hypot(*target[:2, 3]) <= 0.56 and 0.005 <= target[2, 3] <= 0.60):
                    raise RuntimeError("RS relative preview target is outside the arm workspace")
                planner = servo.create_client(GetCartesianPath, "/compute_cartesian_path")
                request = GetCartesianPath.Request()
                request.header.frame_id = "base_link"
                request.group_name = "arm"
                request.link_name = servo.end_frame
                request.start_state.is_diff = True
                request.waypoints = [make_pose_stamped(target, "base_link").pose]
                request.max_step = 0.004
                request.avoid_collisions = True
                request.max_velocity_scaling_factor, request.max_acceleration_scaling_factor = servo.motion_scaling
                if not planner.wait_for_service(timeout_sec=3):
                    raise RuntimeError("MoveIt Cartesian planner unavailable")
                future = planner.call_async(request)
                rclpy.spin_until_future_complete(servo, future, timeout_sec=8)
                plan = future.result() if future.done() else None
                if plan is None or plan.error_code.val != 1:
                    raise RuntimeError("RS relative path could not be planned")
                servo.phase(f"RS relative plan fraction {plan.fraction:.3f}")
                if plan.fraction < 0.999:
                    raise RuntimeError("RS relative path is incomplete, refusing to move")
                path = plan.solution.joint_trajectory
                servo.guard_trajectory(path)
                servo.spin(0.3)
                if args.execute:
                    servo.guard(target)
                if args.rs_support_guard_save is not None:
                    args.rs_support_guard_save.write_text(json.dumps({
                        "normal_base": (rotation @ rs_transform[:3, :3] @ normal).tolist(),
                        "origin_base_m": position.tolist(),
                        "clearance_m": current_clearance,
                        "minimum_m": minimum_clearance,
                        "support_height_m": support_height,
                        "support_plane_point_base_m": support_plane_point.tolist(),
                        "grasp_depth_m": grasp_depth,
                        "object_normal_base": (rotation @ rs_transform[:3, :3] @ object_normal).tolist(),
                    }))
                if not args.execute:
                    if args.rs_relative_preview_save is not None:
                        args.rs_relative_preview_save.write_text(json.dumps({
                            "delta_base_m": step_base.tolist(),
                            "target_base_m": target[:3, 3].tolist(),
                            "clearance_m": planned_clearance,
                        }))
                    servo.phase("RS relative preview complete, no motion sent")
                    return
                servo.guard_gripper()
                if servo.gripper_feedback[0].position < args.rs_min_open_rad:
                    raise RuntimeError(f"RS relative move requires at least {args.rs_min_open_rad:.2f} rad opening")
                if not servo.jarm.wait_for_server(timeout_sec=3):
                    raise RuntimeError("RS trajectory action unavailable")
                future = servo.jarm.send_goal_async(FollowJointTrajectory.Goal(trajectory=path))
                rclpy.spin_until_future_complete(servo, future, timeout_sec=4)
                goal = future.result() if future.done() else None
                if goal is None or not goal.accepted:
                    raise RuntimeError("RS relative trajectory acceptance not confirmed")
                servo.show_direction(target[:3, 3])
                planned = 0.0
                if path.points:
                    stamp = path.points[-1].time_from_start
                    planned = stamp.sec + stamp.nanosec * 1e-9
                result = goal.get_result_async()
                rclpy.spin_until_future_complete(servo, result, timeout_sec=planned + 20.0)
                if not result.done():
                    goal.cancel_goal_async()
                    raise RuntimeError("RS relative trajectory timed out")
                if result.result().status != 4 or result.result().result.error_code != 0:
                    raise RuntimeError("RS relative trajectory failed")
                servo.phase("RS relative move complete")
                return

            if ibvs:
                initial_images = servo.rgb.copy(), servo.right.copy()
                if target_hsv is not None and box_overlap(left_box, args.bbox) < 0.25:
                    raise RuntimeError("selected color does not overlap the requested initial box")
                masks = servo.segment(initial_images[0], masks_only=True)
                mask = masks[select_mask_for_bbox(masks, left_box)
                             if target_hsv is None and not args.find_ball
                             else select_mask(masks, left_box)]
                if target_hsv is not None:
                    mask &= color_mask(initial_images[0]).astype(bool)
                    if np.count_nonzero(mask) < 500:
                        raise RuntimeError("FastSAM and color did not agree on a target")
                initial_box = (tuple(left_box) if target_hsv is None and not args.find_ball
                               else cv2.boundingRect(mask.astype(np.uint8)))
                overlay = initial_images[0].copy()
                overlay[mask] = (overlay[mask] * 0.55 + np.array([50, 230, 70]) * 0.45).astype(np.uint8)
                servo.publish_image(overlay, servo.images["rgb"], servo.seg_pub)
                servo.phase(f"RS IBVS: FastSAM target {initial_box}, right-eye seed {right_box}")
            if args.track_only:
                def track_frame(depth, left, right):
                    servo.wait_frames(after=servo.get_clock().now())
                    return False

                servo.phase("RS NanoTrack live preview")
                servo.approach_dist(initial_box, max_iter=sys.maxsize, hold=0,
                                    right_bbox=right_box, init_frame=initial_images[0],
                                    init_right_frame=initial_images[1], depth_step=track_frame)
                return
            if not args.execute:
                x, _, w, _ = left_box
                a, _, u, _ = right_box
                depth = servo.K[0, 0] * servo.baseline / (x + w / 2 - a - u / 2)
                servo.phase(f"RS preview: synchronized target optical depth {depth * 1000:.1f} mm; "
                            f"URDF joint limits {servo.joint_limits}")
                return

            servo.wait_motors()
            deadline = time.monotonic() + 4.0
            while ((servo.arm_status is None or time.monotonic() - servo.arm_status[1] > 1.0)
                   and time.monotonic() < deadline):
                servo.spin(0.05)
            servo.guard()
            servo.guard_gripper()

            verified_mask_depth = None

            def verify(left, right):
                nonlocal verified_mask_depth
                verified_mask_depth = None
                if target_hsv is None and not args.find_ball:
                    if left is None:
                        raise RuntimeError("Left NanoTrack lost the selected target")
                    x, y, w, h = left
                    if right is not None:
                        a, b, rw, rh = right
                        disparity = x + w / 2 - a - rw / 2
                        vertical = abs(y + h / 2 - b - rh / 2)
                        radius = max(3, min(w, h) // 5)
                        patch = servo.sd[max(0, y + h // 2 - radius):y + h // 2 + radius + 1,
                                         max(0, x + w // 2 - radius):x + w // 2 + radius + 1]
                        valid = patch[np.isfinite(patch) & (patch >= servo.min_stereo_depth)
                                      & (patch < 1.0)]
                        if disparity > 0 and vertical <= 0.35 * min(h, rh) and valid.size >= 30:
                            measured = servo.K[0, 0] * servo.baseline / disparity
                            if 0.177 <= measured <= 0.65 and abs(float(np.median(valid)) - measured) <= 0.08:
                                return left, right, None
                    masks = servo.segment(servo.rgb.copy(), masks_only=True)
                    mask = masks[select_mask_for_bbox(masks, left)].astype(bool)
                    valid = servo.sd[mask]
                    valid = valid[np.isfinite(valid) & (valid >= servo.min_stereo_depth) & (valid < 1.0)]
                    hint = float(np.median(valid)) if valid.size >= 20 else None
                    right, verified_mask_depth = stereo_mask_depth(left, mask, hint=hint)
                    return left, right, SimpleNamespace(rgb=servo.rgb, right=servo.right, bbox=left)
                detected_left, detected_right = stereo_target_boxes()
                if min(box_overlap(left, detected_left), box_overlap(right, detected_right)) < 0.4:
                    raise RuntimeError("RS NanoTrack and stereo target detection disagree")
                return left, right, None

            if coarse:
                from control_msgs.action import FollowJointTrajectory
                from moveit_msgs.srv import GetCartesianPath

                planner = servo.create_client(GetCartesianPath, "/compute_cartesian_path")
                previous = None
                completed = 0
                last_features = last_position = None
                jacobian = np.zeros((3, 3))
                probe = 0
                expected_reduction = False
                stalled_steps = 0
                axis_frames = 0
                handoff_frames = 0
                started_axial = False
                lateral_samples = deque(maxlen=3)
                view_samples = deque(maxlen=3)
                view_progress = None
                min_view_edge = np.inf
                reached_220 = False
                approach_started = time.monotonic()
                stable_samples = deque()
                handheld_status_at = 0.0

                def depth_step(disparity_depth, box, right_box, update_track=None):
                    nonlocal previous, completed, last_features, last_position
                    nonlocal probe, expected_reduction, stalled_steps
                    nonlocal axis_frames, handoff_frames, started_axial, view_progress
                    nonlocal min_view_edge, reached_220, handheld_status_at
                    band_near = args.rs_handoff_near_mm / 1000.0
                    band_far = args.rs_handoff_far_mm / 1000.0
                    x, y, width, height = box
                    cx, cy = x + width // 2, y + height // 2
                    radius = max(3, min(width, height) // 5)
                    depth = servo.sd[cy-radius:cy+radius+1, cx-radius:cx+radius+1]
                    depth_valid = np.isfinite(depth) & (depth >= servo.min_stereo_depth)
                    if target_hsv is not None:
                        region = np.s_[y:y+height, x:x+width]
                        depth = servo.sd[region]
                        depth_valid = (color_mask(servo.rgb)[region].astype(bool)
                                       & np.isfinite(depth) & (depth >= servo.min_stereo_depth))
                    valid = depth[depth_valid]
                    if verified_mask_depth is not None:
                        measured = disparity_depth = verified_mask_depth
                    else:
                        if valid.size < 30:
                            raise RuntimeError(f"RS dense depth has only {valid.size} valid pixels "
                                               "inside the tracked patch")
                        dense_depth = float(np.median(valid))
                        near_only = (args.rs_disparity_only_mm is not None
                                     and disparity_depth <= args.rs_disparity_only_mm / 1000.0)
                        if near_only:
                            # At the stereo floor the dense map mixes the fingers
                            # with the target, so the two-eye disparity leads.
                            if abs(dense_depth - disparity_depth) > 0.120:
                                raise RuntimeError("RS depth sources disagree by more than 120 mm "
                                                   "inside the near range")
                            measured = float(disparity_depth)
                            servo.phase(f"RS near range: using two-eye disparity "
                                        f"{measured * 1000:.1f} mm, dense {dense_depth * 1000:.1f} mm")
                        else:
                            # Box-centre disparity on a low-texture target drifts by
                            # a few pixels, which is a growing depth error with
                            # range, so the tolerance follows the measurement.
                            tolerance = max(0.045, 0.35 * disparity_depth)
                            if target_hsv:
                                tolerance = max(tolerance, 0.06)
                            if abs(dense_depth - disparity_depth) > tolerance:
                                raise RuntimeError(f"RS dense depth {dense_depth * 1000:.1f} mm disagrees with "
                                                   f"the two-eye disparity {disparity_depth * 1000:.1f} mm "
                                                   f"by more than {tolerance * 1000:.0f} mm")
                            measured = dense_depth
                    servo.phase(f"RS coarse target optical depth {measured * 1000:.1f} mm")
                    if not ibvs and previous is not None:
                        if not 0.002 < previous - measured < 0.030:
                            raise RuntimeError("new stereo frame did not confirm the expected approach")
                        if completed == args.rs_coarse_steps:
                            return True
                    previous = measured

                    if verified_mask_depth is not None:
                        # FastSAM runs synchronously. Drain motor feedback
                        # before validating the next movement.
                        servo.spin(0.25)
                    servo.guard()
                    servo.guard_gripper()
                    state = json.loads((ROOT / ".handeye/state.json").read_text())
                    if (state["frame"] != servo.end_frame or abs(time.time() - state["stamp"]) > 0.5
                            or not np.allclose(state["joints"], servo.q, atol=0.01, rtol=0)):
                        raise RuntimeError("RS FK is stale or disagrees with joint feedback")
                    target = np.eye(4)
                    target[:3] = np.asarray(state["T"]).reshape(3, 4)
                    shift = np.array([0., 0., -0.010])
                    motion_scaling = servo.motion_scaling
                    fast_view = False
                    if use_handoff_rotation:
                        motion_scaling = (0.055, 0.045) if args.rs_handheld_follow else (0.075, 0.060)
                        tip, axis = jaw_axis_optical(servo.K, servo.baseline, servo.rgb.shape)
                        if axis[2] <= 0:
                            raise RuntimeError("RS jaw axis does not point into the stereo workspace")
                        # Disparity and the eye centers describe the same stereo
                        # correspondence. Dense depth independently checks it above.
                        center = np.linalg.solve(servo.K, [cx, cy, 1.]) * disparity_depth
                        from_tip = center - tip
                        axial = float(from_tip @ axis)
                        lateral = from_tip - axial * axis
                        rx, ry, rw, rh = right_box
                        desired = axis_point_at_depth(tip, axis, disparity_depth)
                        axis_pixel = project_axis_point(desired, servo.K)
                        view_pixel = stereo_target_view(
                            axis_pixel, servo.K[0, 0] * servo.baseline / disparity_depth, disparity_depth,
                            servo.rgb.shape, servo.right.shape, box, right_box)
                        edge = min(x, y, servo.rgb.shape[1] - x - width,
                                   servo.rgb.shape[0] - y - height, rx, ry,
                                   servo.right.shape[1] - rx - rw, servo.right.shape[0] - ry - rh)
                        min_view_edge = min(min_view_edge, edge)
                        if args.rs_handheld_follow:
                            nearest = min(measured, disparity_depth)
                            if nearest < band_near:
                                stable_samples.clear()
                                if time.monotonic() - handheld_status_at >= 1.0:
                                    servo.phase(f"RS handheld holding position: dense {measured * 1000:.1f} mm, "
                                                f"box disparity {disparity_depth * 1000:.1f} mm, inside near bound")
                                    handheld_status_at = time.monotonic()
                                servo.wait_frames(after=servo.get_clock().now())
                                return False
                            if nearest <= band_far:
                                stamp = servo.last_frame_stamp / 1e9
                                world = target[:3, :3] @ (rs_transform[:3, :3] @ center
                                                          + rs_transform[:3, 3]) + target[:3, 3]
                                stable_samples.append((stamp, world))
                                while len(stable_samples) > 4 and stamp - stable_samples[1][0] >= 0.7:
                                    stable_samples.popleft()
                                positions = np.asarray([sample[1] for sample in stable_samples])
                                spread = np.linalg.norm(positions - np.median(positions, axis=0), axis=1).max()
                                duration = stamp - stable_samples[0][0]
                                if len(stable_samples) >= 4 and duration >= 0.7 and spread <= 0.012:
                                    servo.phase(f"RS handheld target settled at {nearest * 1000:.1f} mm, "
                                                f"position variation {spread * 1000:.1f} mm")
                                    return True
                                if time.monotonic() - handheld_status_at >= 1.0:
                                    servo.phase(f"RS handheld waiting in stand-off: {nearest * 1000:.1f} mm, "
                                                f"{len(stable_samples)} samples over {duration:.2f} s, "
                                                f"position variation {spread * 1000:.1f} mm")
                                    handheld_status_at = time.monotonic()
                                servo.wait_frames(after=servo.get_clock().now())
                                return False
                            stable_samples.clear()
                        if not reached_220 and measured <= 0.220:
                            reached_220 = True
                            servo.phase(f"RS 220 mm: {time.monotonic() - approach_started:.1f} s, "
                                        f"{completed} trajectories, min edge {min_view_edge:.0f} px")
                        if min(measured, disparity_depth) <= band_far:
                            # Range alone ends the approach. The jaw-axis
                            # reference and the box-centre disparity both carry
                            # more error than the depth itself here, and the
                            # terminal stage measures the real displacement.
                            lateral_now = float(np.linalg.norm(lateral)) * 1000.0
                            servo.phase(f"RS IBVS handoff: {measured * 1000:.1f} mm at the "
                                        f"{band_far * 1000:.0f} mm band edge, "
                                        f"jaw-axis offset {lateral_now:.1f} mm")
                            return True
                        # A far point on the jaw axis can project beyond the
                        # shared view. Approach a visible point at that depth
                        # first, rather than steering the target out of frame.
                        if not np.allclose(view_pixel, axis_pixel) or edge < 12:
                            axis_frames = handoff_frames = 0
                            started_axial = False
                            lateral_samples.clear()
                            error_px = np.asarray([cx, cy]) - view_pixel
                            view_error = np.linalg.solve(servo.K, [*error_px, 0.]) * disparity_depth
                            view_samples.append(view_error)
                            correction = 0.6 * np.median(view_samples, axis=0) + 0.4 * view_error
                            nearest_depth = min(measured, disparity_depth)
                            depth_difference = abs(measured - disparity_depth)
                            far = nearest_depth >= 0.280
                            ample_view = edge >= 48 and depth_difference <= 0.020
                            fast_view = far and ample_view and args.rs_handoff_save is not None
                            forward_range = nearest_depth - band_far
                            boost = 0.0
                            if fast_view:
                                # Increase travel only where both views have
                                # room and independent measured depths agree.
                                boost = min(
                                    np.clip((forward_range - 0.020) / 0.060, 0., 1.),
                                    np.clip((edge - 48) / 72, 0., 1.),
                                    np.clip((0.020 - depth_difference) / 0.012, 0., 1.),
                                )
                                motion_scaling = ((0.16 + 0.06 * boost, 0.14 + 0.04 * boost)
                                                  if args.rs_handheld_follow else
                                                  (0.20 + 0.07 * boost, 0.16 + 0.05 * boost))
                            elif far and ample_view:
                                motion_scaling = (0.09, 0.075) if args.rs_handheld_follow else (0.12, 0.095)
                            max_lateral = (min(0.036 + 0.009 * boost, edge * disparity_depth / (2 * servo.K[0, 0]))
                                           if fast_view else (0.020 if far and ample_view else 0.010))
                            correction *= min(0.90, max_lateral / max(np.linalg.norm(correction), 1e-9))
                            # Forward travel stops at the handoff band so the
                            # terminal stage owns the remaining distance.
                            max_forward = 0.035 + 0.015 * boost if fast_view else (
                                0.016 if nearest_depth >= 0.220 else 0.008)
                            if fast_view:
                                forward_range += min(0.008, (band_far - band_near) / 2)
                            view_step = min(max_forward, max(0., (1.0 if fast_view else 0.70) * forward_range))
                            view_step *= np.clip((edge - 12) / 20, 0., 1.)
                            error = float(np.linalg.norm(error_px))
                            slow_at, stop_at = (30., 85.) if far and ample_view else (18., 42.)
                            view_step *= np.clip((stop_at - error) / (stop_at - slow_at), 0., 1.)
                            if fast_view and edge >= 120 and forward_range >= 0.070 and depth_difference <= 0.012:
                                # A large setpoint error can coexist with plenty
                                # of room in both cameras. Blend limited forward
                                # travel into the initial lateral correction.
                                view_step = max(view_step, min(0.020, 0.40 * max_forward))
                            shift_camera = correction + np.array([0., 0., view_step])
                            if np.linalg.norm(shift_camera) > max(max_lateral, max_forward):
                                shift_camera *= max(max_lateral, max_forward) / np.linalg.norm(shift_camera)
                            if (view_progress is None or view_progress[1] - measured >= 0.008
                                    or view_progress[2] - error >= 10):
                                view_progress = (completed, measured, error)
                            elif not args.rs_handheld_follow and completed - view_progress[0] >= 18:
                                lateral_now = float(np.linalg.norm(lateral)) * 1000.0
                                if min(measured, disparity_depth) <= band_far:
                                    servo.phase(f"RS IBVS handoff at the band after the view "
                                                f"stalled: {measured * 1000:.1f} mm, "
                                                f"{lateral_now:.1f} mm lateral offset")
                                    return True
                                raise RuntimeError(f"RS view approach stalled after 18 trajectories: "
                                                   f"depth {measured * 1000:.1f} mm, view error {error:.0f} px, "
                                                   f"jaw-axis offset {lateral_now:.1f} mm")
                            servo.phase(f"RS KEEP TARGET IN VIEW: edge {edge:.0f} px, "
                                        f"depth {measured * 1000:.1f} mm, "
                                        f"forward {view_step * 1000:.1f} mm")
                            if np.linalg.norm(shift_camera) < 0.0005:
                                if min(measured, disparity_depth) <= band_far and edge >= 12:
                                    # At the stand-off the view of the jaw axis
                                    # cannot be improved any further, so hand
                                    # over with the measured lateral offset.
                                    stand_off_mm = float(np.linalg.norm(lateral)) * 1000.0
                                    if stand_off_mm <= 10.0:
                                        servo.phase(f"RS IBVS handoff: {measured * 1000:.1f} mm, "
                                                    f"{stand_off_mm:.1f} mm lateral at stand-off")
                                        return True
                                    raise RuntimeError(
                                        f"RS jaw-axis target remains outside the shared stereo view at "
                                        f"stand-off with {stand_off_mm:.1f} mm lateral offset")
                                servo.wait_frames(after=servo.get_clock().now())
                                return False
                            shift = target[:3, :3] @ rs_transform[:3, :3] @ shift_camera
                        else:
                            view_samples.clear()
                            view_progress = None
                            shift = None
                    if use_handoff_rotation and shift is None:
                        eye_errors = [
                            np.linalg.norm([cx, cy] - project_axis_point(desired, servo.K)),
                            np.linalg.norm([rx + rw / 2, ry + rh / 2]
                                           - project_axis_point(desired, servo.K, servo.baseline)),
                        ]
                        lateral_samples.append(lateral)
                        filtered = np.median(lateral_samples, axis=0)
                        filtered -= (filtered @ axis) * axis
                        lateral_mm = np.linalg.norm(lateral) * 1000
                        aligned = lateral_mm <= 8 and max(eye_errors) <= 14
                        axis_frames = axis_frames + 1 if aligned else 0
                        started_axial |= axis_frames >= 2
                        nearest_depth = min(measured, disparity_depth)
                        farthest_depth = max(measured, disparity_depth)
                        band_near = args.rs_handoff_near_mm / 1000.0
                        band_far = args.rs_handoff_far_mm / 1000.0
                        in_band = nearest_depth >= band_near and farthest_depth <= band_far
                        handoff_frames = handoff_frames + 1 if aligned and in_band and axial > 0 else 0
                        if handoff_frames >= 3:
                            servo.phase(f"RS IBVS handoff: {measured * 1000:.1f} mm, three aligned frames")
                            return True
                        if handoff_frames or (aligned and not started_axial):
                            servo.wait_frames(after=servo.get_clock().now())
                            return False
                        # Both the current and filtered observations constrain
                        # forward speed. The raw value catches sudden drift.
                        speed_error_mm = max(lateral_mm, np.linalg.norm(filtered) * 1000)
                        blend = min(np.clip((24 - speed_error_mm) / 16, 0., 1.),
                                    np.clip((36 - max(eye_errors)) / 22, 0., 1.))
                        blend *= np.clip((edge - 8) / 24, 0., 1.)
                        # Bias the median toward the newest sample for a turn
                        # or a rapid correction while retaining outlier damping.
                        correction = 0.6 * filtered + 0.4 * lateral
                        correction *= min(0.70, 0.010 / max(np.linalg.norm(correction), 1e-9))
                        axial_step = 0.
                        if started_axial and axial > 0 and not in_band:
                            depth_error = (nearest_depth - (band_near + 0.005)
                                           if nearest_depth < band_near
                                           else farthest_depth - (band_far - 0.005))
                            axial_step = blend * np.clip(depth_error / axis[2], -0.006, 0.012)
                        shift_camera = correction + axis * axial_step
                        servo.phase(f"RS {'BLENDED APPROACH' if axial_step else 'ALIGN AXIS'}: "
                                    f"L/R {np.round(eye_errors, 1).tolist()} px, "
                                    f"lateral {lateral_mm:.1f} mm, depth {measured * 1000:.1f} mm, "
                                    f"axial step {axial_step * 1000:+.1f} mm")
                        if np.linalg.norm(shift_camera) < 0.0005:
                            servo.wait_frames(after=servo.get_clock().now())
                            return False
                        shift = target[:3, :3] @ rs_transform[:3, :3] @ shift_camera
                    elif ibvs and not use_handoff_rotation:
                        position = target[:3, 3].copy()
                        image_center = (np.asarray(servo.rgb.shape[:2][::-1]) - 1) / 2
                        if args.rs_tip_px is not None:
                            image_center = np.asarray(args.rs_tip_px, dtype=float)
                            servo.phase(f"RS IBVS setpoint: gripper tip pixel {image_center.tolist()}")
                        # Convert pixels to approximate metric offsets for balanced gains.
                        offset = (np.array([cx, cy]) - image_center) * measured / np.diag(servo.K)[:2]
                        features = np.r_[offset, measured - 0.200]
                        servo.phase(f"RS IBVS: pixel error {np.round([cx, cy] - image_center, 1)}, "
                                    f"optical depth {measured * 1000:.1f} mm")
                        handoff_error = abs(np.array([cx, cy]) - image_center)
                        if (args.rs_handoff and 0.187 <= measured <= 0.210
                                and np.all(handoff_error <= [40, 28])):
                            servo.phase(f"RS IBVS handoff: {measured * 1000:.1f} mm, "
                                        "ready for one-shot stereo measurement")
                            return True
                        if np.max(handoff_error) <= 10 and abs(features[2]) <= 0.008:
                            return True
                        if use_handoff_rotation and last_position is None:
                            camera_rotation = target[:3, :3] @ rs_transform[:3, :3]
                            jacobian[:] = -camera_rotation.T
                            probe = 3
                            expected_reduction = True
                            servo.phase("RS IBVS: initialized from wrist camera rotation")
                        if last_position is not None:
                            motion = position - last_position
                            change = features - last_features
                            if np.linalg.norm(motion) < 0.002:
                                raise RuntimeError("RS feedback did not confirm the commanded IBVS movement")
                            if probe <= 3 and not expected_reduction:
                                axis = probe - 1
                                if abs(motion[axis]) < 0.002:
                                    raise RuntimeError("RS IBVS probe did not move on the requested axis")
                                jacobian[:, axis] = change / motion[axis]
                            else:
                                stalled_steps = 0 if np.linalg.norm(features) < np.linalg.norm(last_features) else stalled_steps + 1
                                if stalled_steps >= 3:
                                    raise RuntimeError("RS IBVS error stopped decreasing")
                                update = np.outer(change - jacobian @ motion, motion) / (motion @ motion)
                                jacobian[:] += (0.2 if use_handoff_rotation else 1.0) * update
                        if probe < 3:
                            shift = np.eye(3)[probe] * 0.008
                            probe += 1
                        else:
                            if np.linalg.cond(jacobian) > 25:
                                raise RuntimeError("RS IBVS observed Jacobian is poorly conditioned")
                            shift = np.linalg.solve(jacobian, -0.45 * features)
                            shift *= min(1.0, 0.008 / max(np.linalg.norm(shift), 1e-9))
                            expected_reduction = True
                        last_position, last_features = position, features
                    target[:3, 3] += shift
                    servo.guard(target)
                    request = GetCartesianPath.Request()
                    request.header.frame_id = "base_link"
                    request.group_name = "arm"
                    request.link_name = servo.end_frame
                    request.start_state.is_diff = True
                    request.max_step = 0.004
                    request.avoid_collisions = True
                    request.max_velocity_scaling_factor, request.max_acceleration_scaling_factor = motion_scaling
                    if not planner.wait_for_service(timeout_sec=3):
                        raise RuntimeError("MoveIt Cartesian planner unavailable")

                    def plan_coarse(candidate):
                        servo.guard(candidate)
                        request.waypoints = [make_pose_stamped(candidate, "base_link").pose]
                        future = planner.call_async(request)
                        rclpy.spin_until_future_complete(servo, future, timeout_sec=5)
                        return future.result() if future.done() else None

                    def complete(candidate_plan):
                        return (candidate_plan is not None and candidate_plan.error_code.val == 1
                                and candidate_plan.fraction >= 0.999
                                and candidate_plan.solution.joint_trajectory.points)

                    planning_started = time.monotonic()
                    plan = plan_coarse(target)
                    if fast_view and not complete(plan):
                        shift *= 0.5
                        target[:3, 3] -= shift
                        request.max_velocity_scaling_factor = 0.09
                        request.max_acceleration_scaling_factor = 0.075
                        servo.phase(f"RS coarse path retry: half step ({np.linalg.norm(shift) * 1000:.1f} mm)")
                        plan = plan_coarse(target)
                    if use_handoff_rotation:
                        lo, hi = servo.joint_limits[3]

                        def joint4_margin(candidate_plan):
                            trajectory = candidate_plan.solution.joint_trajectory
                            index = trajectory.joint_names.index("joint4")
                            positions = np.array([point.positions[index] for point in trajectory.points])
                            return np.minimum(positions - lo, hi - positions)

                        start_margin = min(servo.q[3] - lo, hi - servo.q[3])
                        margin = joint4_margin(plan) if complete(plan) else None
                        if margin is None or margin.min() < 0.12:
                            # Roll about the sightline to the measured target,
                            # keeping the translated camera center fixed.
                            camera_rotation = target[:3, :3] @ rs_transform[:3, :3]
                            camera_center = target[:3, 3] + target[:3, :3] @ rs_transform[:3, 3]
                            ray = camera_rotation @ (np.linalg.solve(servo.K, [cx, cy, 1.]) * disparity_depth) - shift
                            ray /= np.linalg.norm(ray)
                            for angle in (5.0, -5.0, 10.0, -10.0, 16.0, -16.0):
                                candidate = target.copy()
                                reoriented = Rotation.from_rotvec(ray * np.deg2rad(angle)).as_matrix() @ camera_rotation
                                candidate[:3, :3] = reoriented @ rs_transform[:3, :3].T
                                candidate[:3, 3] = camera_center - candidate[:3, :3] @ rs_transform[:3, 3]
                                alternate = plan_coarse(candidate)
                                if not complete(alternate):
                                    continue
                                alternate_margin = joint4_margin(alternate)
                                minimum = min(start_margin - 0.005, 0.10)
                                if (alternate_margin.min() >= minimum
                                        and alternate_margin[-1] >= max(0.12, start_margin + 0.025)):
                                    plan, target = alternate, candidate
                                    servo.phase(f"RS coarse wrist roll {angle:+.0f} deg: Joint4 margin "
                                                f"{start_margin:.3f} -> {alternate_margin[-1]:.3f} rad")
                                    view_samples.clear()
                                    lateral_samples.clear()
                                    break
                            else:
                                fraction = 0.0 if plan is None else plan.fraction
                                raise RuntimeError(f"RS coarse planning could not preserve Joint4 clearance "
                                                   f"({start_margin:.3f} rad, straight path {fraction:.1%})")
                    if not complete(plan):
                        fraction = 0.0 if plan is None else plan.fraction
                        raise RuntimeError(f"RS coarse Cartesian path incomplete ({fraction:.1%})")
                    path = plan.solution.joint_trajectory
                    if fast_view:
                        servo.phase(f"RS coarse planned step {np.linalg.norm(shift) * 1000:.1f} mm, "
                                    f"velocity/acceleration scales {request.max_velocity_scaling_factor:.3f}/"
                                    f"{request.max_acceleration_scaling_factor:.3f}")
                    servo.guard_trajectory(path)
                    servo.guard(target)
                    if not np.allclose(state["joints"], servo.q, atol=0.01, rtol=0):
                        raise RuntimeError("RS joint start changed during planning")
                    if not servo.jarm.wait_for_server(timeout_sec=3):
                        raise RuntimeError("RS trajectory action unavailable")
                    dispatch_started = time.monotonic()
                    future = servo.jarm.send_goal_async(FollowJointTrajectory.Goal(trajectory=path))
                    rclpy.spin_until_future_complete(servo, future, timeout_sec=4)
                    goal = future.result() if future.done() else None
                    if goal is None or not goal.accepted:
                        raise RuntimeError("RS coarse trajectory acceptance not confirmed")
                    servo.show_direction(target[:3, 3])
                    result = goal.get_result_async()
                    tracked_updates = 0
                    endpoint_frame = None
                    if update_track is None:
                        rclpy.spin_until_future_complete(servo, result, timeout_sec=15)
                    else:
                        endpoint = np.array([path.points[-1].positions[path.joint_names.index(f"joint{i}")]
                                             for i in range(1, 7)])
                        deadline = time.monotonic() + 15
                        last_handheld_measurement = time.monotonic()
                        try:
                            while not result.done() and time.monotonic() < deadline:
                                rclpy.spin_once(servo, timeout_sec=0.02)
                                if result.done():
                                    break
                                check_joint3_temperature()
                                stamp = servo.rgb_pair[0] if servo.rgb_pair is not None else 0
                                age = servo.get_clock().now().nanoseconds - stamp
                                boxes = update_track() if 0 <= age <= 150_000_000 else None
                                if boxes:
                                    tracked_updates += 1
                                    if args.rs_handheld_follow:
                                        left_track, right_track = boxes
                                        disparity = (left_track[0] + left_track[2] / 2
                                                     - right_track[0] - right_track[2] / 2)
                                        vertical = (left_track[1] + left_track[3] / 2
                                                    - right_track[1] - right_track[3] / 2)
                                        if disparity > 2 and abs(vertical) <= 0.35 * min(left_track[3], right_track[3]):
                                            last_handheld_measurement = time.monotonic()
                                        if disparity > servo.K[0, 0] * servo.baseline / band_near:
                                            raise RuntimeError("Handheld target entered the stand-off boundary")
                                    if np.allclose(servo.q, endpoint, atol=0.008, rtol=0):
                                        endpoint_frame = stamp
                                if args.rs_handheld_follow and time.monotonic() - last_handheld_measurement > 0.55:
                                    raise RuntimeError("Handheld follow lost fresh binocular measurements")
                        except (Exception, KeyboardInterrupt):
                            cancel = goal.cancel_goal_async()
                            rclpy.spin_until_future_complete(servo, cancel, timeout_sec=3)
                            raise
                    if not result.done():
                        cancel = goal.cancel_goal_async()
                        rclpy.spin_until_future_complete(servo, cancel, timeout_sec=3)
                        raise RuntimeError("RS coarse trajectory timed out")
                    if result.result().status != 4 or result.result().result.error_code != 0:
                        raise RuntimeError("RS coarse trajectory failed")
                    execution_finished = time.monotonic()
                    completed += 1
                    age = servo.get_clock().now().nanoseconds - servo.last_frame_stamp
                    reuse_frame = (endpoint_frame is not None and endpoint_frame == servo.last_frame_stamp
                                   and 0 <= age <= 150_000_000
                                   and np.allclose(servo.q, endpoint, atol=0.008, rtol=0))
                    if not reuse_frame:
                        servo.wait_frames(after=servo.get_clock().now())
                    if update_track is not None:
                        servo.phase(f"RS coarse stereo in motion: {tracked_updates} updates, "
                                    f"endpoint frame {'reused' if reuse_frame else 'refreshed'}")
                        duration = path.points[-1].time_from_start
                        planned = duration.sec + duration.nanosec * 1e-9
                        servo.phase(f"RS coarse segment {completed}: plan/check "
                                    f"{dispatch_started - planning_started:.2f} s, "
                                    f"trajectory {execution_finished - dispatch_started:.2f} s "
                                    f"(planned {planned:.2f} s), "
                                    f"frame wait {time.monotonic() - execution_finished:.2f} s")
                    return False

                if ibvs:
                    left_box = initial_box
                    left_image, right_image = initial_images
                    servo.wait_frames(after=servo.get_clock().now())
                else:
                    left_box, right_box = seed()
                    left_image, right_image = servo.rgb, servo.right
                iteration_limit = 100 if use_handoff_rotation else (60 if ibvs else args.rs_coarse_steps + 1)
                if args.rs_handheld_follow:
                    iteration_limit = None
                if not servo.approach_dist(left_box, max_iter=iteration_limit,
                                           right_bbox=right_box, hold=0,
                                           init_frame=left_image, init_right_frame=right_image,
                                           verify_target=verify, depth_step=depth_step,
                                           track_in_motion=use_handoff_rotation and args.rs_handoff_save is not None):
                    if use_handoff_rotation:
                        servo.phase(f"RS approach ended after {time.monotonic() - approach_started:.1f} s, "
                                    f"{completed} trajectories, min edge {min_view_edge:.0f} px")
                    raise RuntimeError("RS coarse approach did not complete")
                if ibvs:
                    if use_handoff_rotation:
                        servo.phase(f"RS coarse approach completed in {time.monotonic() - approach_started:.1f} s, "
                                    f"{completed} trajectories, min edge {min_view_edge:.0f} px")
                    servo.phase("RS IBVS handoff complete" if args.rs_handoff else "RS IBVS centered at 200 mm")
                    if args.rs_handoff_save is not None:
                        if servo.last_track_box is None:
                            raise RuntimeError("IBVS handoff did not retain the target's final tracked bbox")
                        x, y, w, h = servo.last_track_box
                        patch = servo.sd[max(0, y):y+h, max(0, x):x+w]
                        values = patch[np.isfinite(patch) & (patch >= servo.min_stereo_depth)
                                       & (patch < 1.0)]
                        if values.size < 20:
                            raise RuntimeError("IBVS handoff bbox has too few valid stereo pixels")
                        args.rs_handoff_save.parent.mkdir(parents=True, exist_ok=True)
                        args.rs_handoff_save.write_text(json.dumps({
                            "bbox": [int(x), int(y), int(w), int(h)],
                            "depth_m": float(np.median(values)),
                            "valid_depth_px": int(values.size),
                            "image_size": [int(servo.rgb.shape[1]), int(servo.rgb.shape[0])],
                            "stamp_ns": int(servo.images["rgb"].stamp.sec * 1_000_000_000
                                            + servo.images["rgb"].stamp.nanosec),
                        }, indent=2))
                        servo.phase(f"RS handoff saved target bbox {servo.last_track_box}, "
                                    f"depth {np.median(values) * 1000:.1f} mm")
                else:
                    servo.phase("RS coarse approach verified")
                return

            left_box, right_box = seed()
            rotation, position, _ = servo.end_pose()
            camera_in_base = np.eye(4)
            camera_in_base[:3, :3] = rotation
            camera_in_base[:3, 3] = position
            camera_in_base = camera_in_base @ rs_transform
            x, y, width, height = left_box

            frame = SimpleNamespace(intrinsics=servo.K, stereo=servo.sd,
                                    bbox=left_box, camera_in_base=camera_in_base)
            servo.table_top, _ = table_surface(frame, x + width / 2, y + height / 2, position)
            for label, track, distance in (
                ("APPROACH", servo.approach_dist, 0.10),
                ("ALIGN", servo.align_dist, 0.05),
            ):
                left_box, right_box = seed()
                servo.phase(f"RS {label}: dual NanoTrack to {distance * 1000:.0f} mm")
                if not track(left_box, stop_dist=distance, right_bbox=right_box, hold=0,
                             init_frame=servo.rgb, init_right_frame=servo.right, verify_target=verify):
                    raise RuntimeError(f"RS {label.lower()} did not converge")
            servo.phase("RS approach and alignment complete")
            return

        pad_rois = getattr(args, "pad_depth_rois", None)
        if pad_rois:
            sys.path.insert(0, str(ROOT / "depth"))
            from mono_fusion import build_disparity

            servo.wait_frames(after=servo.get_clock().now())
            left, right, intrinsics = servo.rgb, servo.right, servo.K.copy()
            servo.segment(left, masks_only=True)
            roi = orange_ball_box(left) if args.find_ball else args.bbox
            object_mask = servo.masks[select_mask(servo.masks, roi, args.object_id)]
            # Recompute from the same rectified RGB pair. The published depth
            # is clipped at 177 mm and cannot recover closer pad samples.
            disparity = build_disparity(left, right, 320, speckle_window=24, min_component=12)
            valid = (disparity > 0) & (disparity < 319)
            depth_values = np.divide(intrinsics[0, 0] * servo.baseline * 1000, disparity,
                                 out=np.zeros_like(disparity), where=valid)
            pad_bands = []
            pad_pixels = []
            object_depth = None
            for index in range(3):
                if index == 2:
                    mask = cv2.erode(object_mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                    label = "target"
                else:
                    x, y, w, h = pad_rois[index * 4:(index + 1) * 4]
                    if min(x, y) < 0 or min(w, h) <= 0 or x + w > left.shape[1] or y + h > left.shape[0]:
                        raise RuntimeError("pad ROI lies outside the left image")
                    mask = np.zeros(left.shape[:2], dtype=bool)
                    mask[y:y + h, x:x + w] = True
                    mask &= ~object_mask
                    label = f"pad {index + 1}"
                rows, cols = np.nonzero(mask & valid)
                samples = depth_values[rows, cols]
                if index < 2 and samples.size:
                    # The pad is the foreground surface. Keep the nearby
                    # cluster so background visible in the box cannot dominate.
                    foreground = samples <= np.percentile(samples, 20) + 8
                    rows, cols, samples = rows[foreground], cols[foreground], samples[foreground]
                if samples.size < 8:
                    servo.phase(f"{label}: insufficient valid depth ({samples.size} pixels)")
                    continue
                low, median, high = np.percentile(samples, [10, 50, 90])
                servo.phase(f"{label}: {samples.size} pixels, median {median:.2f} mm, "
                            f"P10–P90 {low:.2f}–{high:.2f} mm")
                if index == 2:
                    object_depth = (low, median, high)
                else:
                    pad_bands.append((low, median, high))
                    pad_pixels.append(np.column_stack((cols, rows)))
            verdict = "undetermined"
            if len(pad_bands) == 2 and object_depth is not None:
                centers = np.array([np.median(pixels, axis=0) for pixels in pad_pixels])
                axis = centers[1] - centers[0]
                separation = np.linalg.norm(axis)
                if separation > 0:
                    axis /= separation
                    rows, cols = np.nonzero(object_mask)
                    target = np.column_stack((cols, rows)) @ axis
                    left_edge = np.max(pad_pixels[0] @ axis)
                    right_edge = np.min(pad_pixels[1] @ axis)
                    clearance = min(target.min() - left_edge, right_edge - target.max())
                    offset = np.median(target) - (left_edge + right_edge) / 2
                    centered = right_edge > left_edge and clearance > 0
                    servo.phase(f"visual centering {'pass' if centered else 'fail'}: "
                                f"offset {offset:+.1f} px, minimum side clearance {clearance:+.1f} px")
                    pad_low = max(pad[0] for pad in pad_bands)
                    pad_high = min(pad[2] for pad in pad_bands)
                    if pad_low <= pad_high:
                        overlap = min(object_depth[2], pad_high) - max(object_depth[0], pad_low)
                        gap = object_depth[1] - np.mean([pad[1] for pad in pad_bands])
                        servo.phase(f"depth alignment {'pass' if overlap >= 0 else 'fail'}: "
                                    f"target minus pads {gap:+.2f} mm, overlap {overlap:+.2f} mm")
                        verdict = "inside" if centered and overlap >= 0 else "outside"
                    else:
                        servo.phase("depth alignment undetermined: pad depth bands are disjoint")
            servo.phase(f"grasp region: {verdict}")
            servo.spin(0.2)
            return
        if args.find_ball:
            first = None
            last_error = "no observation pose available"
            deadline = time.monotonic() + 5.0
            while servo.q is None and time.monotonic() < deadline:
                servo.spin(0.05)
            pans = (0.0, -0.20, 0.20, -0.40, 0.40) if args.execute else (0.0,)
            if resume_view and servo.q is not None:
                settled = servo.q.copy()
                servo.spin(0.35)
                if np.max(np.abs(servo.q - settled)) <= 0.01:
                    servo.wait_motors()
                    servo.guard()
                    servo.phase("SEARCH: validating the recovered stationary view")
                    try:
                        first, right = servo.observation(after=servo.get_clock().now(), find_ball=True)
                        u, v, _, point = ball_measurement(first)
                        table_surface(first, u, v, point)
                    except (RuntimeError, TransformException) as exc:
                        first = None
                        servo.phase(f"SEARCH: recovered view rejected: {exc}")
            for pan in pans if first is None else ():
                target = np.array(OBSERVATION_JOINTS)
                target[0] += pan
                if servo.q is None or np.max(np.abs(servo.q - target)) > 0.05:
                    if not args.execute:
                        raise RuntimeError("read-only ball search requires the arm at the observation pose")
                    servo.wait_motors()
                    servo.spin(0.3)
                    servo.guard()
                    servo.phase(f"SEARCH: moving to observation pan {pan:+.2f} rad")
                    result = subprocess.run([sys.executable, str(Path(__file__).with_name("moveit_joint.py")),
                                             *map(str, target)])
                    if result.returncode:
                        raise RuntimeError("observation move failed or did not reach its joint targets")
                    servo.spin(0.3)
                if servo.q is None or np.max(np.abs(servo.q - target)) > 0.05:
                    raise RuntimeError("observation pose has not been reached")
                try:
                    first, right = servo.observation(after=servo.get_clock().now(), find_ball=True)
                    break
                except (RuntimeError, TransformException) as exc:
                    last_error = str(exc)
                    servo.phase(f"SEARCH: observation pan {pan:+.2f} rad rejected: {exc}")
            if first is None:
                raise RuntimeError(f"ball search exhausted its observation poses: {last_error}")
        else:
            first, right = servo.observation(args.bbox, args.object_id)
        if not args.execute:
            if args.find_ball:
                servo.phase("PREVIEW: ball located from the observation pose")
            elif args.direct:
                direct_grasp(first)
            elif first is not None:
                pose, width = servo.grasp_candidate(first)
                xyz = pose.pose.position
                servo.phase(f"PREVIEW HGGD: base XYZ=({xyz.x:.3f}, {xyz.y:.3f}, {xyz.z:.3f}) m "
                            f"width={width * 1000:.1f} mm; no hardware motion")
            else:
                servo.phase("PREVIEW: no hardware motion")
            servo.spin(0.4)
            return
        servo.wait_motors()
        # Model loading in observation() blocks callbacks; refresh motor
        # samples before the freshness check.
        servo.spin(0.3)
        servo.guard()
        servo.guard_gripper()
        table_top = -0.007
        geometric_fallback = False
        if args.find_ball:
            u, v, _, p_base = ball_measurement(first)
            servo.table_top, _ = table_surface(first, u, v, p_base)
        if args.direct:
            servo.phase("DIRECT: top grasp from the initial view")
            near = first
            pose, width, table_top = direct_grasp(first)
        elif args.find_ball:
            servo.approach_ball_ibvs(first)
            servo.phase("HGGD: detect after stereo IBVS")
            near, _ = servo.observation(after=servo.get_clock().now(), find_ball=True)
            u, v, radius, p_base = ball_measurement(near)
            table_top, _ = table_surface(near, u, v, p_base)
            if abs(table_top - servo.table_top) > 0.015:
                raise RuntimeError("table height differs by over 15 mm between the observation and grasp views")
            table_top = servo.table_top = max(table_top, servo.table_top)
            try:
                pose, width = servo.grasp_candidate(near)
                if width < 1.6 * radius:
                    raise RuntimeError("HGGD opening is too narrow for the measured ball")
                transform = pose_to_matrix(pose.pose)
                # HGGD reports the contact frame. Back off to end_link.
                transform[:3, 3] -= L_TIP * transform[:3, 0]
                if pose.pose.position.z < table_top + tip_clearance or transform[2, 0] > -0.5:
                    raise RuntimeError("HGGD pose does not meet the downward approach and table clearance limits")
                pose = make_pose_stamped(transform, "base_link", near.header.stamp)
            except RuntimeError as exc:
                servo.publish_image(np.zeros_like(near.rgb), near.header, servo.hggd_pub)
                servo.phase(f"GEOMETRY: using tracked ball after HGGD rejection: {exc}")
                pose, width, table_top = direct_grasp(near, table_floor=table_top)
                geometric_fallback = True
        else:
            servo.phase("APPROACH: dual NanoTrack to 100 mm")
            if not servo.approach_dist(first.bbox, right_bbox=right, hold=0,
                                       init_frame=first.rgb, init_right_frame=first.right):
                raise RuntimeError("100 mm approach did not converge")
            cached = None
            try:
                cached, right = servo.observation(servo.last_track_box, after=servo.get_clock().now())
            except (RuntimeError, TransformException) as exc:
                servo.phase(f"APPROACH OBSERVATION: {exc}")
            if cached is None:
                raise RuntimeError("no reliable target observation before final alignment")
            servo.phase("ALIGN: dual NanoTrack to 50 mm")
            if not servo.align_dist(cached.bbox, right_bbox=right, hold=0,
                                    tol=0.008,
                                    init_frame=cached.rgb, init_right_frame=cached.right):
                raise RuntimeError("50 mm alignment did not converge")
            servo.phase("HGGD: detect on the tracked target")
            try:
                near, _ = servo.observation(servo.last_track_box, after=servo.get_clock().now())
            except TargetDepthUnavailable as exc:
                servo.phase(f"NEAR OBSERVATION: {exc}; using the earlier observation")
                near = cached
            pose, width = servo.grasp_candidate(near)
            contact = pose_to_matrix(pose.pose)
            u, v = np.median(np.argwhere(near.mask), axis=0)[::-1]
            table_top, _ = table_surface(near, u, v, contact[:, 3])
            servo.table_top = table_top
            # The network pose is at the contact point, while MoveIt drives end_link.
            contact[:3, 3] -= L_TIP * contact[:3, 0]
            pose = make_pose_stamped(contact, "base_link", near.header.stamp)

        measure_end = None
        if args.find_ball and not args.mono_terminal:
            center, radius = stereo_ball_center(
                near.rgb, near.right, near.intrinsics, servo.baseline, servo.min_stereo_depth,
            )
            reference = (near.camera_in_base[:3, :3] @ center + near.camera_in_base[:3, 3], radius)
            measure_end = lambda: servo.measure_relative_end(reference, ball=True)
        elif not args.find_ball and not args.direct:
            try:
                reference = WristTargetReference(
                    WristFrame(near.rgb, near.stereo, near.intrinsics, near.header),
                    near.mask, near.camera_in_base,
                )
                measure_end = lambda: servo.measure_relative_end(reference)
            except RuntimeError as exc:
                servo.phase(f"VERIFY disabled: {exc}")
        options = dict(dry_run=False, auto_detect=False, auto_enable=False,
                       motion_backend="moveit", moveit_ik_link="end_link",
                       moveit_velocity_scaling=0.12, moveit_acceleration_scaling=0.10,
                       gripper_max_effort=0.25,
                       fail_on_empty_close=True, fail_on_verify=True,
                       refine_at_pregrasp=False,
                       finger_offset=0.0,
                       table_center=[0.28, 0.0, table_top - 0.01],
                       table_dimensions=[0.70, 0.70, 0.02])
        executor_node = GraspExecutor(
            embedded=True,
            parameter_overrides=[Parameter(key, value=value) for key, value in options.items()],
            measure_end=measure_end,
            motion_guard=servo.guard,
            trajectory_guard=servo.guard_trajectory,
            on_motion=servo.show_direction,
            terminal_approach=servo.mono_ball_terminal if args.mono_terminal else None,
        )
        callbacks = MultiThreadedExecutor(num_threads=2)
        callbacks.add_node(executor_node)
        spinner = threading.Thread(target=callbacks.spin, daemon=True)
        spinner.start()
        from concurrent.futures import ThreadPoolExecutor

        def run_pick():
            servo.guard_gripper()
            if not args.find_ball:
                return executor_node.run_selected(pose, width)
            if not geometric_fallback:
                frames = executor_node._build_frames(pose, width)
                backend = executor_node._moveit
                backend.wait_ready()
                seed = backend.current_joints()
                for phase in ("pre", "end", "lift"):
                    servo.guard(frames[phase])
                    seed = backend.compute_ik(frames[phase], seed=seed, timeout=0.5)
                    if seed is None or not servo.in_limits(seed)[0]:
                        break
                else:
                    return executor_node.run_selected(pose, width)
                print("GEOMETRY: HGGD pose failed IK; trying the tracked ball geometry", flush=True)
                fallback_pose, fallback_width, _ = direct_grasp(near, table_floor=table_top)
            else:
                fallback_pose, fallback_width = pose, width
            backend = executor_node._moveit
            backend.wait_ready()
            q = backend.current_joints()
            target = fallback_pose.pose.position
            tip = np.array([target.x, target.y, target.z - L_TIP])
            radial = np.array([target.x, target.y, 0.0])
            radial /= np.linalg.norm(radial)
            closing = np.array([-radial[1], radial[0], 0.0])
            lower, upper = np.array(SAFE_LIMITS).T
            for tilt in (0, 15, 25, 35):
                angle = np.deg2rad(tilt)
                approach = np.sin(angle) * radial - np.array([0, 0, np.cos(angle)])
                transform = np.eye(4)
                transform[:3, :3] = np.column_stack((approach, closing, np.cross(approach, closing)))
                transform[:3, 3] = tip - L_TIP * approach
                candidate = make_pose_stamped(transform, "base_link", near.header.stamp)
                frames = executor_node._build_frames(candidate, fallback_width)
                seed = q
                for phase in ("pre", "end", "lift"):
                    servo.guard(frames[phase])
                    seed = backend.compute_ik(frames[phase], seed=seed, timeout=0.5)
                    if seed is None or not np.all((lower <= seed) & (seed <= upper)):
                        break
                else:
                    print(f"SEARCH: selected grasp tilt {tilt} degrees after IK checks", flush=True)
                    return executor_node.run_selected(candidate, fallback_width)
            return False, "no grasp tilt passed IK for pregrasp, descent and lift"

        try:
            # FastSAM and HGGD can block subscriptions while computing the pose.
            servo.spin(0.3)
            with ThreadPoolExecutor(max_workers=1) as worker:
                pending = worker.submit(run_pick)
                try:
                    while not pending.done() and rclpy.ok():
                        servo.spin(0.05)
                    if not rclpy.ok():
                        servo.stopped.set()
                    success, message = pending.result()
                except KeyboardInterrupt:
                    servo.stopped.set()
                    raise
                if not success:
                    raise RuntimeError(message)
                servo.phase("DONE: " + message)
        finally:
            callbacks.shutdown()
            spinner.join()
            executor_node.destroy_node()
    except Exception as exc:
        servo.stopped.set()
        servo.phase(f"STOP: {exc}")
        servo.spin(0.2)
        raise
    finally:
        for pub in (servo.track_pub, servo.trackr_pub):
            pub.publish(String(data="0,0,0,0,0"))
        servo.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    try:
        run_with_recovery(parser_args())
    except (RuntimeError, ValueError) as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1) from exc
