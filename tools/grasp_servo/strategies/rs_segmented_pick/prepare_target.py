"""Move from RS zero to observation and publish a FastSAM target-selection image."""

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

HERE = Path(__file__).resolve().parent
ORANGE_DIR = HERE.parent / "rs_orange_pick"
sys.path.insert(0, str(ORANGE_DIR))
sys.path.insert(0, str(HERE.parents[1]))

from rs_pick_cycle import JOINTS, OBSERVATION
from segmented_cycle import MIN_OPEN_TARGET, OPEN_TARGET, SegmentedCycle
from hardware_wrist_feedback import image_array


class TargetPrep(SegmentedCycle):
    def __init__(self):
        super().__init__()
        self.depth_msg = None
        self.stereo_depth_msg = None
        self.create_subscription(Image, "/rebot_hardware/stereo/depth_stereo",
                                 lambda msg: setattr(self, "stereo_depth_msg", msg),
                                 qos_profile_sensor_data)
        self.create_subscription(Image, "/rebot_hardware/stereo/depth",
                                 lambda msg: setattr(self, "depth_msg", msg),
                                 qos_profile_sensor_data)

        self.observe(CameraInfo, "/rebot_hardware/stereo/left/camera_info", "left_info")
        self.observe(CameraInfo, "/rebot_hardware/stereo/right/camera_info", "right_info")


def synced_frames(node, timeout=5.0, *, require_depth=True, require_stereo_depth=False):
    capture_start = node.get_clock().now().nanoseconds / 1e9
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        node.poll(0.05)
        left = node.latest.get("left", (None, 0))[0]
        right = node.latest.get("right", (None, 0))[0]
        depth = node.depth_msg
        stereo_depth = node.stereo_depth_msg
        if require_stereo_depth and stereo_depth is None:
            continue
        if left is None or right is None or (require_depth and depth is None):
            continue
        def stamp(msg):
            return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        stamps = [stamp(left), stamp(right)]
        if require_depth:
            stamps.append(stamp(depth))
        if require_stereo_depth:
            stamps.append(stamp(stereo_depth))
            if len(set(stamps)) != 1:
                continue
        if min(stamps) >= capture_start and max(abs(t - stamps[0]) for t in stamps) <= 0.035:
            if require_stereo_depth:
                return (image_array(left, "bgr8"), image_array(right, "bgr8"),
                        image_array(depth, depth.encoding), image_array(stereo_depth, stereo_depth.encoding))
            return (image_array(left, "bgr8"), image_array(right, "bgr8"),
                    image_array(depth, depth.encoding) if require_depth else None, stamps[0])
    raise RuntimeError("No fresh synchronized left/right/depth frame")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/workspace/out/rs_segmented_pick"))
    parser.add_argument("--open-rad", type=float, default=OPEN_TARGET)
    parser.add_argument("--at-observation", action="store_true",
                        help="capture at the verified observation pose without moving the arm")
    args = parser.parse_args()
    if not MIN_OPEN_TARGET <= args.open_rad <= OPEN_TARGET:
        parser.error(f"--open-rad must be in [{MIN_OPEN_TARGET:.2f}, {OPEN_TARGET:.2f}]")

    from ultralytics import FastSAM

    rclpy.init()
    node = TargetPrep()
    try:
        node.sync()
        if args.at_observation:
            if np.max(np.abs(node.joint_position() - OBSERVATION)) > 0.035:
                raise RuntimeError("Capture requires the verified RS observation pose")
        elif np.max(np.abs(node.joint_position())) > 0.060:
            raise RuntimeError("Preparation starts only from the verified six-axis zero pose")
        opened = node.open_gripper(args.open_rad)
        print(f"Gripper observation opening: {opened:.3f} rad", flush=True)
        if not args.at_observation:
            node.move_joints(OBSERVATION, "RS observation pose")

        left, right, depth, stamp = synced_frames(node)
        model = FastSAM("/workspace/yolo/FastSAM-s.pt")
        result = model(left, device="cpu", retina_masks=True, imgsz=640,
                       conf=0.25, iou=0.7, verbose=False)[0]
        masks = (result.masks.data.cpu().numpy() > 0.5
                 if result.masks is not None else np.zeros((0, *left.shape[:2]), bool))
        if masks.shape[1:] != left.shape[:2]:
            masks = np.stack([cv2.resize(mask.astype(np.uint8),
                                          (left.shape[1], left.shape[0]),
                                          interpolation=cv2.INTER_NEAREST).astype(bool)
                              for mask in masks]) if len(masks) else masks

        args.output.mkdir(parents=True, exist_ok=True)
        overlay = left.copy()
        palette = np.random.RandomState(7).randint(45, 255, (len(masks), 3))
        rows = []
        for object_id, mask in enumerate(masks):
            area = int(mask.sum())
            if area < 80:
                continue
            x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
            values = depth[mask]
            values = values[np.isfinite(values) & (values >= 0.177) & (values < 1.5)]
            overlay[mask] = (0.48 * overlay[mask] + 0.52 * palette[object_id]).astype(np.uint8)
            cv2.rectangle(overlay, (x, y), (x + w, y + h),
                          tuple(int(v) for v in palette[object_id]), 1)
            cv2.putText(overlay, f"{object_id}", (x, max(18, y - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                        tuple(int(v) for v in palette[object_id]), 2)
            rows.append({"object_id": object_id, "bbox": [x, y, w, h], "area_px": area,
                         "valid_depth_px": int(values.size),
                         "median_depth_m": float(np.median(values)) if values.size else None})
        cv2.imwrite(str(args.output / "left_fastsam.jpg"), overlay)
        cv2.imwrite(str(args.output / "left_rgb.jpg"), left)
        cv2.imwrite(str(args.output / "right_rgb.jpg"), right)
        np.savez_compressed(args.output / "fastsam_masks.npz", masks=masks, depth=depth)
        node.sync()
        metadata = {"stamp": stamp, "image_size": [left.shape[1], left.shape[0]],
                    "observation_joints": dict(zip(JOINTS, node.joint_position().tolist())),
                    "gripper_rad": node.health().position, "instances": rows}
        (args.output / "instances.json").write_text(json.dumps(metadata, indent=2))
        print(f"FastSAM result: {args.output / 'left_fastsam.jpg'}", flush=True)
        print(f"Instances: {args.output / 'instances.json'}", flush=True)
        print("Select the target from left_fastsam.jpg, then pass its bbox as x y width height.", flush=True)
        for item in rows:
            print("ID {object_id}: bbox={bbox}, area={area_px}, depth_px={valid_depth_px}, "
                  "median_depth_m={median_depth_m}".format(**item), flush=True)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
