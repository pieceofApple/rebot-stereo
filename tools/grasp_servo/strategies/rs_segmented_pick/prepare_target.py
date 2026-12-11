"""Move from RS zero to observation and publish a FastSAM target-selection image."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_srvs.srv import Trigger

HERE = Path(__file__).resolve().parent
ORANGE_DIR = HERE.parent / "rs_orange_pick"
sys.path.insert(0, str(ORANGE_DIR))
sys.path.insert(0, str(HERE.parents[1]))

from rs_pick_cycle import JOINTS, OBSERVATION
from segmented_cycle import MIN_OPEN_TARGET, OPEN_TARGET, SegmentedCycle
from hardware_wrist_feedback import image_array


class TargetPrep(SegmentedCycle):
    def __init__(self):
        self.frames = {key: {} for key in ("left", "right", "depth", "stereo_depth")}
        super().__init__()
        self.create_subscription(Image, "/rebot_hardware/stereo/depth_stereo",
                                 partial(self.record_frame, "stereo_depth"),
                                 qos_profile_sensor_data)
        self.create_subscription(Image, "/rebot_hardware/stereo/depth",
                                 partial(self.record_frame, "depth"),
                                 qos_profile_sensor_data)

        self.observe(CameraInfo, "/rebot_hardware/stereo/left/camera_info", "left_info")
        self.observe(CameraInfo, "/rebot_hardware/stereo/right/camera_info", "right_info")
        self.depth_request = self.create_client(Trigger, "/rebot_hardware/stereo/request_depth")

    def observe(self, msg_type, topic, key, qos=qos_profile_sensor_data):
        if key in ("left", "right"):
            self.create_subscription(msg_type, topic, partial(self.record_frame, key), qos)
        else:
            super().observe(msg_type, topic, key, qos)

    def record_frame(self, key, msg):
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        frames = self.frames[key]
        frames[stamp] = msg
        if len(frames) > 48:
            del frames[min(frames)]
        self.latest[key] = (msg, time.monotonic())


def synced_frames(node, timeout=5.0, *, require_depth=True, require_stereo_depth=False):
    capture_start = node.get_clock().now().nanoseconds
    keys = ["left", "right"]
    if require_depth or require_stereo_depth:
        keys.append("depth")
    if require_stereo_depth:
        keys.append("stereo_depth")
    deadline = time.monotonic() + timeout
    request_at = time.monotonic() + 0.65
    requested = False
    while time.monotonic() < deadline:
        node.poll(0.05)
        stamps = set.intersection(*(set(node.frames[key]) for key in keys))
        stamp = max(stamps, default=0)
        if stamp >= capture_start:
            images = [image_array(node.frames[key][stamp], node.frames[key][stamp].encoding) for key in keys]
            if require_stereo_depth:
                return tuple(images)
            if not require_depth:
                images.append(None)
            return (*images, stamp / 1e9)
        if (len(keys) > 2 and not requested and time.monotonic() >= request_at
                and node.depth_request.service_is_ready()):
            node.depth_request.call_async(Trigger.Request())
            requested = True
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
            node.raise_to_observation()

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
