"""B601-DM hardware workflow. Preview is read-only unless --execute is supplied."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


class TargetDepthUnavailable(RuntimeError):
    """The selected object is still visible, but stereo support is incomplete."""


@dataclass
class TargetFrame:
    rgb: np.ndarray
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
    parser.add_argument("--execute", action="store_true", help="Send motion to the real B601-DM")
    args = parser.parse_args()
    if args.execute and args.bbox is None:
        parser.error("--execute requires --bbox; FastSAM object IDs are frame-local")
    if args.bbox is not None and (min(args.bbox[:2]) < 0 or min(args.bbox[2:]) <= 0):
        parser.error("--bbox requires positive width and height and a nonnegative origin")
    return args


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


def run(args):
    import rclpy
    from geometry_msgs.msg import Pose, PoseArray
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.parameter import Parameter
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    from tf2_ros import TransformException

    sys.path[:0] = [str(ROOT / "ros2_ws/src/rebot_stereo_grasp"), str(ROOT / "tools/hggd")]
    from hardware_wrist_feedback import WristFrame, WristTargetReference, image_array
    from rebot_stereo_grasp.executor_node import GraspExecutor
    from rebot_stereo_grasp.geometry import make_pose_stamped, transform_to_matrix
    from rebot_stereo_grasp.hardware_limits import WRIST_MIN_DEPTH_M, WRIST_MIN_DEPTH_MM
    from servo_node import SAFE_LIMITS, Servo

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
            super().__init__(stereo_prefix="/rebot_hardware/stereo", track_prefix="/rebot_hardware/servo")
            self.fused = None
            self.last_track_box = None
            self.create_subscription(Image, "/rebot_hardware/stereo/depth", self._fused, qos_profile_sensor_data)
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
                    if self.K is not None:
                        self.wrist_frame = WristFrame(self.rgb, self.sd, self.K.copy(), self.images["rgb"])
                    self.pending_frames = {key: value for key, value in self.pending_frames.items() if key > newest}
                elif len(self.pending_frames) > 12:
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

        def publish_image(self, image, header, pub):
            image = np.ascontiguousarray(image)
            pub.publish(Image(header=header, height=image.shape[0], width=image.shape[1],
                              encoding="bgr8", step=image.strides[0], data=image.tobytes()))

        def phase(self, text):
            print(text, flush=True)
            self.phase_pub.publish(String(data=text))

        def wait_frames(self, after=None):
            deadline = time.monotonic() + 4.
            while time.monotonic() < deadline:
                if self.K is not None and all(k in self.images for k in ("rgb", "right", "sd", "fused")):
                    stamps = [Time.from_msg(h.stamp).nanoseconds for h in self.images.values()]
                    now = self.get_clock().now().nanoseconds
                    same_size = (self.rgb.shape == self.right.shape and
                                 self.rgb.shape[:2] == self.sd.shape == self.fused.shape)
                    if (same_size and min(stamps) > 0 and max(stamps) - min(stamps) <= 50_000_000
                            and 0 <= now - min(stamps) <= 450_000_000
                            and (after is None or min(stamps) > after.nanoseconds)):
                        return
                self.spin(0.05)
            latest = max(self.pending_frames.values(), key=len, default={})
            age = (self.get_clock().now().nanoseconds - self.last_frame_stamp) / 1e9
            shapes = {name: getattr(self, name).shape for name in self.images}
            state = (f"last complete frame age {age:.2f}s, intrinsics={self.K is not None}, frames={shapes}"
                     if self.last_frame_stamp else f"received {sorted(latest)}")
            raise RuntimeError(f"no fresh synchronized left/right/stereo frames ({state})")

        def guard(self, pose=None):
            if self.stopped.is_set() or not args.execute or not self.health() or self.q is None or not self.in_limits(self.q)[0]:
                raise RuntimeError("motion blocked by B601-DM joint or motor checks")
            if len(self.motor_time) != 6 or min(self.motor_time.values()) < time.monotonic() - 1.0:
                raise RuntimeError("motor feedback is stale")
            if pose is not None:
                x, y, z = pose[:3, 3]
                if not (0.10 <= np.hypot(x, y) <= 0.56 and 0.03 <= z <= 0.60):
                    raise RuntimeError("terminal command outside the hardware workspace")

        def guard_trajectory(self, trajectory):
            joints = list(trajectory.joint_names)
            order = [joints.index(f"joint{i}") for i in range(1, 7)]
            if not trajectory.points:
                raise RuntimeError("MoveIt returned an empty joint trajectory")
            lower, upper = np.array(SAFE_LIMITS).T
            for point in trajectory.points:
                q = np.asarray(point.positions)[order]
                if not np.isfinite(q).all() or np.any(q < lower) or np.any(q > upper):
                    raise RuntimeError("MoveIt trajectory exceeds B601-DM joint limits")

        def show_direction(self, point):
            try:
                tf = self.buf.lookup_transform("base_link", "end_link", Time())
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
            self.guard()
            self.show_direction(pos)
            if not super().move_pose(pos, quat, dur, validate_plan=True):
                return False
            self.wait_frames(after=self.get_clock().now())
            return True

        def observation(self, roi=None, object_id=None):
            self.wait_frames()
            rgb, fused, stereo = self.rgb.copy(), self.fused.copy(), self.sd.copy()
            if not self.has_fused:
                self.get_logger().warning("Fused depth missing for frozen frame; using its SGBM depth",
                                          throttle_duration_sec=2.)
            header = self.images["rgb"]
            stamp = Time.from_msg(header.stamp)
            self.segment(rgb)
            masks = self.masks
            preview = rgb.copy()
            for i, mask in enumerate(masks):
                if not mask.any():
                    continue
                x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
                cv2.rectangle(preview, (x, y), (x + w, y + h), (255, 230, 120), 1)
                cv2.putText(preview, str(i), (x, max(y, 15)), 0, 0.65, (255, 230, 120), 2)
            if roi is None and object_id is None:
                self.publish_image(preview, header, self.seg_pub)
                self.phase(f"OBSERVE: {len(masks)} FastSAM masks")
                return None, None
            mask = masks[select_mask(masks, roi, object_id)]
            preview[mask] = (0.55 * rgb[mask] + 0.45 * np.array([50, 230, 70])).astype(np.uint8)
            self.publish_image(preview, header, self.seg_pub)
            bbox = cv2.boundingRect(mask.astype(np.uint8))
            x, y, w, h = bbox
            good = mask & (stereo >= self.min_stereo_depth) & (stereo < 1.5)
            samples = stereo[good]
            if samples.size < 20 or samples.size / mask.sum() < 0.25:
                raise TargetDepthUnavailable("selected FastSAM mask has insufficient stereo depth within the 177 mm optical range")
            z = float(np.median(samples))
            right_x = int(round(x - self.K[0, 0] * self.baseline / z))
            right_box = (max(0, right_x), y, min(w + min(0, right_x), rgb.shape[1] - max(0, right_x)), h)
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
            frame = TargetFrame(rgb, fused, stereo, mask, bbox, self.K.copy(), end @ extrinsic, header)
            return frame, right_box

        def measure_relative_end(self, reference):
            # This is called by the terminal worker; only the main thread spins
            # subscriptions. Wait for a fresh synchronized batch after settling.
            time.sleep(0.25)
            after = self.get_clock().now().nanoseconds
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not self.stopped.is_set():
                frame = self.wrist_frame
                if frame is not None:
                    stamp = Time.from_msg(frame.header.stamp)
                    if stamp.nanoseconds > after:
                        try:
                            end = self.buf.lookup_transform("base_link", "end_link", stamp)
                            camera = self.buf.lookup_transform("end_link", frame.header.frame_id, stamp)
                        except TransformException:
                            time.sleep(0.02)
                            continue
                        return reference.observed_end(frame, transform_to_matrix(end.transform),
                                                      transform_to_matrix(camera.transform))
                time.sleep(0.02)
            raise RuntimeError("no fresh synchronized wrist depth and tool TF after settling")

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
            grasps = detected["grasps6d"]
            self.publish_image(draw_axes(frame.rgb, grasps, frame.intrinsics), frame.header, self.hggd_pub)
            if not grasps:
                raise RuntimeError("HGGD found no 6-DoF grasp for the tracked target")
            selected = next((g for g in grasps if 0.005 <= float(g["width"]) <= 0.086), None)
            if selected is None:
                raise RuntimeError("no HGGD candidate fits the calibrated gripper width")
            local = np.eye(4)
            local[:3, :3] = selected["rotation"]
            local[:3, 3] = selected["translation"]
            if not np.isfinite(local).all():
                raise RuntimeError("HGGD candidate contains non-finite values")
            return make_pose_stamped(frame.camera_in_base @ local, "base_link", frame.header.stamp), selected["width"]

    cv2.setNumThreads(2)
    rclpy.init()
    servo = HardwareServo()
    try:
        first, right = servo.observation(args.bbox, args.object_id)
        if not args.execute:
            if first is not None:
                pose, width = servo.grasp_candidate(first)
                xyz = pose.pose.position
                servo.phase(f"PREVIEW HGGD: base XYZ=({xyz.x:.3f}, {xyz.y:.3f}, {xyz.z:.3f}) m "
                            f"width={width * 1000:.1f} mm; no hardware motion")
            else:
                servo.phase("PREVIEW: no hardware motion")
            servo.spin(0.4)
            return
        servo.wait_motors()
        servo.guard()
        servo.phase("APPROACH: dual NanoTrack to 100 mm")
        if not servo.approach_dist(first.bbox, right_bbox=right, hold=0):
            raise RuntimeError("100 mm approach did not converge")
        cached = None
        try:
            cached, right = servo.observation(servo.last_track_box)
        except (RuntimeError, TransformException) as exc:
            servo.phase(f"APPROACH OBSERVATION: {exc}")
        if cached is None:
            raise RuntimeError("no reliable target observation before final alignment")
        servo.phase("ALIGN: dual NanoTrack to 50 mm")
        if not servo.align_dist(cached.bbox, right_bbox=right, hold=0):
            raise RuntimeError("50 mm alignment did not converge")
        servo.phase("HGGD: detect on the tracked target")
        try:
            near, _ = servo.observation(servo.last_track_box)
        except TargetDepthUnavailable as exc:
            servo.phase(f"NEAR OBSERVATION: {exc}; using the earlier observation")
            near = cached
        pose, width = servo.grasp_candidate(near)

        reference = WristTargetReference(
            WristFrame(near.rgb, near.stereo, near.intrinsics, near.header),
            near.mask, near.camera_in_base,
        )
        options = dict(dry_run=False, auto_detect=False, auto_enable=False,
                       motion_backend="moveit", moveit_ik_link="end_link",
                       moveit_velocity_scaling=0.12, moveit_acceleration_scaling=0.10,
                       fail_on_empty_close=True, fail_on_verify=True)
        executor_node = GraspExecutor(
            embedded=True,
            parameter_overrides=[Parameter(key, value=value) for key, value in options.items()],
            measure_end=lambda: servo.measure_relative_end(reference),
            motion_guard=servo.guard,
            trajectory_guard=servo.guard_trajectory,
            on_motion=servo.show_direction,
        )
        callbacks = MultiThreadedExecutor(num_threads=2)
        callbacks.add_node(executor_node)
        spinner = threading.Thread(target=callbacks.spin, daemon=True)
        spinner.start()
        from concurrent.futures import ThreadPoolExecutor
        try:
            with ThreadPoolExecutor(max_workers=1) as worker:
                pending = worker.submit(executor_node.run_selected, pose, width)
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
        run(parser_args())
    except (RuntimeError, ValueError) as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1) from exc
