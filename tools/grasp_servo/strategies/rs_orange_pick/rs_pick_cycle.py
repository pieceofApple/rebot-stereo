"""Run the RS orange-picking cycle from a verified six-axis zero pose."""
import argparse
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

import cv2
import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Pose
from moveit_msgs.msg import Constraints, JointConstraint
from moveit_msgs.srv import GetCartesianPath, GetMotionPlan
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, DurabilityPolicy, QoSProfile
from rclpy.time import Time
from rebotarm_msgs.msg import ArmStatus, JointMotorState
from rebotarm_msgs.srv import SetGripper
from sensor_msgs.msg import Image, JointState
from tf2_ros import Buffer, TransformListener

STRATEGY_DIR = Path(__file__).resolve().parent
GRASP_SERVO_DIR = STRATEGY_DIR.parents[1]
sys.path.insert(0, str(GRASP_SERVO_DIR))

from hardware_wrist_feedback import image_array
from servo_node import RS_URDF, urdf_arm_limits


JOINTS = [f"joint{i}" for i in range(1, 7)]
OBSERVATION = (-0.089741, 1.006323, 1.535945, -1.181585, -0.010738, 0.046021)
TIP_MM = ("32.4", "-20.2", "159.7")
HAND_EYE = STRATEGY_DIR / "handeye.json"
OPEN_TARGET = 4.70


def normalize_opening(position, travel=4.712):
    """Map a raw encoder turn back onto the configured jaw travel."""
    centre = 0.5 * travel
    return position + 2.0 * math.pi * round((centre - position) / (2.0 * math.pi))


class Cycle(Node):
    closed_tolerance = 0.008

    def __init__(self):
        super().__init__("rs_pick_cycle")
        self.latest = {}
        self.torque = []
        self.limits = dict(zip(JOINTS, urdf_arm_limits(RS_URDF)))
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.observe(ArmStatus, "/rebotarm_rs/arm_status", "arm",
                     QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.observe(JointMotorState, "/rebotarm_rs/gripper/state", "grip")
        self.observe(JointState, "/rebotarm_rs/joint_states", "joints")
        for side in ("left", "right"):
            self.observe(Image, f"/rebot_hardware/stereo/{side}/image_raw", side)
        self.gripper_client = self.create_client(SetGripper, "/rebotarm_rs/gripper/set")
        self.joint_planner = self.create_client(GetMotionPlan, "/plan_kinematic_path")
        self.cartesian_planner = self.create_client(GetCartesianPath, "/compute_cartesian_path")
        self.trajectory = ActionClient(self, FollowJointTrajectory, "/rebotarm_rs/follow_joint_trajectory")

    def observe(self, msg_type, topic, key, qos=qos_profile_sensor_data):
        def receive(msg):
            stamp = time.monotonic()
            if key == "grip":
                # The rs-00 encoder can report one extra turn after power
                # cycling, while the driver loop already works on the
                # unwrapped value. Normalise here so both agree.
                msg.position = normalize_opening(msg.position)
            self.latest[key] = msg, stamp
            if key == "grip":
                self.torque.append((stamp, msg.torque))
        self.create_subscription(msg_type, topic, receive, qos)

    def poll(self, seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.02)

    def feedback(self, key, age=0.5):
        msg, received = self.latest.get(key, (None, 0.0))
        if msg is None or time.monotonic() - received > age:
            raise RuntimeError(f"Missing fresh {key} feedback")
        return msg

    def sync(self):
        self.poll(0.8)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if {"arm", "grip", "joints"} <= self.latest.keys():
                self.health(idle=True)
                return
            self.poll(0.08)
        raise RuntimeError("RS feedback is unavailable")

    def health(self, *, idle=False):
        arm = self.latest["arm"][0]
        grip = self.feedback("grip")
        self.feedback("joints")
        if (not arm.enabled or not arm.control_loop_active or arm.error_codes
                or list(arm.per_joint_status_code) != [2] * 6
                or (idle and arm.state_machine != "IDLE")):
            raise RuntimeError("RS arm is not ready")
        if grip.status_code != 2 or not -0.020 <= grip.position <= 4.712:
            raise RuntimeError(f"Gripper feedback outside operating range: {grip.position:.3f} rad")
        return grip

    def wait(self, future, timeout):
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        if not future.done():
            raise RuntimeError("ROS request timed out")
        return future.result()

    def call(self, client, request, timeout=8):
        if not client.wait_for_service(timeout_sec=5):
            raise RuntimeError(f"Service unavailable: {client.srv_name}")
        return self.wait(client.call_async(request), timeout)

    def set_gripper(self, target, effort=0.0):
        self.health(idle=True)
        self.torque.clear()
        result = self.call(self.gripper_client, SetGripper.Request(
            position=float(target), max_effort=float(effort)), timeout=5)
        if not result.success:
            raise RuntimeError(f"Gripper target rejected or timed out at {target:.3f} rad")

    def open_gripper(self, target):
        print(f"Opening gripper toward {target:.3f} rad", flush=True)
        tolerance = 0.012 if target == OPEN_TARGET else 0.020
        for _ in range(70):
            before = self.health(idle=True).position
            if before >= target - tolerance:
                return before
            if before >= 4.55:
                step = 0.018
            else:
                # A 0.085 rad step overshoots the 0.12 rad settle window on
                # this mechanism, so the ramp stays finer.
                step = min(0.040, max(0.020, (4.55 - before) * 0.3))
            command = min(target, before + step)
            self.set_gripper(command)
            deadline = time.monotonic() + 0.85
            while True:
                self.poll(0.04)
                grip = self.health(idle=True)
                if grip.position >= command - 0.010 or time.monotonic() >= deadline:
                    break
            if grip.position - before < 0.004 and before < 4.55:
                self.poll(0.8)
                grip = self.health(idle=True)
            if grip.position >= target - tolerance:
                return grip.position
            if grip.position > command + 0.045:
                self.poll(0.20)
                settled = self.health(idle=True).position
                if settled > command + 0.12 or settled < before:
                    raise RuntimeError(f"Opening feedback did not settle: {settled:.3f} rad for {command:.3f} rad")
                continue
            if grip.position < command - 0.045 or grip.position - before < 0.004:
                self.set_gripper(max(0.0, grip.position))
                if target == OPEN_TARGET and grip.position >= 4.50:
                    print(f"Opening stopped at {grip.position:.3f} rad under load", flush=True)
                    return grip.position
                raise RuntimeError(f"Gripper opening stalled at {grip.position:.3f} rad "
                                   f"for target {command:.3f} rad, feedback torque {grip.torque:.3f} N·m")
        raise RuntimeError("Gripper opening exceeded step budget")

    def joint_position(self):
        state = self.feedback("joints")
        return np.array([state.position[state.name.index(name)] for name in JOINTS])

    def execute(self, trajectory, start, *, grip_position=None, on_feedback=None):
        if not trajectory.points or set(trajectory.joint_names) != set(JOINTS):
            raise RuntimeError("MoveIt returned an incomplete RS trajectory")
        lower, upper = np.array([self.limits[name] for name in trajectory.joint_names]).T
        for point in trajectory.points:
            q = np.asarray(point.positions)
            if not np.all(np.isfinite(q) & (q >= lower - 0.001) & (q <= upper + 0.001)):
                raise RuntimeError("Planned trajectory violates RS joint limits")
        if not self.trajectory.wait_for_server(timeout_sec=5):
            raise RuntimeError("RS trajectory action is unavailable")
        self.health(idle=True)
        if np.max(abs(self.joint_position() - start)) > 0.015:
            raise RuntimeError("Arm moved during trajectory planning")
        handle = self.wait(self.trajectory.send_goal_async(
            FollowJointTrajectory.Goal(trajectory=trajectory)), 5)
        if not handle.accepted:
            raise RuntimeError("RS driver rejected the trajectory")
        result = handle.get_result_async()
        duration = trajectory.points[-1].time_from_start
        deadline = time.monotonic() + duration.sec + duration.nanosec * 1e-9 + 15
        grip_shift_started = None
        try:
            while not result.done():
                self.poll(0.04)
                grip = self.health()
                if on_feedback is not None:
                    on_feedback()
                if grip_position is not None:
                    now = time.monotonic()
                    displacement = grip.position - grip_position
                    if abs(displacement) > 0.09:
                        if grip_shift_started is None:
                            grip_shift_started = now
                        elif now - grip_shift_started >= 0.08:
                            raise RuntimeError(f"Grip opening changed by {displacement:+.3f} rad during lift "
                                               f"({grip_position:.3f} -> {grip.position:.3f} rad)")
                    else:
                        grip_shift_started = None
                    torque = self.recent_hold_torque(now)
                    if torque is not None and torque > 0.50:
                        raise RuntimeError(f"Grip torque remained high during lift "
                                           f"(median {torque:.3f} N·m, latest {grip.torque:+.3f} N·m)")
                if time.monotonic() > deadline:
                    raise RuntimeError("RS trajectory timed out")
        except (RuntimeError, KeyboardInterrupt):
            self.wait(handle.cancel_goal_async(), 4)
            raise
        if result.result().status != 4 or result.result().result.error_code != 0:
            raise RuntimeError(f"RS trajectory failed: {result.result().result.error_string}")
        self.poll(0.25)

    def move_joints(self, target, label, tolerance=0.025, *,
                    velocity=0.09, acceleration=0.08, endpoint_ramp=0.0, launch_ramp=0.0):
        start = self.joint_position()
        request = GetMotionPlan.Request()
        plan = request.motion_plan_request
        plan.group_name = "arm"
        plan.num_planning_attempts = 5
        plan.allowed_planning_time = 5.0
        plan.max_velocity_scaling_factor = velocity
        plan.max_acceleration_scaling_factor = acceleration
        plan.start_state.is_diff = True
        plan.goal_constraints = [Constraints(joint_constraints=[
            JointConstraint(joint_name=name, position=value, tolerance_above=0.01,
                            tolerance_below=0.01, weight=1.0)
            for name, value in zip(JOINTS, target)])]
        result = self.call(self.joint_planner, request).motion_plan_response
        if result.error_code.val != 1:
            raise RuntimeError(f"MoveIt failed to plan {label}")
        trajectory = result.trajectory.joint_trajectory
        if (endpoint_ramp or launch_ramp) and trajectory.points:
            # Stretch time toward both endpoints while preserving MoveIt's
            # collision-checked positions. The RS action interpolates position
            # samples using these timestamps.
            end = trajectory.points[-1].time_from_start
            duration = end.sec + end.nanosec * 1e-9
            if duration <= 0:
                raise RuntimeError(f"MoveIt returned no timed trajectory for {label}")
            launch_window = min(duration, 1.5)
            for point in trajectory.points:
                stamp = point.time_from_start
                elapsed = stamp.sec + stamp.nanosec * 1e-9
                progress = elapsed / duration
                extra = endpoint_ramp * (1 + np.sqrt(progress) - np.sqrt(1 - progress))
                # The extra stretch levels off before cruise, leaving the
                # later inter-point intervals and the final braking ramp intact.
                launch_progress = min(1.0, elapsed / launch_window)
                extra += launch_ramp * launch_progress * (2 - launch_progress)
                stamp.sec, stamp.nanosec = divmod(round((elapsed + extra) * 1e9), 10**9)
                point.velocities = []
                point.accelerations = []
            print(f"{label} planned trajectory: {duration + 2 * endpoint_ramp + launch_ramp:.2f} s", flush=True)
        self.execute(trajectory, start)
        error = float(np.max(abs(self.joint_position() - target)))
        if error > tolerance:
            raise RuntimeError(f"{label} incomplete, joint error {error:.3f} rad")
        print(f"{label} reached, maximum joint error {error:.3f} rad", flush=True)

    def end_pose(self):
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            if self.tf.can_transform("base_link", "gripper_end", Time()):
                return self.tf.lookup_transform("base_link", "gripper_end", Time()).transform
            self.poll(0.05)
        raise RuntimeError("RS end pose is unavailable")

    def return_to_zero(self):
        joints = self.joint_position()
        if np.max(abs(joints)) <= 0.060:
            print("RS zero pose already verified", flush=True)
            return
        if np.max(abs(joints - OBSERVATION)) > 0.09:
            self.lift(0.04)
            self.move_joints(OBSERVATION, "RS observation pose")
        self.move_joints(np.zeros(6), "RS zero pose", tolerance=0.060,
                         velocity=0.16, acceleration=0.11, endpoint_ramp=0.45)

    def recent_hold_torque(self, now):
        samples = [abs(value) for stamp, value in self.torque if now - stamp <= 0.12]
        return statistics.median(samples) if len(samples) >= 3 else None

    def lift(self, height, *, holding=False, on_feedback=None):
        start = self.joint_position()
        origin = self.end_pose()
        grip = self.health(idle=True)
        if holding:
            self.poll(0.12)
            grip = self.health(idle=True)
            torque = self.recent_hold_torque(time.monotonic())
            if torque is None:
                raise RuntimeError("Insufficient gripper torque feedback before lift")
        if holding and torque > 0.50:
            raise RuntimeError("Gripper torque exceeds the lift limit")
        goal = Pose()
        goal.position.x = origin.translation.x
        goal.position.y = origin.translation.y
        goal.position.z = origin.translation.z + height
        goal.orientation = origin.rotation
        request = GetCartesianPath.Request()
        request.header.frame_id = "base_link"
        request.group_name = "arm"
        request.link_name = "gripper_end"
        request.start_state.is_diff = True
        request.waypoints = [goal]
        request.max_step = 0.003
        request.avoid_collisions = True
        request.max_velocity_scaling_factor = 0.04 if holding else 0.06
        request.max_acceleration_scaling_factor = 0.04 if holding else 0.05
        plan = self.call(self.cartesian_planner, request)
        if plan.error_code.val != 1 or plan.fraction < 0.999:
            raise RuntimeError("Vertical lift trajectory is incomplete")
        self.execute(plan.solution.joint_trajectory, start,
                     grip_position=grip.position if holding else None, on_feedback=on_feedback)
        displacement = self.end_pose().translation.z - origin.translation.z
        if displacement < height - 0.008:
            raise RuntimeError(f"Height feedback only increased {displacement * 1000:.1f} mm")
        print(f"Vertical lift measured {displacement * 1000:.1f} mm", flush=True)

    def command_contact_step(self, target):
        self.set_gripper(target, 0.50)

    def stop_gripper_closing(self, position, torque):
        self.set_gripper(max(0.0, position))

    def close_on_target(self):
        print("Closing with contact detection", flush=True)
        free_travel = True
        for _ in range(115):
            before = self.health(idle=True).position
            if before <= self.closed_tolerance:
                break
            step = (0.065 if free_travel else 0.045) if before > 0.18 else 0.022
            target = max(0.0, before - step)
            self.command_contact_step(target)
            deadline = time.monotonic() + 0.52
            while True:
                self.poll(0.04)
                grip = self.health(idle=True)
                now = time.monotonic()
                recent = [value for stamp, value in self.torque if now - stamp < 0.22]
                torque = statistics.median(recent) if recent else grip.torque
                if (now >= deadline or abs(torque) > 0.55 or grip.position > before + 0.017
                        or grip.position < target - 0.045):
                    break
                if len(recent) >= 3 and (torque <= -0.44 or grip.position <= target + 0.012):
                    break
            if abs(torque) > 0.55 or grip.position > before + 0.017 or grip.position < target - 0.045:
                self.stop_gripper_closing(grip.position, torque)
                raise RuntimeError(
                    f"Stopped closing on abnormal grip feedback: "
                    f"previous {before:.3f} rad, commanded {target:.3f} rad, "
                    f"measured {grip.position:.3f} rad, torque {torque:+.3f} N·m")
            travel = before - grip.position
            if grip.position > max(0.025, self.closed_tolerance) and ((travel < 0.010 and torque < -0.24) or torque <= -0.44):
                self.set_gripper(grip.position - 0.020, 0.25)
                self.poll(0.6)
                held = self.health(idle=True)
                print(f"Contact at {grip.position:.3f} rad, {torque:.3f} N·m; "
                      f"hold {held.position:.3f} rad, {held.torque:.3f} N·m", flush=True)
                return
            if travel < 0.005 and target > self.closed_tolerance:
                self.stop_gripper_closing(grip.position, torque)
                raise RuntimeError("Closing stalled without a contact signal")
            free_travel = torque > -0.20 and travel >= step * 0.7
        raise RuntimeError("Reached closed range without detecting contact")

    # Kept for the orange-specific launcher and its lift-resume option.
    close_on_orange = close_on_target

    def orange_centers(self):
        self.poll(0.6)
        pixels = []
        for side in ("left", "right"):
            image = image_array(self.feedback(side, age=0.8), "bgr8")
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            orange = cv2.inRange(hsv, (3, 135, 45), (24, 255, 255))
            orange = cv2.morphologyEx(orange, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            contours, _ = cv2.findContours(orange, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                raise RuntimeError(f"No visible orange surface in the {side} eye")
            patch = max(contours, key=cv2.contourArea)
            x, y, width, height = cv2.boundingRect(patch)
            if (cv2.contourArea(patch) < 1200 or min(width, height) < 30
                    or x <= 2 or y <= 2 or x + width >= image.shape[1] - 2
                    or y + height >= image.shape[0] - 2):
                raise RuntimeError(f"Orange surface is too small or clipped in the {side} eye")
            pixels.append((x + width / 2, y + height / 2))
        return np.array(pixels)

    def verify_lift(self):
        before = self.orange_centers()
        self.lift(0.03, holding=True)
        after = self.orange_centers()
        displacement = np.linalg.norm(after - before, axis=1)
        if np.max(displacement) > 14:
            raise RuntimeError(f"Orange moved relative to the claws: {displacement.round(1)} px")
        grip = self.health(idle=True)
        print(f"Lift verified: orange remained between the claws, "
              f"image shift {displacement.round(1)} px, grip {grip.position:.3f} rad", flush=True)


def vision(*options):
    subprocess.run([sys.executable, str(GRASP_SERVO_DIR / "hardware_pick.py"),
                    "--arm-model", "rs", "--find-ball", "--execute", *options],
                   cwd=GRASP_SERVO_DIR, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    starting_point = parser.add_mutually_exclusive_group()
    starting_point.add_argument("--reset-only", action="store_true", help="release and return the six axes to zero")
    starting_point.add_argument("--setdown-return", type=Path, metavar="RUN_DIR",
                                help="return to the saved contact pose, release on the base, and return to zero")
    starting_point.add_argument("--resume-observation", action="store_true",
                                help="resume after a verified stop at the RS observation pose")
    starting_point.add_argument("--verify-lift", action="store_true",
                                help="resume a cycle that stopped after closing on an orange")
    parser.add_argument("--setdown-measure-clearance-only", action="store_true",
                        help="retrace the measured contact pose with clearance reported for diagnostics")
    parser.add_argument("--execute", action="store_true", required=True, help="send commands to the real RS arm")
    args = parser.parse_args()
    if args.setdown_measure_clearance_only and not args.setdown_return:
        parser.error("--setdown-measure-clearance-only requires --setdown-return")

    rclpy.init()
    if args.reset_only or args.setdown_return:
        sys.path.insert(0, str(STRATEGY_DIR.parent / "rs_segmented_pick"))
        from segmented_cycle import SegmentedCycle
        cycle = SegmentedCycle()
    else:
        cycle = Cycle()
    try:
        cycle.sync()
        if args.verify_lift:
            cycle.verify_lift()
            return
        if args.reset_only:
            if cycle.health(idle=True).position < 2.73:
                cycle.open_gripper(2.75)
            cycle.return_to_zero()
            return
        if args.setdown_return:
            directory = args.setdown_return
            if not directory.is_absolute():
                directory = GRASP_SERVO_DIR.parents[1] / directory
            cycle.set_down_on_support(directory, measure_clearance_only=args.setdown_measure_clearance_only)
            cycle.return_to_zero()
            return

        if args.resume_observation:
            if np.max(abs(cycle.joint_position() - OBSERVATION)) > 0.025 or cycle.health().position < 4.60:
                raise RuntimeError("Resume requires the verified observation pose and open gripper")
        else:
            if np.max(abs(cycle.joint_position())) > 0.060:
                raise RuntimeError("The full cycle must start at the six-axis zero pose")
            opened = cycle.open_gripper(OPEN_TARGET)
            print(f"Gripper feedback before observation: {opened:.3f} rad", flush=True)
            cycle.move_joints(OBSERVATION, "RS observation pose")
        vision("--rs-ibvs", "--rs-handoff", "--rs-handeye", str(HAND_EYE))
        vision("--rs-relative", "--rs-handeye", str(HAND_EYE),
               "--rs-tip-mm", *TIP_MM, "--rs-relative-fraction", "1.0")
        cycle.sync()
        cycle.close_on_orange()
        cycle.verify_lift()
    finally:
        cycle.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc)) from exc
