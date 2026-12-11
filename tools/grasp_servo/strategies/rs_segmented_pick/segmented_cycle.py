"""Gripper service integration for the RS segmented-pick stages."""

import json
import statistics
import time

import numpy as np
from geometry_msgs.msg import Pose
from moveit_msgs.srv import GetCartesianPath
from rebotarm_msgs.srv import GripperCommand, SetGripper

from rs_pick_cycle import Cycle, OBSERVATION
from rs_support_clearance import path_clearance, require_clearance
from rs_temperature import check_joint3_temperature


OPEN_TARGET = 4.50
MIN_OPEN_TARGET = 4.10
POSITION_TOLERANCE = 0.030
SETDOWN_HEIGHT_TOLERANCE_M = 0.008
DEFAULT_HOLD_TORQUE_NM = 0.45


class SegmentedCycle(Cycle):
    # The empty gripper settled at approximately 0.030 rad on the bench.
    closed_tolerance = 0.040
    hold_torque_nm = DEFAULT_HOLD_TORQUE_NM

    def __init__(self):
        super().__init__()
        self.gripper_open_client = self.create_client(GripperCommand, "/rebotarm_rs/gripper/open")
        self.gripper_close_client = self.create_client(GripperCommand, "/rebotarm_rs/gripper/close")

    def sync(self):
        start = time.monotonic()
        deadline = start + 5.0
        while time.monotonic() < deadline:
            self.poll(0.02)
            if all(self.latest.get(key, (None, 0.0))[1] >= start
                   for key in ("arm", "grip", "joints")):
                self.health(idle=True)
                return
        raise RuntimeError("RS feedback is unavailable")

    def health(self, *, idle=False):
        check_joint3_temperature()
        return super().health(idle=idle)

    def raise_to_observation(self):
        self.move_joints(OBSERVATION, "RS observation pose", velocity=0.20,
                         acceleration=0.10, endpoint_ramp=0.60, launch_ramp=0.45)

    def measured_tool_pose(self):
        pose = self.end_pose()
        xyz = pose.translation
        rotation = pose.rotation
        return np.array([xyz.x, xyz.y, xyz.z]), np.array([rotation.x, rotation.y, rotation.z, rotation.w])

    def set_down_on_support(self, directory, *, measure_clearance_only=False):
        check_path = path_clearance if measure_clearance_only else require_clearance
        try:
            saved = json.loads((directory / "setdown_pose.json").read_text())
            guard = json.loads((directory / "support_guard.json").read_text())
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Could not load the measured set-down pose and support plane: {exc}") from exc
        target = np.asarray(saved["position_base_m"], dtype=float)
        rotation = np.asarray(saved["orientation_xyzw"], dtype=float)
        lift_distance = float(saved["requested_lift_m"])
        if (target.shape != (3,) or rotation.shape != (4,) or not np.isfinite(target).all()
                or not np.isclose(np.linalg.norm(rotation), 1., atol=0.01) or not 0.01 <= lift_distance <= 0.05):
            raise RuntimeError("Invalid saved set-down pose")
        current, current_rotation = self.measured_tool_pose()
        if (np.linalg.norm(current[:2] - target[:2]) > 0.008
                or abs(float(current_rotation @ rotation)) < np.cos(np.deg2rad(1.5))):
            raise RuntimeError("Current tool pose is outside the saved vertical set-down path")
        descent = float(current[2] - target[2])
        if not -0.012 <= descent <= lift_distance + 0.008:
            raise RuntimeError("Current tool height is outside the saved set-down path")
        delta = np.array([0., 0., -descent])
        clearance = check_path(guard, current, delta)
        if abs(descent) >= 0.001:
            self.move_terminal_step(delta, max_distance=lift_distance + 0.008, clearance=clearance)
        self.sync()
        actual, _ = self.measured_tool_pose()
        if abs(actual[2] - target[2]) > SETDOWN_HEIGHT_TOLERANCE_M:
            self.poll(0.4)
            actual, _ = self.measured_tool_pose()
        remaining = float(target[2] - actual[2])
        if SETDOWN_HEIGHT_TOLERANCE_M < abs(remaining) <= 0.012:
            correction = np.array([0., 0., remaining])
            clearance = check_path(guard, actual, correction)
            print(f"Set-down height correction {remaining * 1000:+.1f} mm", flush=True)
            self.move_terminal_step(correction, clearance=clearance)
            self.sync()
            self.poll(0.4)
            actual, _ = self.measured_tool_pose()
        height_error = float(actual[2] - target[2])
        if abs(height_error) > SETDOWN_HEIGHT_TOLERANCE_M:
            raise RuntimeError(f"Set-down height error {height_error * 1000:+.1f} mm")
        clearance = check_path(guard, actual, [0., 0., 0.])
        print(f"Set-down height error {height_error * 1000:+.1f} mm, "
              f"estimated support clearance {clearance * 1000:.1f} mm", flush=True)
        print(f"Release opening: {self.open_gripper(OPEN_TARGET):.3f} rad", flush=True)

    def move_terminal_step(self, displacement, *, max_distance=0.012, clearance=None, on_feedback=None, orientation=None):
        distance = float(np.linalg.norm(displacement))
        if not np.isfinite(distance) or distance > max_distance + 0.000001 or (distance < 0.001 and orientation is None):
            raise RuntimeError(f"Invalid terminal step length: {distance * 1000:.1f} mm")
        self.health(idle=True)
        start = self.joint_position()
        origin = self.end_pose()
        goal = Pose()
        goal.position.x = origin.translation.x + float(displacement[0])
        goal.position.y = origin.translation.y + float(displacement[1])
        goal.position.z = origin.translation.z + float(displacement[2])
        goal.orientation = origin.rotation
        if orientation is not None:
            (goal.orientation.x, goal.orientation.y,
             goal.orientation.z, goal.orientation.w) = map(float, orientation)
        request = GetCartesianPath.Request()
        request.header.frame_id = "base_link"
        request.group_name = "arm"
        request.link_name = "gripper_end"
        request.start_state.is_diff = True
        request.waypoints = [goal]
        request.max_step = 0.002
        request.avoid_collisions = True
        velocity, acceleration = 0.03, 0.025
        if clearance is not None:
            if clearance >= 0.065 and distance >= 0.020:
                velocity, acceleration = 0.18, 0.145
            elif clearance >= 0.040:
                velocity, acceleration = 0.13, 0.105
            elif clearance >= 0.022:
                velocity, acceleration = 0.09, 0.070
            else:
                velocity, acceleration = 0.055, 0.045
        request.max_velocity_scaling_factor = velocity
        request.max_acceleration_scaling_factor = acceleration
        plan = self.call(self.cartesian_planner, request)
        if plan.error_code.val != 1 or plan.fraction < 0.999:
            raise RuntimeError("MoveIt could not plan the terminal step")
        self.execute(plan.solution.joint_trajectory, start, on_feedback=on_feedback)

    def open_gripper(self, target):
        self.health(idle=True)
        print(f"Opening gripper to {target:.3f} rad", flush=True)
        result = self.call(self.gripper_open_client, GripperCommand.Request(
            position=float(target), timeout=22.0), timeout=24.0)
        if not result.success:
            raise RuntimeError(f"Gripper opening failed: {result.message}")
        self.poll(0.10)
        actual = self.health(idle=True).position
        if abs(actual - target) > POSITION_TOLERANCE:
            raise RuntimeError(f"Gripper opening drifted to {actual:.3f} rad for target {target:.3f} rad")
        return actual

    def stop_gripper_closing(self):
        # Replacing the closing setpoint with the latest measured position
        # removes the closing demand. A latched driver rejects the replacement
        # and already disables gripper torque.
        self.poll(0.10)
        grip = self.feedback("grip", age=0.5)
        neutral = float(np.clip(grip.position, 0.0, 4.712))
        self.call(self.gripper_client, SetGripper.Request(
            position=neutral, max_effort=0.0), timeout=5)
        deadline = time.monotonic() + 1.3
        self.torque.clear()
        settled = None
        while time.monotonic() < deadline:
            self.poll(0.08)
            latest = self.feedback("grip", age=0.5)
            now = time.monotonic()
            if settled is None or abs(latest.position - settled[1]) > 0.004:
                settled = (now, latest.position)
            recent = [value for stamp, value in self.torque if now - stamp < 0.25]
            if now - settled[0] < 0.25 or len(recent) < 3:
                continue
            torque = statistics.median(recent)
            # Positive torque is reverse braking. It may remain while the
            # position loop counters residual load at the neutral target.
            if -0.10 <= torque <= 0.55 and abs(latest.position - neutral) <= POSITION_TOLERANCE:
                print(f"Closing command stopped at {latest.position:.3f} rad, "
                      f"torque {torque:+.3f} N·m", flush=True)
                return latest.position
        raise RuntimeError("Unable to confirm that the closing command stopped")

    def close_on_target(self):
        self.health(idle=True)
        self.torque.clear()
        print("Closing directly with the RS driver", flush=True)
        try:
            if not self.gripper_close_client.wait_for_service(timeout_sec=3):
                raise RuntimeError("Gripper close service is unavailable")
            future = self.gripper_close_client.call_async(GripperCommand.Request(
                position=0.0, timeout=12.0))
            deadline = time.monotonic() + 14.0
            settled = None
            while time.monotonic() < deadline:
                self.poll(0.04)
                grip = self.health(idle=True)
                now = time.monotonic()
                if future.done():
                    result = future.result()
                    if not result.success and result.message != "gripper close timeout":
                        raise RuntimeError(f"Gripper closing failed: {result.message}")
                    if grip.position <= self.closed_tolerance:
                        # A thin target can be held inside the empty-close
                        # angle band. Keep bounded force for the caller's
                        # existing visual verification after lifting.
                        self.hold_contact(grip.position, angle_ambiguous=True)
                        return
                if grip.position <= self.closed_tolerance or abs(grip.velocity) > 0.12:
                    settled = None
                    continue
                if settled is None or abs(grip.position - settled[1]) > 0.005:
                    settled = (now, grip.position)
                recent = [value for stamp, value in self.torque if now - stamp < 0.25]
                if (now - settled[0] >= 0.30 and len(recent) >= 3
                        and -0.55 <= statistics.median(recent) <= -0.24):
                    # The close service has already sent its only command.
                    # Replace that target as soon as contact is confirmed.
                    self.hold_contact(grip.position)
                    return
                if future.done() and now - settled[0] >= 0.30:
                    raise RuntimeError("Driver close ended without confirmed contact")
            raise RuntimeError("Driver close timed out without confirmed contact")
        except Exception as exc:
            try:
                self.stop_gripper_closing()
            except RuntimeError as stop_error:
                raise RuntimeError(f"{exc}; closing cleanup failed: {stop_error}") from exc
            raise

    def hold_contact(self, position, *, angle_ambiguous=False):
        self.torque.clear()
        effort = self.hold_torque_nm
        offset = 0.025 if effort <= 0.25 else 0.05
        target = max(0.001, position - offset)
        result = self.call(self.gripper_client, SetGripper.Request(
            position=target, max_effort=effort), timeout=5)
        if not result.success and result.reached_position <= 0.0:
            raise RuntimeError("Driver rejected the contact hold command")
        self.poll(0.25)
        held = self.health(idle=True)
        recent = [value for stamp, value in self.torque if time.monotonic() - stamp < 0.25]
        maximum = min(0.50, effort + 0.10)
        if (len(recent) < 3 or abs(statistics.median(recent)) > maximum
                or not target - 0.020 <= held.position <= position + 0.020):
            raise RuntimeError("Gripper feedback outside the bounded contact hold range")
        status = ("Hold active, awaiting visual contact verification" if angle_ambiguous
                  else "Contact detected; bounded hold active")
        print(f"{status} at {held.position:.3f} rad, "
              f"torque {statistics.median(recent):+.3f} N·m", flush=True)
