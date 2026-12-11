"""Gripper service integration for the RS segmented-pick stages."""

import statistics
import time

import numpy as np
from geometry_msgs.msg import Pose
from moveit_msgs.srv import GetCartesianPath
from rebotarm_msgs.srv import GripperCommand, SetGripper

from rs_pick_cycle import Cycle
from rs_temperature import check_joint3_temperature


OPEN_TARGET = 4.50
MIN_OPEN_TARGET = 4.10
POSITION_TOLERANCE = 0.030


class SegmentedCycle(Cycle):
    # The empty gripper settled at approximately 0.030 rad on the bench.
    closed_tolerance = 0.040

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

    def nudge_horizontal(self, displacement, *, clearance=None):
        self.move_terminal_step([*displacement, 0.0], max_distance=0.006,
                                clearance=clearance)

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
            if clearance >= 0.040:
                velocity, acceleration = 0.10, 0.085
            elif clearance >= 0.022:
                velocity, acceleration = 0.07, 0.055
            else:
                velocity, acceleration = 0.045, 0.035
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
        result = self.call(self.gripper_client, SetGripper.Request(
            position=max(0.001, position - 0.025), max_effort=0.25), timeout=5)
        if not result.success and result.reached_position <= 0.0:
            raise RuntimeError("Driver rejected the contact hold command")
        self.poll(0.25)
        held = self.health(idle=True)
        recent = [value for stamp, value in self.torque if time.monotonic() - stamp < 0.25]
        if (len(recent) < 3 or not -0.35 <= statistics.median(recent) <= -0.10
                or abs(held.position - position) > 0.020):
            raise RuntimeError("Contact was detected but sustained grip force could not be confirmed")
        status = "Hold active, awaiting visual contact verification" if angle_ambiguous else "Contact and hold confirmed"
        print(f"{status} at {held.position:.3f} rad, "
              f"torque {statistics.median(recent):+.3f} N·m", flush=True)
