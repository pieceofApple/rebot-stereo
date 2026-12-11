"""Execution node: HGGD target pose -> real reBotArm motion + gripper.

The bridge (``bridge_node``) only produces a grasp pose in ``base_link`` and a
metre-wide gripper opening. This node turns that into the physical sequence:

    DETECT -> COMPUTE -> OPEN -> PRE_GRASP -> APPROACH -> CLOSE -> LIFT -> VERIFY

It talks to the official driver through the interfaces it already exposes:

    /rebotarm/move_to_pose      rebotarm_msgs/action/MoveToPose
    /rebotarm/gripper/command   control_msgs/action/GripperCommand
    /rebotarm/enable            std_srvs/srv/Trigger (optional)

Real motion is disabled by default through ``dry_run:=true``. Enable it only
after the printed poses and an RViz preview have been checked.

Logs are tagged ``[EXEC][STEP]`` so a failed run can be traced step by step.
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np
import rclpy
from control_msgs.action import GripperCommand
from geometry_msgs.msg import PoseStamped
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float32, String

from .terminal_feedback import correct_position
from std_srvs.srv import Trigger

try:  # the executor can still dry-run without the driver messages
    from rebotarm_msgs.action import MoveToPose
    from rebotarm_msgs.msg import JointMotorState
except ImportError:  # pragma: no cover - depends on the workspace
    MoveToPose = None
    JointMotorState = None

from .geometry import (
    make_pose_stamped,
    matrix_to_quat,
    matrix_to_rpy,
    pose_to_matrix,
)

try:
    from .moveit_backend import MoveItBackend
except ImportError:  # pragma: no cover - moveit_msgs not installed
    MoveItBackend = None


def _fmt(v) -> str:
    return "[" + ", ".join("%+.4f" % float(x) for x in v) + "]"


class GraspExecutor(Node):
    def __init__(self, *, embedded=False, parameter_overrides=None, measure_end=None,
                 motion_guard=None, trajectory_guard=None, on_motion=None, terminal_approach=None) -> None:
        super().__init__("grasp_executor", parameter_overrides=parameter_overrides)
        self._embedded = embedded
        self._measure_end = measure_end
        self._terminal_approach = terminal_approach
        self._motion_guard = motion_guard
        self._trajectory_guard = trajectory_guard
        self._on_motion = on_motion
        self._cb = ReentrantCallbackGroup()
        self._busy = False
        self._pose = None
        self._width = None
        self._pose_time = 0.0

        # topics / services
        self.declare_parameter("target_topic", "/rebot_stereo_grasp/target_pose")
        self.declare_parameter("width_topic", "/rebot_stereo_grasp/width")
        self.declare_parameter("detect_service", "/rebot_stereo_grasp/detect")
        self.declare_parameter("execute_service", "/rebot_stereo_grasp/execute")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("move_action", "/rebotarm/move_to_pose")
        self.declare_parameter("gripper_action", "/rebotarm/gripper/command")
        self.declare_parameter("enable_service", "/rebotarm/enable")

        # behaviour
        self.declare_parameter("dry_run", True)
        self.declare_parameter("auto_detect", True)
        self.declare_parameter("auto_enable", False)
        self.declare_parameter("pose_max_age", 5.0)
        self.declare_parameter("execute_timeout", 120.0)
        self.declare_parameter("publish_debug_poses", True)

        # grasp geometry (metres)
        self.declare_parameter("pre_grasp_clearance", 0.08)
        self.declare_parameter("finger_offset", 0.02)
        self.declare_parameter("lift_clearance", 0.06)
        self.declare_parameter("lift_axis", [0.0, 0.0, 1.0])
        self.declare_parameter("approach_column", 0)
        self.declare_parameter("closing_column", 1)
        self.declare_parameter("rotation_signs", [1.0, 1.0, 1.0])
        # Parallel fingers are symmetric: flipping the closing axis 180 deg is
        # the same physical grasp but yields the other IK branch (often the
        # only one inside the real wrist-roll range).
        self.declare_parameter("flip_closing", False)
        # Optional grasp re-orientation: tilt the approach to a chosen angle
        # below horizontal (deg) while keeping the detected finger-closing
        # direction.  -1 keeps the perception output unchanged.
        self.declare_parameter("approach_tilt_deg", -1.0)
        # Fix the approach azimuth (deg) instead of using the detected one;
        # the arm cannot reach every 6-DoF yaw, this keeps poses feasible.
        self.declare_parameter("approach_azimuth_deg", -999.0)
        self.declare_parameter("closing_azimuth_deg", -999.0)
        # Raise/lower the grasp contact point (m) to trade table clearance.
        self.declare_parameter("grasp_z_offset", 0.0)
        self.declare_parameter("min_grasp_width", 0.005)
        self.declare_parameter("max_grasp_width", 0.086)
        # Coarse workspace guard in base_link. Keep it generous; it only
        # rejects obviously bad poses (e.g. below the table or behind the arm).
        self.declare_parameter("workspace_min", [-1.0, -1.0, -0.05])
        self.declare_parameter("workspace_max", [1.0, 1.0, 1.5])

        # motion
        self.declare_parameter("motion_backend", "driver")  # driver | moveit
        self.declare_parameter("move_duration", 4.0)
        self.declare_parameter("approach_duration", 3.0)
        self.declare_parameter("lift_duration", 3.0)
        self.declare_parameter("motion_timeout", 20.0)

        # MoveIt 2 backend (ported from rebot-mujoco/stereo_pick_node)
        self.declare_parameter("moveit_group", "arm")
        self.declare_parameter("moveit_ik_link", "gripper_tcp")
        self.declare_parameter(
            "moveit_joint_names",
            ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
        )
        self.declare_parameter("moveit_pipeline", "ompl")
        self.declare_parameter("moveit_planner", "RRTConnect")
        self.declare_parameter("moveit_planning_time", 8.0)
        self.declare_parameter("moveit_planning_attempts", 5)
        self.declare_parameter("moveit_velocity_scaling", 0.5)
        self.declare_parameter("moveit_acceleration_scaling", 0.3)
        self.declare_parameter("moveit_joint_tolerance", 0.02)
        self.declare_parameter("moveit_ik_timeout", 3.0)
        self.declare_parameter("moveit_action_timeout", 60.0)
        self.declare_parameter("moveit_scene_timeout", 10.0)
        self.declare_parameter("use_planning_scene", True)
        self.declare_parameter("table_center", [0.28, 0.0, 0.01])
        self.declare_parameter("table_dimensions", [0.70, 0.70, 0.02])
        self.declare_parameter("object_height", 0.05)
        self.declare_parameter(
            "moveit_touch_links",
            ["end_link", "gripper_tcp", "finger_left_link", "finger_right_link"],
        )
        self.declare_parameter(
            "moveit_table_touch_links", ["base_link", "link1"]
        )
        self.declare_parameter("detach_after_lift", True)

        # gripper
        self.declare_parameter("gripper_open_position", -4.95)
        self.declare_parameter("gripper_close_position", 0.0)
        self.declare_parameter("gripper_width_at_open", 0.086)
        self.declare_parameter("gripper_width_at_close", 0.005)
        self.declare_parameter("gripper_open_margin", 0.02)
        self.declare_parameter("gripper_close_mode", "force")  # force | position
        self.declare_parameter("gripper_close_squeeze", 0.002)
        self.declare_parameter("gripper_width_extra", 0.0)
        self.declare_parameter("gripper_max_effort", 1.0)
        self.declare_parameter("gripper_timeout", 6.0)
        self.declare_parameter("fail_on_empty_close", False)
        self.declare_parameter("close_settle", 0.4)
        self.declare_parameter("lift_settle", 0.5)

        # Visual servo at the pre-grasp pose (ported from rebot-mujoco).
        # Disabled by default: HGGD close-up performance must be checked first.
        self.declare_parameter("refine_at_pregrasp", False)
        self.declare_parameter("refine_settle", 0.5)
        self.declare_parameter("refine_timeout", 25.0)
        self.declare_parameter("refine_max_xy", 0.012)
        self.declare_parameter("refine_max_z", 0.008)
        self.declare_parameter("refine_reject_xy", 0.015)
        self.declare_parameter("refine_reject_z", 0.012)
        self.declare_parameter("gripper_state_topic", "/rebotarm/gripper/state")
        self.declare_parameter("verify_delay", 0.6)
        self.declare_parameter("verify_position_epsilon", 0.10)
        self.declare_parameter("fail_on_verify", False)

        self._gripper_state = None
        self._gripper_state_time = 0.0

        qos = QoSProfile(
            depth=10,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        sensor_qos = QoSProfile(
            depth=10,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        if not embedded:
            self.create_subscription(
                PoseStamped, self._p("target_topic"), self._on_pose, qos,
                callback_group=self._cb,
            )
            self.create_subscription(
                Float32, self._p("width_topic"), self._on_width, qos,
                callback_group=self._cb,
            )
        if JointMotorState is not None:
            self.create_subscription(
                JointMotorState, self._p("gripper_state_topic"),
                self._on_gripper_state, sensor_qos, callback_group=self._cb,
            )

        self._status_pub = self.create_publisher(
            String, "/rebot_stereo_grasp/executor_status", 10
        )
        self._event_pub = self.create_publisher(
            String, "/rebot_stereo_grasp/executor_events", 50
        )
        self._pre_pub = self.create_publisher(
            PoseStamped, "/rebot_stereo_grasp/pre_pose", 10
        )
        self._grasp_pub = self.create_publisher(
            PoseStamped, "/rebot_stereo_grasp/grasp_pose", 10
        )
        self._lift_pub = self.create_publisher(
            PoseStamped, "/rebot_stereo_grasp/lift_pose", 10
        )

        self._move_client = (
            ActionClient(self, MoveToPose, self._p("move_action"),
                         callback_group=self._cb)
            if MoveToPose is not None else None
        )
        self._gripper_client = ActionClient(
            self, GripperCommand, self._p("gripper_action"),
            callback_group=self._cb,
        )
        self._detect_client = self.create_client(
            Trigger, self._p("detect_service"), callback_group=self._cb
        )
        self._enable_client = self.create_client(
            Trigger, self._p("enable_service"), callback_group=self._cb
        )

        if not embedded:
            self.create_service(
                Trigger, self._p("execute_service"), self._on_execute,
                callback_group=self._cb,
            )

        self._moveit = None
        if str(self._p("motion_backend")).lower() == "moveit":
            if MoveItBackend is None:
                raise RuntimeError(
                    "motion_backend=moveit but moveit_msgs is not installed"
                )
            self._moveit = MoveItBackend(self, self._p)

        self.get_logger().info(
            "[EXEC] ready dry_run=%s backend=%s auto_detect=%s base=%s move=%s gripper=%s"
            % (self._p("dry_run"), self._p("motion_backend"),
               self._p("auto_detect"), self._p("base_frame"),
               self._p("move_action"), self._p("gripper_action"))
        )

    # ------------------------------------------------------------------ #
    def _p(self, name):
        return self.get_parameter(name).value

    def _log(self, step: str, msg: str) -> None:
        text = "[EXEC][%s] %s" % (step, msg)
        self.get_logger().info(text)
        self._status_pub.publish(String(data=text))
        self._event_pub.publish(String(data=text))

    def _warn(self, step: str, msg: str) -> None:
        text = "[EXEC][%s] %s" % (step, msg)
        self.get_logger().warn(text)
        self._status_pub.publish(String(data=text))
        self._event_pub.publish(String(data=text))

    def _on_pose(self, msg: PoseStamped) -> None:
        self._pose = msg
        self._pose_time = time.monotonic()
        p = msg.pose.position
        self.get_logger().debug(
            "[EXEC][INPUT] target_pose %.4f %.4f %.4f frame=%s"
            % (p.x, p.y, p.z, msg.header.frame_id)
        )

    def _on_width(self, msg: Float32) -> None:
        self._width = float(msg.data)

    def _on_gripper_state(self, msg) -> None:
        self._gripper_state = msg
        self._gripper_state_time = time.monotonic()

    # ------------------------------------------------------------------ #
    def _wait_future(self, future, timeout: float, label: str):
        deadline = time.monotonic() + float(timeout)
        while not future.done():
            if time.monotonic() > deadline:
                raise TimeoutError("%s timed out after %.1fs" % (label, timeout))
            time.sleep(0.02)
        return future.result()

    def _call_trigger(self, client, label: str, timeout: float = 30.0):
        if not client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError("%s service not available" % label)
        self._log(label.upper(), "calling")
        future = client.call_async(Trigger.Request())
        result = self._wait_future(future, timeout, label)
        self._log(
            label.upper(),
            "success=%s message=%s" % (result.success, result.message),
        )
        return result

    def _send_move(self, T: np.ndarray, duration: float, label: str) -> None:
        pose = make_pose_stamped(T, self._p("base_frame"))
        p = pose.pose.position
        rpy = matrix_to_rpy(T[:3, :3])
        self._log(
            label,
            "target xyz=%s rpy_deg=%s duration=%.2fs"
            % (
                _fmt([p.x, p.y, p.z]),
                _fmt([np.degrees(v) for v in rpy]),
                duration,
            ),
        )
        if self._p("dry_run"):
            self._log(label, "DRY-RUN: not sending MoveToPose")
            return
        if self._motion_guard is not None:
            self._motion_guard(T)
        if self._on_motion is not None:
            self._on_motion(T[:3, 3])
        if self._moveit is not None:
            self._log(label, "MoveIt backend: planning and executing")
            self._moveit.plan_and_execute(label, T)
            return
        if self._move_client is None:
            raise RuntimeError(
                "rebotarm_msgs not available; cannot send MoveToPose"
            )
        if not self._move_client.wait_for_server(timeout_sec=5.0):
            raise RuntimeError(
                "%s action not available" % self._p("move_action")
            )
        goal = MoveToPose.Goal()
        goal.target_pose = pose.pose
        goal.duration = float(duration)
        send = self._wait_future(
            self._move_client.send_goal_async(goal), 10.0, label + " send"
        )
        if send is None or not send.accepted:
            raise RuntimeError("%s goal rejected" % label)
        self._log(label, "goal accepted; waiting for result")
        result = self._wait_future(
            send.get_result_async(),
            float(self._p("motion_timeout")) + duration,
            label + " result",
        )
        r = result.result
        self._log(label, "done success=%s message=%s" % (r.success, r.message))
        if not r.success:
            raise RuntimeError("%s failed: %s" % (label, r.message))

    def _send_gripper(self, position: float, effort: float, label: str):
        self._log(
            label,
            "target_position=%.4f max_effort=%.4f" % (position, effort),
        )
        if self._p("dry_run"):
            self._log(label, "DRY-RUN: not sending GripperCommand")
            return None
        if self._motion_guard is not None:
            self._motion_guard()
        if not self._gripper_client.wait_for_server(timeout_sec=5.0):
            raise RuntimeError(
                "%s action not available" % self._p("gripper_action")
            )
        goal = GripperCommand.Goal()
        goal.command.position = float(position)
        goal.command.max_effort = float(effort)
        send = self._wait_future(
            self._gripper_client.send_goal_async(goal), 10.0, label + " send"
        )
        if send is None or not send.accepted:
            raise RuntimeError("%s goal rejected" % label)
        result = self._wait_future(
            send.get_result_async(),
            float(self._p("gripper_timeout")) + 5.0,
            label + " result",
        )
        r = result.result
        self._log(
            label,
            "done position=%.4f effort=%.4f stalled=%s reached_goal=%s"
            % (r.position, r.effort, r.stalled, r.reached_goal),
        )
        return r

    # ------------------------------------------------------------------ #
    def _width_to_position(self, width: float) -> float:
        w_open = float(self._p("gripper_width_at_open"))
        w_close = float(self._p("gripper_width_at_close"))
        p_open = float(self._p("gripper_open_position"))
        p_close = float(self._p("gripper_close_position"))
        span = w_open - w_close
        frac = 0.0 if abs(span) < 1e-9 else (width - w_close) / span
        frac = max(0.0, min(1.0, frac))
        return p_close + frac * (p_open - p_close)

    def _position_to_width(self, position: float) -> float:
        w_open = float(self._p("gripper_width_at_open"))
        w_close = float(self._p("gripper_width_at_close"))
        p_open = float(self._p("gripper_open_position"))
        p_close = float(self._p("gripper_close_position"))
        span = p_open - p_close
        frac = 0.0 if abs(span) < 1e-9 else (position - p_close) / span
        frac = max(0.0, min(1.0, frac))
        return w_close + frac * (w_open - w_close)

    def _build_frames(self, pose_msg: PoseStamped, width: float):
        T_base_grasp = pose_to_matrix(pose_msg.pose)
        if pose_msg.header.frame_id and pose_msg.header.frame_id != self._p("base_frame"):
            raise RuntimeError(
                "target pose frame is %r, expected %r"
                % (pose_msg.header.frame_id, self._p("base_frame"))
            )

        ac = int(self._p("approach_column"))
        cc = int(self._p("closing_column"))
        if ac == cc or ac not in (0, 1, 2) or cc not in (0, 1, 2):
            raise RuntimeError("invalid approach/closing axis configuration")
        third = 3 - ac - cc
        signs = [float(x) for x in self._p("rotation_signs")]
        if len(signs) != 3:
            raise RuntimeError("rotation_signs must have three entries")
        if bool(self._p("flip_closing")):
            signs[1] = -signs[1]
        cols = [signs[i] * T_base_grasp[:3, idx] for i, idx in enumerate((ac, cc, third))]
        R_end = np.column_stack(cols)
        # re-orthonormalise in case the grasp matrix has small numerical noise
        u, _, vt = np.linalg.svd(R_end)
        R_end = u @ vt
        if np.linalg.det(R_end) < 0.0:
            R_end[:, 2] *= -1.0
        approach = T_base_grasp[:3, ac].copy()
        approach /= max(np.linalg.norm(approach), 1e-9)

        tilt_deg = float(self._p("approach_tilt_deg"))
        if tilt_deg >= 0.0:
            # Re-orient the approach to `tilt_deg` below horizontal while
            # preserving the detected closing (finger) direction.  The
            # fingers point along local +x (approach); local y closes.
            az_fix = float(self._p("approach_azimuth_deg"))
            az = (math.radians(az_fix) if az_fix > -999.0
                  else math.atan2(approach[1], approach[0]))
            phi = math.radians(min(tilt_deg, 89.0))
            a = np.array([math.cos(phi) * math.cos(az),
                          math.cos(phi) * math.sin(az),
                          -math.sin(phi)])
            c = signs[1] * T_base_grasp[:3, cc].copy()
            c[2] = 0.0
            if np.linalg.norm(c) < 1e-6:
                c = np.array([1.0, 0.0, 0.0])
            c /= np.linalg.norm(c)
            c = c - np.dot(c, a) * a
            c /= max(np.linalg.norm(c), 1e-9)
            caz = float(self._p("closing_azimuth_deg"))
            if caz > -999.0:
                c = np.array([math.cos(math.radians(caz)),
                              math.sin(math.radians(caz)), 0.0])
                c = c - np.dot(c, a) * a
                c /= max(np.linalg.norm(c), 1e-9)
            t = np.cross(a, c)
            R_end = np.column_stack([a, c, t])
            approach = a
            self._log(
                "TILT",
                "approach_tilt=%.1f deg -> a=[%+.3f, %+.3f, %+.3f]"
                % (tilt_deg, a[0], a[1], a[2]),
            )

        p_grasp = T_base_grasp[:3, 3].copy()
        p_grasp[2] += float(self._p("grasp_z_offset"))
        finger_offset = float(self._p("finger_offset"))
        p_tcp = p_grasp + approach * finger_offset
        p_pre = p_tcp - approach * float(self._p("pre_grasp_clearance"))

        lift_axis = np.asarray(self._p("lift_axis"), dtype=np.float64).reshape(-1)
        if lift_axis.size != 3:
            raise RuntimeError("lift_axis must have three entries")
        if np.linalg.norm(lift_axis) < 1e-9:
            lift_dir = -approach
        else:
            lift_dir = lift_axis / np.linalg.norm(lift_axis)
        p_lift = p_tcp + lift_dir * float(self._p("lift_clearance"))

        def make(p):
            T = np.eye(4)
            T[:3, :3] = R_end
            T[:3, 3] = p
            return T

        return {
            "grasp": T_base_grasp,
            "end": make(p_tcp),
            "pre": make(p_pre),
            "lift": make(p_lift),
            "approach": approach,
            "lift_dir": lift_dir,
            "width": float(width),
            "R_end": R_end,
        }

    # ------------------------------------------------------------------ #
    def _ensure_pose(self) -> None:
        if self._p("auto_detect"):
            try:
                self._call_trigger(self._detect_client, "detect")
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError("auto detect failed: %s" % exc)
        if self._pose is None:
            raise RuntimeError(
                "no target pose; publish %s or enable auto_detect"
                % self._p("target_topic")
            )
        age = time.monotonic() - self._pose_time
        max_age = float(self._p("pose_max_age"))
        if max_age > 0.0 and age > max_age:
            raise RuntimeError(
                "target pose is stale (%.1fs > %.1fs)" % (age, max_age)
            )
        self._log("POSE", "using grasp pose age=%.2fs" % age)

    def _publish_debug(self, frames, stamp) -> None:
        if not self._p("publish_debug_poses"):
            return
        frame = self._p("base_frame")
        self._pre_pub.publish(make_pose_stamped(frames["pre"], frame, stamp))
        self._grasp_pub.publish(make_pose_stamped(frames["end"], frame, stamp))
        self._lift_pub.publish(make_pose_stamped(frames["lift"], frame, stamp))

    def _verify_after_lift(self, commanded_close: float) -> None:
        delay = max(0.0, float(self._p("verify_delay")))
        self._log("VERIFY", "waiting %.0f ms after lift" % (delay * 1000.0))
        time.sleep(delay)
        if self._gripper_state is None:
            if self._embedded and self._p("fail_on_verify"):
                raise RuntimeError("no gripper feedback after lift")
            self._warn(
                "VERIFY",
                "no gripper state on %s; skipped post-lift check"
                % self._p("gripper_state_topic"),
            )
            return
        age = time.monotonic() - self._gripper_state_time
        if self._embedded and self._p("fail_on_verify") and age > 1.0:
            raise RuntimeError("stale gripper feedback after lift")
        pos = float(self._gripper_state.position)
        torque = float(self._gripper_state.torque)
        self._log(
            "VERIFY",
            "post-lift position=%.3f rad torque=%.3f age=%.2fs"
            % (pos, torque, age),
        )
        epsilon = float(self._p("verify_position_epsilon"))
        empty = abs(pos - commanded_close) < epsilon
        if empty:
            text = (
                "gripper returned to the close target after lift "
                "(pos=%.3f, target=%.3f, torque=%.3f); object likely lost"
                % (pos, commanded_close, torque)
            )
            if self._p("fail_on_verify"):
                raise RuntimeError(text)
            self._warn("VERIFY", text)
        else:
            self._log("VERIFY", "gripper still holds an object after lift")

    def _refine_target(self, frames, width: float):
        """Re-detect from the pre-grasp pose and clamp the correction.

        This is the real-arm version of rebot-mujoco's visual servo step:
        the arm has stopped close to the object, so a fresh HGGD frame removes
        the survey-pose bias.  Translation only; the original orientation is
        kept so the approach axis does not change mid-motion.
        """
        before = self._pose_time
        self._log("REFINE", "re-detect from pre-grasp")
        try:
            result = self._call_trigger(
                self._detect_client, "refine",
                timeout=float(self._p("refine_timeout")),
            )
        except Exception as exc:  # noqa: BLE001
            self._warn("REFINE", "detect failed: %s" % exc)
            return frames
        if not result.success:
            self._warn("REFINE", "detect failed: %s" % result.message)
            return frames

        deadline = time.monotonic() + 5.0
        while self._pose_time <= before and time.monotonic() < deadline:
            time.sleep(0.02)
        if self._pose_time <= before:
            self._warn("REFINE", "no new target pose after detect")
            return frames

        old = frames["grasp"][:3, 3].copy()
        new = np.array([
            self._pose.pose.position.x,
            self._pose.pose.position.y,
            self._pose.pose.position.z,
        ], dtype=np.float64)
        delta = new - old
        reject_xy = float(self._p("refine_reject_xy"))
        reject_z = float(self._p("refine_reject_z"))
        if np.linalg.norm(delta[:2]) > reject_xy or abs(delta[2]) > reject_z:
            self._warn(
                "REFINE",
                "correction rejected: delta=%s (limits xy=%.1f mm z=%.1f mm)"
                % (_fmt(delta * 1000.0), reject_xy * 1000.0,
                   reject_z * 1000.0),
            )
            return frames

        limit = np.array([
            float(self._p("refine_max_xy")),
            float(self._p("refine_max_xy")),
            float(self._p("refine_max_z")),
        ])
        applied = np.clip(delta, -limit, limit)
        refined = old + applied
        self._log(
            "REFINE",
            "old=%s new=%s applied=%s"
            % (_fmt(old), _fmt(new), _fmt(applied)),
        )

        from geometry_msgs.msg import PoseStamped as _PoseStamped

        pose = _PoseStamped()
        pose.header = self._pose.header
        pose.pose.position.x = float(refined[0])
        pose.pose.position.y = float(refined[1])
        pose.pose.position.z = float(refined[2])
        qx, qy, qz, qw = matrix_to_quat(frames["grasp"][:3, :3])
        pose.pose.orientation.x = qx
        pose.pose.orientation.y = qy
        pose.pose.orientation.z = qz
        pose.pose.orientation.w = qw
        return self._build_frames(pose, width)

    def run_selected(self, pose, width):
        """Execute exactly the candidate supplied by the hardware workflow."""
        if not self._embedded or self._p("auto_detect"):
            raise RuntimeError("selected target requires an embedded executor with auto_detect disabled")
        self._on_pose(pose)
        self._width = float(width)
        if not np.isfinite(self._width):
            raise RuntimeError("selected grasp width is invalid")
        return self._run_sequence()

    def _measured_refinement(self, desired, offset, label, duration):
        def move(command):
            self._checked_terminal_move(command, duration, label + "_CORRECT")

        def report(attempt, error, correction):
            self._log(label, f"visual sample {attempt}: error={error * 1000:.1f} mm "
                      f"offset={_fmt(correction)} m")

        return correct_position(desired, offset, move, self._measure_end, report)

    def _checked_terminal_move(self, pose, duration, label):
        point = pose[:3, 3]
        if (not np.isfinite(pose).all() or
                np.any(point < self._p("workspace_min")) or
                np.any(point > self._p("workspace_max"))):
            raise RuntimeError(f"{label} outside configured workspace")
        self._send_move(pose, duration, label)

    def _run_sequence(self):
        self._log("BEGIN", "dry_run=%s" % self._p("dry_run"))

        if self._p("auto_enable") and not self._p("dry_run"):
            self._call_trigger(self._enable_client, "enable")

        self._ensure_pose()
        if self._width is None:
            raise RuntimeError(
                "no gripper width received on %s" % self._p("width_topic")
            )
        width = float(self._width)
        w_min = float(self._p("min_grasp_width"))
        w_max = float(self._p("max_grasp_width"))
        self._log("CHECK", "grasp width=%.1f mm (limits %.1f..%.1f mm)"
                  % (width * 1000.0, w_min * 1000.0, w_max * 1000.0))
        if width < w_min or width > w_max:
            raise RuntimeError(
                "grasp width %.1f mm outside [%.1f, %.1f] mm"
                % (width * 1000.0, w_min * 1000.0, w_max * 1000.0)
            )

        frames = self._build_frames(self._pose, width)
        self._publish_debug(frames, self._pose.header.stamp)
        self._log("FRAME", "approach=%s lift_dir=%s"
                  % (_fmt(frames["approach"]), _fmt(frames["lift_dir"])))

        wmin = np.asarray(self._p("workspace_min"), dtype=np.float64).reshape(-1)
        wmax = np.asarray(self._p("workspace_max"), dtype=np.float64).reshape(-1)
        if wmin.size != 3 or wmax.size != 3:
            raise RuntimeError("workspace_min/max must have three entries")
        self._log("PRECHECK", "workspace min=%s max=%s"
                  % (_fmt(wmin), _fmt(wmax)))
        for name in ("pre", "end", "lift"):
            p = frames[name][:3, 3]
            if np.any(p < wmin) or np.any(p > wmax):
                raise RuntimeError(
                    "%s pose %s outside workspace %s..%s"
                    % (name, _fmt(p), _fmt(wmin), _fmt(wmax))
                )
            self._log("PRECHECK", "%s inside workspace: %s" % (name, _fmt(p)))
        for name in ("grasp", "pre", "end", "lift"):
            T = frames[name]
            qx, qy, qz, qw = matrix_to_quat(T[:3, :3])
            self._log(
                "POSE",
                "%s xyz=%s quat=[%+.4f, %+.4f, %+.4f, %+.4f]"
                % (name, _fmt(T[:3, 3]), qx, qy, qz, qw),
            )

        if self._moveit is not None and not self._p("dry_run"):
            self._log("MOVEIT", "waiting for MoveIt services")
            self._moveit.wait_ready()
            self._moveit.setup_scene(frames["grasp"][:3, 3], width)

        open_width = min(w_max, width + float(self._p("gripper_open_margin")))
        open_pos = self._width_to_position(open_width)
        self._log(
            "OPEN",
            "open to %.1f mm -> motor %.3f rad"
            % (open_width * 1000.0, open_pos),
        )
        opened = self._send_gripper(
            open_pos, float(self._p("gripper_max_effort")), "OPEN"
        )
        if self._embedded and not self._p("dry_run") and not opened.reached_goal:
            raise RuntimeError("gripper did not reach the requested opening")

        self._send_move(
            frames["pre"], float(self._p("move_duration")), "PRE_GRASP"
        )
        if self._p("refine_at_pregrasp") and not self._p("dry_run"):
            frames = self._refine_target(frames, width)
            self._publish_debug(frames, self._pose.header.stamp)
        offset = np.zeros(3)
        visual_feedback = self._measure_end is not None and not self._p("dry_run")
        if visual_feedback:
            offset = self._measured_refinement(
                frames["pre"], offset, "PRE_GRASP_VISUAL", float(self._p("approach_duration"))
            )
        if self._terminal_approach is not None and not self._p("dry_run"):
            duration = float(self._p("approach_duration"))
            reached = self._terminal_approach(
                lambda target: self._checked_terminal_move(target, duration, "RGB_APPROACH"),
                frames["end"][:3, :3],
            )
            offset = reached[:3, 3] - frames["end"][:3, 3]
        else:
            advance = frames["end"].copy()
            advance[:3, 3] += offset
            self._checked_terminal_move(advance, float(self._p("approach_duration")), "APPROACH")
            if visual_feedback:
                offset = self._measured_refinement(
                    frames["end"], offset, "BEFORE_CLOSE_VISUAL", float(self._p("approach_duration"))
                )

        close_result = None
        mode = str(self._p("gripper_close_mode")).lower()
        if mode == "position":
            squeeze = float(self._p("gripper_close_squeeze"))
            extra = float(self._p("gripper_width_extra"))
            close_width = max(
                w_min, min(w_max, width - 2.0 * squeeze - extra)
            )
            close_pos = self._width_to_position(close_width)
            self._log(
                "CLOSE",
                "position mode: object %.1f mm - 2*%.1f mm squeeze - %.1f mm extra -> %.1f mm -> motor %.3f rad"
                % (width * 1000.0, squeeze * 1000.0, extra * 1000.0,
                   close_width * 1000.0, close_pos),
            )
        else:
            close_pos = float(self._p("gripper_close_position"))
            self._log(
                "CLOSE",
                "force mode: drive to %.3f rad with max_effort %.3f"
                % (close_pos, float(self._p("gripper_max_effort"))),
            )
        close_result = self._send_gripper(
            close_pos, float(self._p("gripper_max_effort")), "CLOSE"
        )
        if close_result is not None:
            implied = self._position_to_width(close_result.position)
            self._log(
                "CLOSE",
                "final position=%.3f rad (~%.1f mm) stalled=%s reached_goal=%s"
                % (close_result.position, implied * 1000.0,
                   close_result.stalled, close_result.reached_goal),
            )
            if mode == "force" and close_result.reached_goal and not close_result.stalled:
                text = "fingers reached close target without stalling; object may be missed"
                if self._p("fail_on_empty_close"):
                    raise RuntimeError(text)
                self._warn("VERIFY", text)
            elif close_result.stalled:
                self._log("VERIFY", "gripper stalled on an object (expected contact)")
            elif not close_result.reached_goal:
                if self._embedded and self._p("fail_on_empty_close"):
                    raise RuntimeError("gripper close returned neither contact nor a reached goal")
                self._warn(
                    "VERIFY",
                    "gripper neither reached the target nor stalled; "
                    "raise/lower gripper_max_effort or check the motor",
                )

        if not self._p("dry_run"):
            settle = max(0.0, float(self._p("close_settle")))
            if settle > 0.0:
                self._log("CLOSE", "settle %.2fs before lift" % settle)
                time.sleep(settle)
        if self._moveit is not None and not self._p("dry_run"):
            self._moveit.attach_object(frames["grasp"][:3, 3], width)

        lift = frames["lift"].copy()
        lift[:3, 3] += offset
        self._checked_terminal_move(lift, float(self._p("lift_duration")), "LIFT")
        if not self._p("dry_run"):
            settle = max(0.0, float(self._p("lift_settle")))
            if settle > 0.0:
                self._log("LIFT", "settle %.2fs before verify" % settle)
                time.sleep(settle)
        if (self._moveit is not None and not self._p("dry_run")
                and self._p("detach_after_lift")):
            self._moveit.detach_object(frames["grasp"][:3, 3])
        if not self._p("dry_run"):
            self._verify_after_lift(close_pos)

        self._log("DONE", "sequence complete")
        return True, "grasp sequence complete"

    # ------------------------------------------------------------------ #
    def _on_execute(self, _request, response):
        if self._busy:
            response.success = False
            response.message = "execution already running"
            return response
        self._busy = True
        outcome = {"ok": False, "msg": "unknown error"}
        done = threading.Event()

        def worker():
            try:
                outcome["ok"], outcome["msg"] = self._run_sequence()
            except Exception as exc:  # noqa: BLE001
                outcome["ok"] = False
                outcome["msg"] = str(exc)
                self._warn("FAIL", str(exc))
            finally:
                self._busy = False
                done.set()

        threading.Thread(target=worker, daemon=True).start()
        timeout = float(self._p("execute_timeout"))
        if not done.wait(timeout=max(0.1, timeout)):
            response.success = False
            response.message = "execution still running after %.1fs" % timeout
            return response
        response.success = bool(outcome["ok"])
        response.message = str(outcome["msg"])
        return response


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GraspExecutor()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()