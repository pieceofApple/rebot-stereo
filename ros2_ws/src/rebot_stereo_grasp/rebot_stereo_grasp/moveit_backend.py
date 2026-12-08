"""MoveIt 2 motion backend for the grasp executor.

This ports the motion strategy used by ``rebot-mujoco``'s
``stereo_pick_node`` to the real arm:

  * ``/compute_ik`` (GetPositionIK) with the current joints as seed
  * ``/plan_kinematic_path`` (GetMotionPlan, OMPL RRTConnect)
  * ``/execute_trajectory`` (ExecuteTrajectory)
  * optional planning scene: table + object box, touch links, attach/detach

The driver still owns the gripper (``control_msgs/GripperCommand``); MoveIt
only plans and executes the six arm joints through
``/rebotarm/follow_joint_trajectory``.
"""
from __future__ import annotations

import time

import numpy as np
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import (
    AllowedCollisionEntry,
    AllowedCollisionMatrix,
    AttachedCollisionObject,
    CollisionObject,
    Constraints,
    JointConstraint,
    MoveItErrorCodes,
    PlanningScene,
    PlanningSceneComponents,
    RobotState,
)
from moveit_msgs.srv import (
    ApplyPlanningScene,
    GetMotionPlan,
    GetPlanningScene,
    GetPositionIK,
)
from rclpy.action import ActionClient
from builtin_interfaces.msg import Duration
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Header

from .geometry import matrix_to_quat


class MoveItBackend:
    def __init__(self, node, get_param):
        self.node = node
        self._p = get_param
        self._joints: dict[str, float] = {}

        self._ik_client = node.create_client(GetPositionIK, "/compute_ik")
        self._plan_client = node.create_client(GetMotionPlan, "/plan_kinematic_path")
        self._scene_client = node.create_client(
            ApplyPlanningScene, "/apply_planning_scene"
        )
        self._get_scene_client = node.create_client(
            GetPlanningScene, "/get_planning_scene"
        )
        self._execute_client = ActionClient(
            node, ExecuteTrajectory, "/execute_trajectory"
        )

        for topic in ("/joint_states", "/rebotarm/joint_states"):
            node.create_subscription(
                JointState, topic, self._on_joint_state,
                qos_profile_sensor_data,
            )

    # ------------------------------------------------------------------ #
    def _on_joint_state(self, msg: JointState) -> None:
        for name, position in zip(msg.name, msg.position):
            self._joints[str(name)] = float(position)

    @staticmethod
    def _duration(seconds: float) -> Duration:
        sec = int(seconds)
        return Duration(sec=sec, nanosec=int((seconds - sec) * 1e9))

    def _wait_future(self, future, timeout: float, label: str):
        deadline = time.monotonic() + float(timeout)
        while not future.done():
            if time.monotonic() > deadline:
                raise TimeoutError("%s timed out after %.1fs" % (label, timeout))
            time.sleep(0.02)
        return future.result()

    @property
    def joint_names(self) -> list[str]:
        return [str(v) for v in self._p("moveit_joint_names")]

    def current_joints(self, timeout: float = 5.0) -> list[float]:
        names = self.joint_names
        deadline = time.monotonic() + float(timeout)
        while time.monotonic() < deadline:
            if all(name in self._joints for name in names):
                return [self._joints[name] for name in names]
            time.sleep(0.05)
        raise RuntimeError(
            "timed out waiting for %s on /joint_states" % names
        )

    def wait_ready(self, timeout: float = 30.0) -> None:
        services = (
            (self._ik_client, "/compute_ik"),
            (self._plan_client, "/plan_kinematic_path"),
            (self._scene_client, "/apply_planning_scene"),
            (self._get_scene_client, "/get_planning_scene"),
        )
        for client, name in services:
            if not client.wait_for_service(timeout_sec=timeout):
                raise RuntimeError("MoveIt service %s is unavailable" % name)
        if not self._execute_client.wait_for_server(timeout_sec=timeout):
            raise RuntimeError("MoveIt action /execute_trajectory is unavailable")

    # ------------------------------------------------------------------ #
    @staticmethod
    def _pose_from_matrix(T: np.ndarray) -> Pose:
        pose = Pose()
        pose.position.x = float(T[0, 3])
        pose.position.y = float(T[1, 3])
        pose.position.z = float(T[2, 3])
        qx, qy, qz, qw = matrix_to_quat(T[:3, :3])
        pose.orientation.x = qx
        pose.orientation.y = qy
        pose.orientation.z = qz
        pose.orientation.w = qw
        return pose

    @staticmethod
    def _box_pose(center) -> Pose:
        pose = Pose()
        pose.position.x = float(center[0])
        pose.position.y = float(center[1])
        pose.position.z = float(center[2])
        pose.orientation.w = 1.0
        return pose

    def compute_ik(self, T: np.ndarray, seed=None,
                   attempts: int = 1, timeout: float | None = None):
        if seed is None:
            seed = self.current_joints()
        budget = float(timeout or self._p("moveit_ik_timeout"))
        names = self.joint_names
        request = GetPositionIK.Request()
        ik = request.ik_request
        ik.group_name = str(self._p("moveit_group"))
        ik.ik_link_name = str(self._p("moveit_ik_link"))
        ik.pose_stamped = PoseStamped(
            header=Header(frame_id=str(self._p("base_frame"))),
            pose=self._pose_from_matrix(T),
        )
        ik.robot_state = RobotState(
            is_diff=True,
            joint_state=JointState(name=names, position=[float(v) for v in seed]),
        )
        ik.avoid_collisions = False
        response = None
        for attempt in range(max(1, int(attempts))):
            ik.timeout = self._duration(budget)
            response = self._wait_future(
                self._ik_client.call_async(request), budget + 5.0, "compute_ik"
            )
            if (response is not None
                    and response.error_code.val == MoveItErrorCodes.SUCCESS):
                break
            if attempt + 1 < max(1, int(attempts)):
                time.sleep(0.4)
        if response is None or response.error_code.val != MoveItErrorCodes.SUCCESS:
            code = response.error_code.val if response else "timeout"
            self.node.get_logger().warn(
                "[MOVEIT][IK] failed code=%s xyz=%s"
                % (code, np.round(T[:3, 3], 4).tolist())
            )
            return None
        solution = dict(
            zip(response.solution.joint_state.name,
                response.solution.joint_state.position)
        )
        if not all(name in solution for name in names):
            self.node.get_logger().warn("[MOVEIT][IK] response missing arm joints")
            return None
        return [float(solution[name]) for name in names]

    # ------------------------------------------------------------------ #
    def plan_and_execute(self, label: str, T: np.ndarray) -> None:
        names = self.joint_names
        start = self.current_joints()
        goal = self.compute_ik(T, seed=start)
        if goal is None:
            raise RuntimeError(
                "MoveIt IK failed for %s xyz=%s"
                % (label, np.round(T[:3, 3], 4).tolist())
            )

        # Plan from the measured joints: the arm may sag between the previous
        # execution and this call, and MoveIt rejects a stale start state.
        start = self.current_joints()
        tolerance = float(self._p("moveit_joint_tolerance"))
        request = GetMotionPlan.Request()
        plan = request.motion_plan_request
        plan.group_name = str(self._p("moveit_group"))
        plan.pipeline_id = str(self._p("moveit_pipeline"))
        plan.planner_id = str(self._p("moveit_planner"))
        plan.allowed_planning_time = float(self._p("moveit_planning_time"))
        plan.num_planning_attempts = int(self._p("moveit_planning_attempts"))
        plan.max_velocity_scaling_factor = float(
            self._p("moveit_velocity_scaling")
        )
        plan.max_acceleration_scaling_factor = float(
            self._p("moveit_acceleration_scaling")
        )
        plan.start_state = RobotState(
            is_diff=True,
            joint_state=JointState(name=names, position=start),
        )
        plan.goal_constraints = [
            Constraints(
                joint_constraints=[
                    JointConstraint(
                        joint_name=name,
                        position=float(value),
                        tolerance_above=tolerance,
                        tolerance_below=tolerance,
                        weight=1.0,
                    )
                    for name, value in zip(names, goal)
                ]
            )
        ]
        self.node.get_logger().info(
            "[MOVEIT][PLAN] %s goal_joints=%s"
            % (label, [round(v, 4) for v in goal])
        )
        response = self._wait_future(
            self._plan_client.call_async(request),
            float(self._p("moveit_planning_time")) + 15.0,
            "plan " + label,
        )
        if response is None:
            raise RuntimeError("MoveIt planning timed out for %s" % label)
        result = response.motion_plan_response
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(
                "MoveIt planning failed for %s: %s %s"
                % (label, result.error_code.val, result.error_code.message)
            )
        guard = getattr(self.node, "_trajectory_guard", None)
        if guard is not None:
            guard(result.trajectory.joint_trajectory)
        points = len(result.trajectory.joint_trajectory.points)
        self.node.get_logger().info(
            "[MOVEIT][PLAN] %s ok points=%d" % (label, points)
        )

        send = self._wait_future(
            self._execute_client.send_goal_async(
                ExecuteTrajectory.Goal(trajectory=result.trajectory)
            ),
            5.0,
            "execute send " + label,
        )
        if send is None or not send.accepted:
            raise RuntimeError("MoveIt ExecuteTrajectory goal rejected for %s" % label)
        try:
            action_result = self._wait_future(
                send.get_result_async(),
                float(self._p("moveit_action_timeout")),
                "execute " + label,
            )
        except TimeoutError:
            send.cancel_goal_async()
            raise
        if action_result is None:
            raise RuntimeError("MoveIt execution timed out for %s" % label)
        error = action_result.result.error_code
        if error.val != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(
                "MoveIt execution failed for %s: %s" % (label, error.val)
            )
        self.node.get_logger().info("[MOVEIT][EXEC] %s done" % label)

    def wait_until_settled(self, goal, timeout: float = 10.0,
                           tol: float = 0.06) -> bool:
        deadline = time.monotonic() + float(timeout)
        while time.monotonic() < deadline:
            try:
                current = self.current_joints(timeout=1.0)
            except Exception:  # noqa: BLE001
                time.sleep(0.1)
                continue
            if max(abs(a - b) for a, b in zip(current, goal)) < tol:
                return True
            time.sleep(0.1)
        return False

    # ------------------------------------------------------------------ #
    def _apply_scene(self, scene: PlanningScene, label: str) -> bool:
        response = self._wait_future(
            self._scene_client.call_async(
                ApplyPlanningScene.Request(scene=scene)
            ),
            float(self._p("moveit_scene_timeout")),
            "apply scene " + label,
        )
        ok = bool(response and response.success)
        if not ok:
            self.node.get_logger().warn("[MOVEIT][SCENE] %s rejected" % label)
        return ok

    def _box(self, object_id: str, center, dimensions) -> CollisionObject:
        return CollisionObject(
            id=object_id,
            header=Header(frame_id=str(self._p("base_frame"))),
            primitives=[
                SolidPrimitive(
                    type=SolidPrimitive.BOX,
                    dimensions=[float(v) for v in dimensions],
                )
            ],
            primitive_poses=[self._box_pose(center)],
            operation=CollisionObject.ADD,
        )

    def clear_scene(self) -> None:
        if not self._p("use_planning_scene"):
            return
        scene = PlanningScene(is_diff=True)
        for object_id in ("rebot_grasp_table", "rebot_grasp_target"):
            scene.world.collision_objects.append(
                CollisionObject(id=object_id, operation=CollisionObject.REMOVE)
            )
            scene.robot_state.attached_collision_objects.append(
                AttachedCollisionObject(
                    link_name=str(self._p("moveit_ik_link")),
                    object=CollisionObject(
                        id=object_id, operation=CollisionObject.REMOVE
                    ),
                )
            )
        self._apply_scene(scene, "clear stale objects")

    def setup_scene(self, object_center, object_width: float) -> None:
        if not self._p("use_planning_scene"):
            self.node.get_logger().info(
                "[MOVEIT][SCENE] disabled; planning without table/object"
            )
            return
        self.clear_scene()
        table_dims = [float(v) for v in self._p("table_dimensions")]
        table_center = [float(v) for v in self._p("table_center")]
        object_height = float(self._p("object_height"))
        dims = [max(0.005, float(object_width)),
                max(0.005, float(object_width)),
                max(0.005, object_height)]
        scene = PlanningScene(is_diff=True)
        scene.world.collision_objects = [
            self._box("rebot_grasp_table", table_center, table_dims),
            self._box("rebot_grasp_target", object_center, dims),
        ]
        if not self._apply_scene(scene, "table+object"):
            raise RuntimeError("MoveIt rejected table/object collision geometry")
        # The gripper must touch the target; the table may touch the base.
        self._set_touch_collisions(
            "rebot_grasp_target", True,
            list(self._p("moveit_touch_links")),
        )
        self._set_touch_collisions(
            "rebot_grasp_table", True,
            [str(v) for v in self._p("moveit_table_touch_links")],
        )
        self.node.get_logger().info(
            "[MOVEIT][SCENE] table=%s object=%s dims=%s"
            % (table_center, np.round(object_center, 4).tolist(),
               [round(v, 4) for v in dims])
        )

    def _set_touch_collisions(self, object_id: str, allowed: bool,
                              links) -> bool:
        request = GetPlanningScene.Request()
        request.components.components = (
            PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
        )
        response = self._wait_future(
            self._get_scene_client.call_async(request),
            float(self._p("moveit_scene_timeout")),
            "get scene acm",
        )
        if response is None:
            return False
        acm: AllowedCollisionMatrix = response.scene.allowed_collision_matrix
        for link in links:
            self._set_acm_pair(acm, object_id, str(link), allowed)
        return self._apply_scene(
            PlanningScene(is_diff=True, allowed_collision_matrix=acm),
            "acm " + object_id,
        )

    @staticmethod
    def _set_acm_pair(acm: AllowedCollisionMatrix, first: str,
                      second: str, allowed: bool) -> None:
        for name in (first, second):
            if name in acm.entry_names:
                continue
            acm.entry_names.append(name)
            for entry in acm.entry_values:
                entry.enabled.append(False)
            acm.entry_values.append(
                AllowedCollisionEntry(enabled=[False] * len(acm.entry_names))
            )
        i = acm.entry_names.index(first)
        j = acm.entry_names.index(second)
        acm.entry_values[i].enabled[j] = allowed
        acm.entry_values[j].enabled[i] = allowed

    def attach_object(self, object_center, object_width: float) -> None:
        if not self._p("use_planning_scene") or self._p("dry_run"):
            return
        dims = [
            max(0.005, float(object_width)),
            max(0.005, float(object_width)),
            max(0.005, float(self._p("object_height"))),
        ]
        attached = AttachedCollisionObject(
            link_name=str(self._p("moveit_ik_link")),
            touch_links=[str(v) for v in self._p("moveit_touch_links")],
            object=self._box("rebot_grasp_target", object_center, dims),
        )
        scene = PlanningScene(
            is_diff=True,
            robot_state=RobotState(
                is_diff=True,
                attached_collision_objects=[attached],
            ),
        )
        scene.world.collision_objects.append(
            CollisionObject(
                id="rebot_grasp_target", operation=CollisionObject.REMOVE
            )
        )
        if not self._apply_scene(scene, "attach target"):
            raise RuntimeError("MoveIt rejected attaching the target")

    def detach_object(self, object_center) -> None:
        if not self._p("use_planning_scene") or self._p("dry_run"):
            return
        scene = PlanningScene(
            is_diff=True,
            robot_state=RobotState(
                is_diff=True,
                attached_collision_objects=[
                    AttachedCollisionObject(
                        link_name=str(self._p("moveit_ik_link")),
                        object=CollisionObject(
                            id="rebot_grasp_target",
                            operation=CollisionObject.REMOVE,
                        ),
                    )
                ],
            ),
        )
        self._apply_scene(scene, "detach target")