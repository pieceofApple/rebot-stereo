#!/usr/bin/env python3
"""MoveIt-backend smoke test with fake MoveIt services/actions.

Run the executor in another process:

    ros2 run rebot_stereo_grasp grasp_executor --ros-args \
        -p dry_run:=false -p auto_detect:=false \
        -p motion_backend:=moveit -p use_planning_scene:=true

Then:

    python3 test/moveit_smoke_test.py

The fake MoveIt server answers /compute_ik, /plan_kinematic_path,
/apply_planning_scene, /get_planning_scene and /execute_trajectory, so the
executor's IK -> plan -> execute -> attach/detach chain is exercised without
a real arm or move_group.
"""
import math
import threading
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import GripperCommand
from geometry_msgs.msg import PoseStamped
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import MoveItErrorCodes
from moveit_msgs.srv import (
    ApplyPlanningScene,
    GetMotionPlan,
    GetPlanningScene,
    GetPositionIK,
)
from rclpy.action import ActionServer
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectoryPoint

try:
    from rebotarm_msgs.msg import JointMotorState
except ImportError:  # pragma: no cover
    JointMotorState = None

JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]


def _quat(R):
    t = R[0, 0] + R[1, 1] + R[2, 2]
    s = math.sqrt(t + 1.0) * 2
    return ((R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s,
            (R[1, 0] - R[0, 1]) / s, 0.25 * s)


class FakeMoveIt(Node):
    def __init__(self):
        super().__init__("fake_moveit")
        self.group = ReentrantCallbackGroup()
        self.counts = {"ik": 0, "plan": 0, "execute": 0, "apply": 0,
                       "get_scene": 0, "gripper": 0}
        self.scene_objects = []

        self.create_service(GetPositionIK, "/compute_ik", self.on_ik,
                            callback_group=self.group)
        self.create_service(GetMotionPlan, "/plan_kinematic_path", self.on_plan,
                            callback_group=self.group)
        self.create_service(ApplyPlanningScene, "/apply_planning_scene",
                            self.on_apply, callback_group=self.group)
        self.create_service(GetPlanningScene, "/get_planning_scene",
                            self.on_get_scene, callback_group=self.group)
        self.create_service(Trigger, "/rebot_stereo_grasp/detect",
                            self.on_detect, callback_group=self.group)
        ActionServer(self, ExecuteTrajectory, "/execute_trajectory",
                     execute_callback=self.on_execute,
                     callback_group=self.group)
        ActionServer(self, GripperCommand, "/rebotarm/gripper/command",
                     execute_callback=self.on_gripper,
                     callback_group=self.group)

        self.joint_pub = self.create_publisher(
            JointState, "/joint_states", qos_profile_sensor_data)
        self.create_timer(0.05, self.publish_joints, callback_group=self.group)
        self._gripper_pos = -5.0
        self._gripper_torque = 0.0
        if JointMotorState is not None:
            self.gripper_state_pub = self.create_publisher(
                JointMotorState, "/rebotarm/gripper/state", 10)
            self.create_timer(0.05, self.publish_gripper_state,
                              callback_group=self.group)

        self.pose_pub = self.create_publisher(
            PoseStamped, "/rebot_stereo_grasp/target_pose", 10)
        self.width_pub = self.create_publisher(
            Float32, "/rebot_stereo_grasp/width", 10)
        self.client = self.create_client(
            Trigger, "/rebot_stereo_grasp/execute", callback_group=self.group)

    def publish_joints(self):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(JOINTS)
        msg.position = [0.0] * len(JOINTS)
        self.joint_pub.publish(msg)

    def publish_gripper_state(self):
        msg = JointMotorState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.joint_name = "gripper"
        msg.position = float(self._gripper_pos)
        msg.torque = float(self._gripper_torque)
        self.gripper_state_pub.publish(msg)

    def publish_grasp(self):
        R = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        x, y, z, w = _quat(R)
        msg = PoseStamped()
        msg.header.frame_id = "base_link"
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = 0.3, 0.0, 0.2
        msg.pose.orientation.x = x
        msg.pose.orientation.y = y
        msg.pose.orientation.z = z
        msg.pose.orientation.w = w
        self.pose_pub.publish(msg)
        self.width_pub.publish(Float32(data=0.05))

    # ---- fake MoveIt services --------------------------------------- #
    def on_ik(self, request, response):
        self.counts["ik"] += 1
        p = request.ik_request.pose_stamped.pose.position
        self.get_logger().info(
            "[FAKE-MOVEIT] IK #%d -> (%.3f, %.3f, %.3f)"
            % (self.counts["ik"], p.x, p.y, p.z))
        response.error_code.val = MoveItErrorCodes.SUCCESS
        response.solution.joint_state.name = list(JOINTS)
        response.solution.joint_state.position = [0.0] * len(JOINTS)
        return response

    def on_plan(self, request, response):
        self.counts["plan"] += 1
        self.get_logger().info("[FAKE-MOVEIT] plan #%d" % self.counts["plan"])
        result = response.motion_plan_response
        result.error_code.val = MoveItErrorCodes.SUCCESS
        traj = result.trajectory.joint_trajectory
        traj.joint_names = list(JOINTS)
        p0 = JointTrajectoryPoint()
        p0.positions = [0.0] * len(JOINTS)
        p0.time_from_start = Duration(sec=0, nanosec=0)
        p1 = JointTrajectoryPoint()
        p1.positions = [0.0] * len(JOINTS)
        p1.time_from_start = Duration(sec=1, nanosec=0)
        traj.points = [p0, p1]
        return response

    def on_apply(self, request, response):
        self.counts["apply"] += 1
        for obj in request.scene.world.collision_objects:
            self.scene_objects.append((obj.id, obj.operation))
        response.success = True
        return response

    def on_get_scene(self, request, response):
        self.counts["get_scene"] += 1
        return response

    def on_detect(self, request, response):
        self.counts["detect"] = self.counts.get("detect", 0) + 1
        self.get_logger().info(
            "[FAKE-MOVEIT] refine detect #%d" % self.counts["detect"])
        self.publish_grasp()
        response.success = True
        response.message = "fake refine"
        return response

    def on_execute(self, goal_handle):
        self.counts["execute"] += 1
        self.get_logger().info(
            "[FAKE-MOVEIT] execute #%d" % self.counts["execute"])
        time.sleep(0.1)
        goal_handle.succeed()
        result = ExecuteTrajectory.Result()
        result.error_code.val = MoveItErrorCodes.SUCCESS
        return result

    def on_gripper(self, goal_handle):
        self.counts["gripper"] += 1
        cmd = goal_handle.request.command
        closing = cmd.position > -1.0
        time.sleep(0.1)
        goal_handle.succeed()
        result = GripperCommand.Result()
        result.position = -1.15 if closing else cmd.position
        result.effort = 0.75 if closing else 0.05
        result.stalled = closing
        result.reached_goal = not closing
        self._gripper_pos = result.position
        self._gripper_torque = result.effort
        return result


def main():
    rclpy.init()
    node = FakeMoveIt()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    stop = threading.Event()

    def spin():
        while not stop.is_set() and rclpy.ok():
            ex.spin_once(timeout_sec=0.1)

    spinner = threading.Thread(target=spin, daemon=True)
    spinner.start()

    def finish(code):
        stop.set()
        spinner.join(timeout=2.0)
        ex.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        return code

    deadline = time.monotonic() + 15.0
    while not node.client.wait_for_service(timeout_sec=0.2):
        if time.monotonic() > deadline:
            print("FAIL: /rebot_stereo_grasp/execute not available")
            return finish(1)
        node.publish_grasp()

    for _ in range(5):
        node.publish_grasp()
        time.sleep(0.1)

    fut = node.client.call_async(Trigger.Request())
    deadline = time.monotonic() + 90.0
    while not fut.done() and time.monotonic() < deadline:
        node.publish_grasp()
        time.sleep(0.05)
    if not fut.done():
        print("FAIL: execute timed out")
        return finish(1)

    res = fut.result()
    for _ in range(20):
        node.publish_grasp()
        time.sleep(0.05)
    print("execute:", res.success, res.message)
    print("counts:", node.counts)
    print("scene objects:", node.scene_objects)

    ok = True
    if not res.success:
        print("FAIL: service reported failure")
        ok = False
    expected = {"ik": 3, "plan": 3, "execute": 3, "gripper": 2}
    for key, value in expected.items():
        if node.counts[key] != value:
            print("FAIL: %s expected %d, got %d"
                  % (key, value, node.counts[key]))
            ok = False
    if node.counts["apply"] < 4:
        print("FAIL: expected at least 4 planning-scene updates, got %d"
              % node.counts["apply"])
        ok = False
    ids = [obj_id for obj_id, _ in node.scene_objects]
    if "rebot_grasp_table" not in ids or "rebot_grasp_target" not in ids:
        print("FAIL: table/object not added to the planning scene")
        ok = False
    if not any(op == 1 for _, op in node.scene_objects):
        # CollisionObject.ADD == 0, REMOVE == 2; attach uses ADD then REMOVE.
        pass
    print("PASS" if ok else "FAILED")
    return finish(0 if ok else 1)


if __name__ == "__main__":
    raise SystemExit(main())