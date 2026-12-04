"""Move the six arm joints with FollowJointTrajectory.

Usage:
    python3 joint_move.py J1 J2 J3 J4 J5 J6 [DURATION_S]

Example:
    python3 joint_move.py 0 0 0 0 0 0 8      # go to the zero pose
"""
import sys
import time

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
q = [float(v) for v in sys.argv[1:7]]
dur = float(sys.argv[7]) if len(sys.argv) > 7 else 6.0

rclpy.init()
n = Node("joint_move")
cli = ActionClient(n, FollowJointTrajectory, "/rebotarm/follow_joint_trajectory")
if not cli.wait_for_server(5.0):
    print("no action server")
    sys.exit(1)
goal = FollowJointTrajectory.Goal()
traj = JointTrajectory()
traj.joint_names = JOINTS
pt = JointTrajectoryPoint()
pt.positions = q
pt.time_from_start = Duration(sec=int(dur), nanosec=0)
traj.points = [pt]
goal.trajectory = traj
h = cli.send_goal_async(goal)
rclpy.spin_until_future_complete(n, h, timeout_sec=10)
gh = h.result()
print("accepted", gh.accepted)
if gh.accepted:
    r = gh.get_result_async()
    rclpy.spin_until_future_complete(n, r, timeout_sec=dur + 40)
    res = r.result().result
    print("success", res.error_code, res.error_string)
n.destroy_node()
rclpy.shutdown()