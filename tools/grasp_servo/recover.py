"""Recover arm from a folded/limp pose to the survey pose.

Uses direct joint-space trajectory (no MoveIt) because MoveIt refuses to plan
from a start state that self-collides.
"""
import sys
import time
import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from rebotarm_msgs.msg import JointMotorState

JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
# waypoints: lift wrist first, then bend elbow, then restore wrist
WAYPOINTS = [
    [0.849, -0.872, -0.332, 0.10, 0.718, 0.947],
    [0.849, -0.872, -1.097, 0.10, 0.718, 0.947],
    [0.849, -0.872, -1.097, 1.175, 0.718, 0.947],
]

rclpy.init()
n = Node("recover")
q = {}
n.create_subscription(JointState, "/rebotarm/joint_states",
                      lambda m: q.__setitem__("q", np.array(m.position[:6])),
                      qos_profile_sensor_data)

motor = {}
for i in range(1, 7):
    n.create_subscription(JointMotorState, "/rebotarm/joints/joint%d/state" % i,
                          lambda m, i=i: motor.__setitem__(i, (int(m.status_code), float(m.torque))),
                          qos_profile_sensor_data)

t0 = time.time()
while (len(motor) < 6 or "q" not in q) and time.time() - t0 < 8:
    rclpy.spin_once(n, timeout_sec=0.1)

bad = {i: c for i, (c, _t) in motor.items() if c not in (0, 1)}
if bad:
    print("REFUSE: motor protection active %s -- power cycle the arm first" % bad)
    n.destroy_node(); rclpy.shutdown(); sys.exit(2)

print("start q", np.round(q["q"], 3).tolist())

cli = ActionClient(n, FollowJointTrajectory, "/rebotarm/follow_joint_trajectory")
if not cli.wait_for_server(5.0):
    print("no action server")
    sys.exit(1)
goal = FollowJointTrajectory.Goal()
traj = JointTrajectory()
traj.joint_names = JOINTS
t = 0.0
for wp in WAYPOINTS:
    t += 6.0
    pt = JointTrajectoryPoint()
    pt.positions = [float(v) for v in wp]
    sec = int(t)
    pt.time_from_start = Duration(sec=sec, nanosec=int((t - sec) * 1e9))
    traj.points.append(pt)
goal.trajectory = traj
h = cli.send_goal_async(goal)
rclpy.spin_until_future_complete(n, h, timeout_sec=10)
gh = h.result()
print("accepted", gh is not None and gh.accepted)
if gh and gh.accepted:
    r = gh.get_result_async()
    rclpy.spin_until_future_complete(n, r, timeout_sec=45)
    res = r.result().result
    print("success", res.error_code, res.error_string[:120])
n.destroy_node()
rclpy.shutdown()
