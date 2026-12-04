import rclpy, numpy as np
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.duration import Duration as RD
from tf2_ros import Buffer, TransformListener
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, PositionConstraint, OrientationConstraint, BoundingVolume
from shape_msgs.msg import SolidPrimitive
from geometry_msgs.msg import Pose

rclpy.init(); n = Node("probe")
buf = Buffer(); TransformListener(buf, n)
mg = ActionClient(n, MoveGroup, "/move_action")
mg.wait_for_server(10.0)
for _ in range(40): rclpy.spin_once(n, timeout_sec=0.1)
for _ in range(10): rclpy.spin_once(n, timeout_sec=0.05)
tr = buf.lookup_transform("base_link", "end_link", rclpy.time.Time(), timeout=RD(seconds=2.0))
t = tr.transform.translation; q = tr.transform.rotation
print("cur xyz", [round(t.x,4), round(t.y,4), round(t.z,4)])

g = MoveGroup.Goal(); req = g.request
req.group_name = "arm"; req.num_planning_attempts = 2; req.allowed_planning_time = 3.0
req.max_velocity_scaling_factor = 0.3; req.max_acceleration_scaling_factor = 0.25
req.start_state.is_diff = True
c = Constraints(); pc = PositionConstraint()
pc.header.frame_id = "base_link"; pc.link_name = "end_link"
bv = BoundingVolume(); sp = SolidPrimitive(); sp.type = SolidPrimitive.SPHERE; sp.dimensions = [0.01]
bv.primitives = [sp]; pp = Pose(); pp.position.x=t.x; pp.position.y=t.y; pp.position.z=t.z; pp.orientation.w = 1.0; bv.primitive_poses = [pp]
pc.constraint_region = bv; pc.weight = 1.0; c.position_constraints = [pc]
oc = OrientationConstraint(); oc.header.frame_id = "base_link"; oc.link_name = "end_link"
oc.orientation = q
oc.absolute_x_axis_tolerance = 0.2; oc.absolute_y_axis_tolerance = 0.2; oc.absolute_z_axis_tolerance = 0.2
oc.weight = 1.0; c.orientation_constraints = [oc]; req.goal_constraints = [c]
g.planning_options.plan_only = True
h = mg.send_goal_async(g)
rclpy.spin_until_future_complete(n, h, timeout_sec=10)
gh = h.result()
print("accepted", gh is not None and gh.accepted)
r = gh.get_result_async(); rclpy.spin_until_future_complete(n, r, timeout_sec=20)
rr = r.result()
print("code", rr.result.error_code.val, "msg", rr.result.error_code.message[:50])
pts = rr.result.planned_trajectory.joint_trajectory.points
print("points", len(pts), "names", list(rr.result.planned_trajectory.joint_trajectory.joint_names))
if pts:
    arr = np.array([p.positions for p in pts])
    print("q_start", np.round(arr[0],3).tolist())
    print("q_end  ", np.round(arr[-1],3).tolist())
n.destroy_node(); rclpy.shutdown()
