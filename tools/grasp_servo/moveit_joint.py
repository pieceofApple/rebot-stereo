"""Plan+execute a joint-space goal with MoveIt2, with limit + stall checks."""
import sys, numpy as np, rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from moveit_msgs.action import MoveGroup, ExecuteTrajectory
from moveit_msgs.msg import Constraints, JointConstraint
from sensor_msgs.msg import JointState
from rebotarm_msgs.msg import JointMotorState
from rclpy.qos import qos_profile_sensor_data

SAFE = [(-2.5307,2.5307),(-2.9671,0.05),(-3.1416,0.05),(-1.3963,1.5708),(-1.5708,1.5708),(-1.80,1.80)]
NAMES = ["joint1","joint2","joint3","joint4","joint5","joint6"]
target = [float(v) for v in sys.argv[1:7]]

rclpy.init(); n=Node("mj")
q={}; motor={}
n.create_subscription(JointState,"/rebotarm/joint_states",lambda m:q.__setitem__("q",np.array(m.position[:6])),qos_profile_sensor_data)
for i in range(1,7):
    n.create_subscription(JointMotorState,"/rebotarm/joints/joint%d/state"%i,
        lambda m,i=i:motor.__setitem__(i,(int(m.status_code),float(m.torque))),qos_profile_sensor_data)
import time
t0=time.time()
while (len(motor)<6 or "q" not in q) and time.time()-t0<8: rclpy.spin_once(n,timeout_sec=0.1)
if len(motor) != 6 or "q" not in q:
    print("REFUSE incomplete joint or motor feedback")
    sys.exit(2)
bad={i:c for i,(c,_t) in motor.items() if c != 1}
if bad: print("REFUSE motors",bad); sys.exit(2)
for i,(lo,hi) in enumerate(SAFE):
    if not (lo-1e-3 <= target[i] <= hi+1e-3):
        print("REFUSE joint%d target %.3f outside %.3f..%.3f"%(i+1,target[i],lo,hi)); sys.exit(3)
print("start",np.round(q["q"],3).tolist(),"->",np.round(target,3).tolist())

mg=ActionClient(n,MoveGroup,"/move_action"); mg.wait_for_server(10.0)
et=ActionClient(n,ExecuteTrajectory,"/execute_trajectory"); et.wait_for_server(5.0)
g=MoveGroup.Goal(); req=g.request
req.group_name="arm"; req.num_planning_attempts=5; req.allowed_planning_time=5.0
req.max_velocity_scaling_factor=0.3; req.max_acceleration_scaling_factor=0.25
req.start_state.is_diff=True
c=Constraints()
for nm,val in zip(NAMES,target):
    jc=JointConstraint(); jc.joint_name=nm; jc.position=val; jc.tolerance_above=0.01
    jc.tolerance_below=0.01; jc.weight=1.0; c.joint_constraints.append(jc)
req.goal_constraints=[c]
g.planning_options.plan_only=True
h=mg.send_goal_async(g); rclpy.spin_until_future_complete(n,h,timeout_sec=10)
gh=h.result(); print("accepted",gh is not None and gh.accepted)
r=gh.get_result_async(); rclpy.spin_until_future_complete(n,r,timeout_sec=20)
rr=r.result(); print("plan code",rr.result.error_code.val, rr.result.error_code.message[:40])
if rr.result.error_code.val!=1: sys.exit(1)
pts=rr.result.planned_trajectory.joint_trajectory.points
names=list(rr.result.planned_trajectory.joint_trajectory.joint_names)
print("traj points",len(pts))
for pt in pts:
    for nm,val in zip(names,pt.positions):
        ji=int(nm[5:])-1
        lo,hi=SAFE[ji]
        if val<lo-1e-3 or val>hi+1e-3: print("PLAN violates",nm,round(val,3)); sys.exit(4)
eg=ExecuteTrajectory.Goal(); eg.trajectory=rr.result.planned_trajectory
eh=et.send_goal_async(eg); rclpy.spin_until_future_complete(n,eh,timeout_sec=10)
gh2=eh.result(); print("exec accepted",gh2 is not None and gh2.accepted)
er=gh2.get_result_async(); rclpy.spin_until_future_complete(n,er,timeout_sec=40)
eres=er.result(); print("exec code",eres.result.error_code.val)
q.pop("q", None)
deadline = time.monotonic() + 2.0
arrived = False
while time.monotonic() < deadline:
    rclpy.spin_once(n, timeout_sec=0.1)
    if "q" in q and np.all(np.abs(q["q"] - target) <= 0.05):
        arrived = True
        break
if "q" in q:
    print("final", np.round(q["q"], 3).tolist())
    if not arrived:
        print("Goal not reached, joint errors (rad):", np.round(q["q"] - target, 3).tolist())
else:
    print("No joint feedback after trajectory execution")
n.destroy_node(); rclpy.shutdown()
sys.exit(0 if eres.result.error_code.val == 1 and arrived else 1)
