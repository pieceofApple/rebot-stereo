"""uv + depth -> object position in base_link (diagnostic only).

Usage (inside the driver container, ROS sourced):
    python3 obj_base.py U V Z

U V : pixel centroid in the 960x540 left image
Z   : depth in metres
"""
import sys

import numpy as np
import rclpy
from rclpy.duration import Duration as RD
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener

R_EC = np.array([[0.010244, -0.585520, 0.810593],
                 [-0.999491, -0.030496, -0.009398],
                 [0.030223, -0.810084, -0.585534]])
T_EC = np.array([-0.098817, 0.036413, 0.099021])

if len(sys.argv) < 4:
    print(__doc__)
    sys.exit(1)

u = float(sys.argv[1]); v = float(sys.argv[2]); z = float(sys.argv[3])
fx = 554.769; fy = 554.769; cx = 468.887; cy = 282.520

rclpy.init()
n = Node("ob")
buf = Buffer()
TransformListener(buf, n)

tr = None
for _ in range(100):                      # up to 10 s; TF is often slow to fill
    rclpy.spin_once(n, timeout_sec=0.1)
    try:
        tr = buf.lookup_transform("base_link", "end_link",
                                  rclpy.time.Time(), timeout=RD(seconds=0.2))
        break
    except Exception:
        pass

if tr is None:
    print("no TF base_link -> end_link; is MoveIt/robot_state_publisher running?")
    n.destroy_node()
    rclpy.shutdown()
    sys.exit(2)

t = tr.transform.translation
q = tr.transform.rotation
x, y, zq, w = q.x, q.y, q.z, q.w
R = np.array([[1 - 2 * (y * y + zq * zq), 2 * (x * y - zq * w), 2 * (x * zq + y * w)],
              [2 * (x * y + zq * w), 1 - 2 * (x * x + zq * zq), 2 * (y * zq - x * w)],
              [2 * (x * zq - y * w), 2 * (y * zq + x * w), 1 - 2 * (x * x + y * y)]])
Pcam = np.array([(u - cx) / fx * z, (v - cy) / fy * z, z])
Pb = R @ (R_EC @ Pcam + T_EC) + np.array([t.x, t.y, t.z])
print("EE", np.round([t.x, t.y, t.z], 3).tolist())
print("OBJ base", np.round(Pb, 3).tolist(),
      "r", round(float(np.hypot(Pb[0], Pb[1])), 3))
n.destroy_node()
rclpy.shutdown()
