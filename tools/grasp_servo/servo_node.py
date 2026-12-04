"""Relative visual-servo grasp for the reBot B601-DM (MoveIt2 backend).

Run inside the driver container after sourcing ROS + the workspace:

    source /opt/ros/jazzy/setup.bash
    source /workspace/ros2_ws/install/setup.bash
    python3 /workspace/tools/grasp_servo/servo_node.py <mode> [args]

Modes
-----
status
    Print per-joint status_code / torque and whether motion is allowed.
pick
    FastSAM segmentation; prints OBJ id, centroid uv, depth, bbox.
    Use the OBJ id as the target for the *_obj modes below.
trackobj OBJ_ID [SECONDS]
    Segment, then track that FastSAM object (no bbox typing).
approach_obj OBJ_ID [STOP_M]
    Segment, then approach the given FastSAM object to STOP_M (default 0.10).
align_obj OBJ_ID [STOP_M]
    Segment, then centre the given object on the tool axis at STOP_M (0.05).
trackonly X Y W H [SECONDS]
    Bbox fallback: X Y W H are pixels of the 960x540 left image.
approach_dist X Y W H [STOP_M]
    Bbox fallback for approach_obj.
align_dist X Y W H [STOP_M]
    Bbox fallback for align_obj.
grasp_now [ADVANCE_M] [LIFT_M]
    Advance along the tool axis, force-close, lift, judge by gripper effort.
track X Y W H [Z_DES]
    Legacy image-error servo to camera-object distance Z_DES.
approach U V [Z_DES]
    Legacy vision-centroid servo.
servo U V [ZOFF]
    Legacy servo + immediate grasp.

All motion goes through MoveIt2 (/move_action + /execute_trajectory) and is
blocked when a motor is in protection, near a joint limit, or out of reach.
"""
import sys
import time

import cv2
import numpy as np

try:
    import rclpy
except ModuleNotFoundError:
    raise SystemExit(
        "rclpy not found: this script must run inside the ROS container.\n"
        "  bash tools/grasp_servo/run.sh servo_node.py status"
    )
from geometry_msgs.msg import Pose
from rclpy.action import ActionClient
from rclpy.duration import Duration as RD
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener
from std_msgs.msg import String
from control_msgs.action import GripperCommand, FollowJointTrajectory
from rebotarm_msgs.action import MoveToPose
from rebotarm_msgs.srv import MoveToPoseIK
from rebotarm_msgs.msg import JointMotorState
from moveit_msgs.action import MoveGroup, ExecuteTrajectory
from moveit_msgs.msg import (Constraints, PositionConstraint, OrientationConstraint,
                             BoundingVolume)
from shape_msgs.msg import SolidPrimitive
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
from sensor_msgs.msg import JointState
import pinocchio as pin
import sys as _sys
_sys.path.insert(0, "/workspace/ros2_ws/third_party/reBotArm_control_py")
from reBotArm_control_py.kinematics.inverse_kinematics import solve_ik, IKParams
URDF = "/workspace/ros2_ws/third_party/reBotArm_control_py/urdf/DM/urdf/ReBot_Arm_DM.urdf"

# calibrated end -> camera_optical (t_end_cam.yaml)
R_EC = np.array([[0.010244, -0.585520, 0.810593],
                 [-0.999491, -0.030496, -0.009398],
                 [0.030223, -0.810084, -0.585534]])
T_EC = np.array([-0.098817, 0.036413, 0.099021])
L_TIP = 0.0356
# safe joint limits (from operator), rad
SAFE_LIMITS = [(-2.5307, 2.5307), (-2.9671, 0.05), (-3.1416, 0.05),
               (-1.3963, 1.5708), (-1.5708, 1.5708), (-1.80, 1.80)]
MODEL = "/workspace/yolo/FastSAM-s.pt"


class Servo(Node):
    def __init__(self):
        super().__init__("servo")
        self.rgb = self.sd = self.K = None
        self.create_subscription(Image, "/stereo/left/image_raw", self._rgb, qos_profile_sensor_data)
        self.create_subscription(Image, "/stereo/depth_stereo", self._sd, qos_profile_sensor_data)
        self.right = None
        self.create_subscription(Image, "/stereo/right/image_raw", self._right, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/stereo/left/camera_info", self._k, qos_profile_sensor_data)
        self.buf = Buffer(); TransformListener(self.buf, self)
        self.move = ActionClient(self, MoveToPose, "/rebotarm/move_to_pose")
        self.ik_cli = self.create_client(MoveToPoseIK, "/rebotarm/move_to_pose_ik")
        self.mg = ActionClient(self, MoveGroup, "/move_action")
        self.etraj = ActionClient(self, ExecuteTrajectory, "/execute_trajectory")
        self.motor = {}
        for _i in range(1, 7):
            self.create_subscription(
                JointMotorState, "/rebotarm/joints/joint%d/state" % _i,
                lambda m, i=_i: self.motor.__setitem__(i, (int(m.status_code), float(m.torque))),
                qos_profile_sensor_data)
        self.jarm = ActionClient(self, FollowJointTrajectory, "/rebotarm/follow_joint_trajectory")
        self.q = None
        self.track_pub = self.create_publisher(String, "/servo/track", 10)
        self.trackr_pub = self.create_publisher(String, "/servo/track_r", 10)
        self.create_subscription(JointState, "/rebotarm/joint_states", self._js, qos_profile_sensor_data)
        self.pin_model = pin.buildModelFromUrdf(URDF)
        self.mdata = self.pin_model.createData()
        self.fid = self.pin_model.getFrameId("end_link")
        self.grip = ActionClient(self, GripperCommand, "/rebotarm/gripper/command")
        self.model = None

    def _rgb(self, m):
        self.rgb = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)[:, :, :3].copy()

    def _sd(self, m):
        self.sd = np.frombuffer(m.data, np.float32).reshape(m.height, m.width)

    def _right(self, m):
        self.right = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)[:, :, :3].copy()

    def _k(self, m):
        self.K = np.array(m.k).reshape(3, 3)

    def _js(self, m):
        if len(m.position) >= 6:
            self.q = np.array(m.position[:6], dtype=np.float64)

    def spin(self, t):
        t0 = time.time()
        while time.time() - t0 < t:
            rclpy.spin_once(self, timeout_sec=0.05)

    def end_pose(self):
        for _ in range(30):
            try:
                tr = self.buf.lookup_transform("base_link", "end_link", rclpy.time.Time(), timeout=RD(seconds=0.2))
                q = tr.transform.rotation; t = tr.transform.translation
                x, y, z, w = q.x, q.y, q.z, q.w
                R = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                              [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                              [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
                return R, np.array([t.x, t.y, t.z]), (x, y, z, w)
            except Exception:
                self.spin(0.1)
        raise RuntimeError("no TF base->end_link")

    def segment(self, img=None):
        """Run FastSAM on a *frozen* frame.

        FastSAM on CPU takes seconds; if we segment the live self.rgb, the
        camera keeps publishing during inference and the returned masks no
        longer match the frame the user sees.  Always pass a copied frame.
        """
        img = self.rgb if img is None else img
        print("dbg rgb=%s sd=%s K=%s"%(None if img is None else img.shape, None if self.sd is None else self.sd.shape, self.K is not None))
        if img is None or self.sd is None or self.K is None:
            return []
        if self.model is None:
            from ultralytics import FastSAM
            self.model = FastSAM(MODEL)
        res = self.model(img, device="cpu", retina_masks=True, imgsz=640,
                         conf=0.25, iou=0.7, verbose=False)[0]
        masks = res.masks.data.cpu().numpy() > 0.5 if res.masks is not None else np.zeros((0, 0, 0))
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
        h, w = img.shape[:2]
        self.masks = masks
        out = []
        for i in range(len(boxes)):
            x1, y1, x2, y2 = [int(v) for v in boxes[i][:4]]
            area = (x2 - x1) * (y2 - y1)
            if area < 1500:
                continue
            m = masks[i] if i < masks.shape[0] and masks[i].shape[:2] == (h, w) else None
            if m is None:
                continue
            vals = self.sd[m]; vals = vals[(vals > 0.05) & (vals < 1.5)]
            if vals.size < 30:
                continue
            ys, xs = np.nonzero(m)
            u, v = float(xs.mean()), float(ys.mean())
            out.append((i, u, v, float(np.median(vals)), area))
        return out

    def pick(self):
        self.spin(3.0)
        frame = self.rgb.copy() if self.rgb is not None else None
        segs = self.segment(frame)
        out = frame.copy() if frame is not None else np.zeros((540, 960, 3), np.uint8)
        for (i, u, v, z, area) in segs:
            m = self.masks[i]
            ys, xs = np.nonzero(m)
            bx, by, bw, bh = int(xs.min()), int(ys.min()), int(xs.max()-xs.min()), int(ys.max()-ys.min())
            cv2.putText(out, "%d z%.2f" % (i, z), (int(u) - 10, int(v)), 0, 0.6, (0, 255, 0), 2)
            cv2.circle(out, (int(u), int(v)), 5, (0, 0, 255), -1)
            cv2.rectangle(out, (bx, by), (bx+bw, by+bh), (255, 0, 255), 1)
            px = frame[m] if frame is not None else np.zeros((0, 3), np.uint8)
            bgr = np.round(px.reshape(-1, 3).mean(axis=0)).astype(int) if px.size else (0, 0, 0)
            cv2.putText(out, "B%d G%d R%d" % (bgr[0], bgr[1], bgr[2]),
                        (bx, by + bh + 14), 0, 0.45, (255, 255, 0), 1)
            print("OBJ %2d uv=(%.3f,%.3f) z=%.3f area=%d bbox=(%d,%d,%d,%d) "
                  "BGR=(%d,%d,%d)" % (
                      i, u / out.shape[1], v / out.shape[0], z, area,
                      bx, by, bw, bh, bgr[0], bgr[1], bgr[2]))
        cv2.imwrite("/tmp/servo_pick.png", out)
        try:
            import os
            os.makedirs("/workspace/out", exist_ok=True)
            cv2.imwrite("/workspace/out/servo_pick.png", out)
            print("saved /tmp/servo_pick.png")
            print("saved /workspace/out/servo_pick.png  "
                  "(host: ~/project/rebot-stereo/out/servo_pick.png)")
        except Exception as e:
            print("saved /tmp/servo_pick.png (%s)" % e)
        print("hint: note the OBJ id of your target, then run:")
        print("      servo_node.py trackobj    <OBJ_ID> 600")
        print("      servo_node.py approach_obj <OBJ_ID> 0.10")
        print("      servo_node.py align_obj    <OBJ_ID> 0.05")
        print("      (bbox variants trackonly/approach_dist/align_dist also exist)")

    def wait_motors(self, timeout=5.0):
        t0 = time.time()
        while len(self.motor) < 6 and time.time() - t0 < timeout:
            self.spin(0.05)
        return len(self.motor)

    def health(self):
        if len(self.motor) < 6:
            print("motor status incomplete (%d/6) -> refuse to move" % len(self.motor))
            return False
        bad = {i: c for i, (c, _t) in self.motor.items() if c not in (0, 1)}
        if bad:
            print("MOTOR PROTECT status=%s -> refuse to move" % bad)
            return False
        hot = {i: round(t, 1) for i, (_c, t) in self.motor.items()
               if abs(t) > (20.0 if i <= 3 else 5.0)}
        if hot:
            print("HIGH TORQUE %s -> refuse to move" % hot)
            return False
        return True

    def in_limits(self, q):
        for i, (lo, hi) in enumerate(SAFE_LIMITS):
            if q[i] < lo - 1e-3 or q[i] > hi + 1e-3:
                return False, i
        return True, -1

    @staticmethod
    def _quat_from_R(R):
        tr = R[0, 0] + R[1, 1] + R[2, 2]
        if tr > 0.0:
            s = np.sqrt(tr + 1.0) * 2.0
            w = 0.25 * s
            x = (R[2, 1] - R[1, 2]) / s
            y = (R[0, 2] - R[2, 0]) / s
            z = (R[1, 0] - R[0, 1]) / s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s
        q = np.array([x, y, z, w], dtype=float)
        return q / max(1e-9, np.linalg.norm(q))

    def aim_quat(self, R, direction, max_ang=0.12):
        """Quaternion that turns the tool +x axis toward `direction`.

        Returns (quat, remaining_angle).  Only a small rotation is applied per
        call so MoveIt can plan it safely and the eye-in-hand camera stays
        usable.
        """
        a = R[:, 0] / max(1e-9, np.linalg.norm(R[:, 0]))
        b = np.asarray(direction, dtype=float)
        b = b / max(1e-9, np.linalg.norm(b))
        c = np.cross(a, b)
        s = float(np.linalg.norm(c))
        d = float(np.dot(a, b))
        ang = float(np.arctan2(s, d))
        if ang < 1e-3:
            return None, ang
        axis = c / s
        step = min(ang, max_ang)
        K = np.array([[0.0, -axis[2], axis[1]],
                      [axis[2], 0.0, -axis[0]],
                      [-axis[1], axis[0], 0.0]])
        Rd = np.eye(3) + np.sin(step) * K + (1.0 - np.cos(step)) * (K @ K)
        return self._quat_from_R(Rd @ R), ang

    def move_pose(self, pos, quat, dur=2.0):
        if not self.health():
            return False
        if self.q is not None:
            ok, j = self.in_limits(self.q)
            if not ok:
                print("current joint%d=%.3f outside safe limits -> stop" % (j + 1, self.q[j]))
                return False
        if not self.mg.wait_for_server(timeout_sec=2.0):
            print("move_group unavailable")
            return False
        if not self.etraj.wait_for_server(timeout_sec=2.0):
            print("execute_trajectory unavailable")
            return False

        goal = MoveGroup.Goal()
        req = goal.request
        req.group_name = "arm"
        req.num_planning_attempts = 3
        req.allowed_planning_time = 2.0
        req.max_velocity_scaling_factor = 0.3
        req.max_acceleration_scaling_factor = 0.25
        req.start_state.is_diff = True

        con = Constraints()
        pc = PositionConstraint()
        pc.header.frame_id = "base_link"
        pc.link_name = "end_link"
        bv = BoundingVolume()
        sp = SolidPrimitive()
        sp.type = SolidPrimitive.SPHERE
        sp.dimensions = [0.010]
        bv.primitives = [sp]
        pp = Pose()
        pp.position.x, pp.position.y, pp.position.z = [float(v) for v in pos]
        pp.orientation.w = 1.0
        bv.primitive_poses = [pp]
        pc.constraint_region = bv
        pc.weight = 1.0
        con.position_constraints = [pc]

        oc = OrientationConstraint()
        oc.header.frame_id = "base_link"
        oc.link_name = "end_link"
        oc.orientation.x = float(quat[0])
        oc.orientation.y = float(quat[1])
        oc.orientation.z = float(quat[2])
        oc.orientation.w = float(quat[3])
        oc.absolute_x_axis_tolerance = 0.20
        oc.absolute_y_axis_tolerance = 0.20
        oc.absolute_z_axis_tolerance = 0.20
        oc.weight = 1.0
        con.orientation_constraints = [oc]
        req.goal_constraints = [con]

        # plan-only + inspect only when some joint is close to a stop;
        # otherwise plan+execute in one shot (fewer stop-and-go pauses).
        precheck = False
        if self.q is not None:
            for i, (lo, hi) in enumerate(SAFE_LIMITS):
                if min(self.q[i] - lo, hi - self.q[i]) < 0.15:
                    precheck = True
                    break
        goal.planning_options.plan_only = precheck
        goal.planning_options.look_around = False

        h = self.mg.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, h, timeout_sec=10.0)
        gh = h.result()
        if gh is None or not gh.accepted:
            print("PLAN rejected")
            return False
        r = gh.get_result_async()
        rclpy.spin_until_future_complete(self, r, timeout_sec=20.0)
        rr = r.result()
        if rr is None:
            print("PLAN no result"); return False
        code = rr.result.error_code.val
        if code != 1:
            print("PLAN fail code=%d %s" % (code, rr.result.error_code.message[:40]))
            return False
        if not precheck:
            if self.q is not None:
                ok, j = self.in_limits(self.q)
                if not ok:
                    print("EXEC LEFT SAFE LIMITS joint%d=%.3f" % (j + 1, self.q[j]))
                    return False
            return True

        traj = rr.result.planned_trajectory
        pts = traj.joint_trajectory.points
        if not pts:
            print("PLAN empty trajectory"); return False
        names = list(traj.joint_trajectory.joint_names)
        qcur = self.q
        for pt in pts:
            for name, val in zip(names, pt.positions):
                if not name.startswith("joint"):
                    continue
                ji = int(name[5:]) - 1
                if 0 <= ji < 6:
                    lo, hi = SAFE_LIMITS[ji]
                    if val < lo - 1e-3 or val > hi + 1e-3:
                        print("PLAN violates joint%d limit (%.3f)" % (ji + 1, val))
                        return False
        # stall guard: do not drive a joint further into a stop it is already near
        if qcur is not None:
            for name, val in zip(names, pts[-1].positions):
                if not name.startswith("joint"):
                    continue
                ji = int(name[5:]) - 1
                if not (0 <= ji < 6):
                    continue
                lo, hi = SAFE_LIMITS[ji]
                near_hi = hi - val < 0.025 and val > qcur[ji] + 0.005
                near_lo = val - lo < 0.025 and val < qcur[ji] - 0.005
                if near_hi or near_lo:
                    print("STALL GUARD joint%d q=%.3f -> %.3f (limit %.3f..%.3f)" % (
                        ji + 1, qcur[ji], val, lo, hi))
                    return False

        eg = ExecuteTrajectory.Goal()
        eg.trajectory = traj
        eh = self.etraj.send_goal_async(eg)
        rclpy.spin_until_future_complete(self, eh, timeout_sec=10.0)
        gh2 = eh.result()
        if gh2 is None or not gh2.accepted:
            print("EXEC rejected"); return False
        er = gh2.get_result_async()
        rclpy.spin_until_future_complete(self, er, timeout_sec=30.0)
        eres = er.result()
        if eres is None:
            print("EXEC no result"); return False
        ecode = eres.result.error_code.val
        if ecode != 1:
            print("EXEC fail code=%d" % ecode)
            return False
        if self.q is not None:
            ok, j = self.in_limits(self.q)
            if not ok:
                print("EXEC LEFT SAFE LIMITS joint%d=%.3f" % (j + 1, self.q[j]))
                return False
        return True

    def gripper(self, pos, eff, dur=2.0):
        g = GripperCommand.Goal(); g.command.position = pos; g.command.max_effort = eff
        h = self.grip.send_goal_async(g)
        rclpy.spin_until_future_complete(self, h, timeout_sec=10)
        gh = h.result()
        if not gh.accepted:
            print("GRIP rejected"); return None
        r = gh.get_result_async()
        rclpy.spin_until_future_complete(self, r, timeout_sec=dur + 25)
        return r.result().result

    def track_only(self, bbox, z=0.36, seconds=300.0, init_frame=None):
        for _ in range(60):
            if self.K is not None and self.rgb is not None and self.right is not None:
                break
            self.spin(0.1)
        if self.K is None or self.rgb is None or self.right is None:
            print("missing camera data"); return False
        fx = self.K[0, 0]; cx = self.K[0, 2]; cy = self.K[1, 2]
        h, w = self.rgb.shape[:2]
        bbox = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
        # reject obviously wrong boxes instead of silently tracking background
        bad = (bbox[2] < 8 or bbox[3] < 8 or bbox[0] < 0 or bbox[1] < 0
               or bbox[0] + bbox[2] > w or bbox[1] + bbox[3] > h)
        if bad:
            print("BAD bbox %s for %dx%d image; run 'pick' and use a real "
                  "OBJ bbox" % (str(bbox), w, h))
            return False
        print("TRACKING bbox x=%d y=%d w=%d h=%d in %dx%d image"
              % (bbox[0], bbox[1], bbox[2], bbox[3], w, h))
        pr = cv2.TrackerNano_Params()
        pr.backbone = "/workspace/yolo/nanotrack/bb.onnx"
        pr.neckhead = "/workspace/yolo/nanotrack/head.onnx"
        init_frame = self.rgb if init_frame is None else init_frame
        tr = cv2.TrackerNano_create(pr)
        tr.init(init_frame, bbox)
        B = 0.05996
        d0 = fx * B / max(0.1, z)
        bbox_r = (int(bbox[0] - d0), int(bbox[1]), int(bbox[2]), int(bbox[3]))
        tr_r = cv2.TrackerNano_create(pr)
        tr_r.init(self.right, bbox_r)
        print("TRACK init L=%s R=%s" % (str(bbox), str(bbox_r)))
        t0 = time.time(); k = 0; last = time.time()
        while time.time() - t0 < seconds:
            self.spin(0.05)
            if self.rgb is None or self.right is None:
                continue
            ok, bbl = tr.update(self.rgb)
            okr, bbr = tr_r.update(self.right)
            if not ok:
                print("L lost -> re-init from last box")
                tr = cv2.TrackerNano_create(pr); tr.init(self.rgb, bbox)
                ok, bbl = tr.update(self.rgb)
            if not okr:
                print("R lost -> re-init from disparity")
                tr_r = cv2.TrackerNano_create(pr)
                tr_r.init(self.right, (int(bbl[0] - d0), int(bbl[1]), int(bbl[2]), int(bbl[3])))
                okr, bbr = tr_r.update(self.right)
            x, y, bw, bh = bbl
            xr, yr, wr, hr = bbr
            bbox = (int(x), int(y), int(bw), int(bh))
            try:
                self.track_pub.publish(String(data="1,%.1f,%.1f,%.1f,%.1f" % (x, y, bw, bh)))
                self.trackr_pub.publish(String(data="1,%.1f,%.1f,%.1f,%.1f" % (xr, yr, wr, hr)))
            except Exception:
                pass
            k += 1
            if time.time() - last > 2.0:
                last = time.time()
                print("track L=(%.0f,%.0f,%.0f,%.0f) R=(%.0f,%.0f,%.0f,%.0f)" % (x, y, bw, bh, xr, yr, wr, hr))
        try:
            self.track_pub.publish(String(data="0,0,0,0,0"))
            self.trackr_pub.publish(String(data="0,0,0,0,0"))
        except Exception:
            pass
        print("track_only finished")
        return True

    def bbox_of(self, obj_id):
        """Return the mask bbox (x,y,w,h) of a FastSAM OBJ id."""
        if self.model is None:
            self.segment()
        if not hasattr(self, "masks") or self.masks is None:
            return None
        if obj_id < 0 or obj_id >= self.masks.shape[0]:
            return None
        ys, xs = np.nonzero(self.masks[obj_id])
        if xs.size == 0:
            return None
        return (int(xs.min()), int(ys.min()),
                int(xs.max() - xs.min()), int(ys.max() - ys.min()))

    def resolve_obj(self, obj_id, spin=2.0):
        """Segment a frozen frame -> (bbox, frame, available_ids)."""
        self.spin(spin)
        frame = self.rgb.copy() if self.rgb is not None else None
        segs = self.segment(frame)
        ids = [s[0] for s in segs]
        if obj_id not in ids:
            return None, frame, ids
        return self.bbox_of(obj_id), frame, ids

    def _obj_bbox_or_fail(self, obj_id):
        bb, frame, ids = self.resolve_obj(obj_id)
        if bb is None:
            print("OBJ %d not found in this frame; available: %s" % (obj_id, ids))
            print("(run 'pick' and use the OBJ number of your target)")
            return None, None
        print("OBJ %d -> bbox %s" % (obj_id, bb))
        return bb, frame

    def track_obj(self, obj_id, seconds=300.0):
        """Segment, choose OBJ <id>, and track exactly that box."""
        bb, frame = self._obj_bbox_or_fail(obj_id)
        if bb is None:
            return False
        return self.track_only(bb, seconds=seconds, init_frame=frame)

    def grasp_here(self, advance=0.065, lift=0.05):
        """Final guarded grasp at the current aligned pose: advance along the
        tool axis so the object sits between the fingers, close with force and
        verify by gripper effort, then lift."""
        R, t, quat = self.end_pose()
        axis = R[:, 0] / max(1e-9, np.linalg.norm(R[:, 0]))
        tgt = t + axis * advance
        r = float(np.hypot(tgt[0], tgt[1]))
        print("ADVANCE %.3f m -> base %s r=%.2f" % (advance, np.round(tgt, 3).tolist(), r))
        if r > 0.56 or tgt[2] < 0.02:
            print("advance target outside safe volume -> abort"); return False
        if not self.move_pose(tgt, quat):
            print("advance move failed -> abort"); return False
        self.spin(0.3)
        c = self.gripper(0.0, 1.0)
        if c is None:
            print("no gripper feedback"); return False
        width = -16.545 * float(c.position) + 5.247
        print("CLOSE pos=%.3f width=%.1fmm effort=%.2f stalled=%s reached=%s" % (
            float(c.position), width, float(c.effort), bool(c.stalled), bool(c.reached_goal)))
        held = float(c.effort) > 0.25 or width > 8.0
        R, t, quat = self.end_pose()
        tgt2 = t + np.array([0.0, 0.0, lift])
        ok = self.move_pose(tgt2, quat)
        self.spin(0.4)
        print("LIFT ok=%s" % ok)
        print("GRASP %s (effort %.2f, width %.1fmm)" % (
            "HELD" if held else "MISSED", float(c.effort), width))
        return held

    def align_dist(self, bbox, stop_dist=0.05, tol=0.008, max_iter=30,
                   hold=120.0, init_frame=None):
        """Drive the object onto the gripper tool axis and `stop_dist` ahead of
        the fingertip.  Offset = v - axis*stop_dist, applied via MoveIt2."""
        for _ in range(60):
            if self.K is not None and self.rgb is not None and self.right is not None:
                break
            self.spin(0.1)
        if self.K is None or self.rgb is None or self.right is None:
            print("missing camera data"); return False
        fx, cx, cy = self.K[0, 0], self.K[0, 2], self.K[1, 2]
        bbox = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
        pr = cv2.TrackerNano_Params()
        pr.backbone = "/workspace/yolo/nanotrack/bb.onnx"
        pr.neckhead = "/workspace/yolo/nanotrack/head.onnx"
        init_frame = self.rgb if init_frame is None else init_frame
        tr = cv2.TrackerNano_create(pr); tr.init(init_frame, bbox)
        B = 0.05996
        d0 = fx * B / 0.20
        tr_r = cv2.TrackerNano_create(pr)
        tr_r.init(self.right, (int(bbox[0] - d0), int(bbox[1]), int(bbox[2]), int(bbox[3])))
        print("ALIGN init bbox=%s target %.2fm on axis" % (str(bbox), stop_dist))
        zs = []
        fails = 0
        reached = False
        for it in range(max_iter):
            self.spin(0.05)
            ok, bbl = tr.update(self.rgb)
            okr, bbr = tr_r.update(self.right)
            x, y, bw, bh = bbl
            xr, yr, wr, hr = bbr
            try:
                self.track_pub.publish(String(data="1,%.1f,%.1f,%.1f,%.1f" % (x, y, bw, bh)))
                self.trackr_pub.publish(String(data="1,%.1f,%.1f,%.1f,%.1f" % (xr, yr, wr, hr)))
            except Exception:
                pass
            if not ok:
                print("it%d L track lost" % it); break
            u, v = x + bw / 2.0, y + bh / 2.0
            dx = u - (xr + wr / 2.0)
            dy = v - (yr + hr / 2.0)
            consistent = okr and abs(dy) < 0.4 * max(bh, 1) and abs(bw - wr) < 0.5 * max(bw, wr)
            if consistent and dx > 2:
                z = fx * B / dx
            else:
                x0, y0 = max(0, int(x)), max(0, int(y))
                win = self.sd[y0:y0 + int(bh) + 1, x0:x0 + int(bw) + 1]
                vals = win[(win > 0.05) & (win < 1.5)]
                if vals.size < 20:
                    print("it%d no depth" % it); continue
                z = float(np.median(vals))
            zs.append(z)
            if len(zs) > 3: zs.pop(0)
            z = float(np.median(zs))
            Pcam = np.array([(u - cx) / fx * z, (v - cy) / self.K[1, 1] * z, z])
            R, t, quat = self.end_pose()
            Pbase = R @ (R_EC @ Pcam + T_EC) + t
            axis = R[:, 0] / max(1e-9, np.linalg.norm(R[:, 0]))
            Pgrip = t + axis * L_TIP
            target_pt = Pgrip + axis * stop_dist
            delta = Pbase - target_pt
            dnorm = float(np.linalg.norm(delta))
            vv = Pbase - Pgrip
            axial = float(np.dot(vv, axis))
            lat = float(np.linalg.norm(vv - axial * axis))
            print("it%02d err=%.3f axial=%.3f lat=%.3f u=%.0f v=%.0f z=%.3f" % (
                it, dnorm, axial, lat, u, v, z))
            if dnorm <= tol:
                print("ALIGNED at %.3f m on axis (err %.3f) -> STOP" % (axial, dnorm))
                reached = True
                break
            qd, ang = self.aim_quat(R, vv)
            quat_cmd = quat if qd is None else qd
            step = min(dnorm, 0.03 if dnorm > 0.06 else (0.012 if dnorm > 0.02 else 0.006))
            tgt = t + delta / dnorm * step
            r = float(np.hypot(tgt[0], tgt[1]))
            if r > 0.56 or r < 0.10 or tgt[2] < 0.03 or tgt[2] > 0.60:
                print("UNREACHABLE target base=%s r=%.2f -> stop" % (np.round(tgt, 3).tolist(), r))
                break
            if not self.move_pose(tgt, quat_cmd):
                fails += 1
                print("   move fail (%d)" % fails)
                if fails >= 3:
                    print("too many failures -> stop"); break
            else:
                fails = 0
        print("ALIGN done reached=%s" % reached)
        if reached:
            t0 = time.time()
            while time.time() - t0 < hold:
                self.spin(0.05)
                ok, bbl = tr.update(self.rgb)
                okr, bbr = tr_r.update(self.right)
                x, y, bw, bh = bbl
                xr, yr, wr, hr = bbr
                try:
                    self.track_pub.publish(String(data="1,%.1f,%.1f,%.1f,%.1f" % (x, y, bw, bh)))
                    self.trackr_pub.publish(String(data="1,%.1f,%.1f,%.1f,%.1f" % (xr, yr, wr, hr)))
                except Exception:
                    pass
            print("hold finished (no motion)")
        return reached

    def approach_dist(self, bbox, stop_dist=0.10, max_iter=40, hold=90.0,
                      init_frame=None):
        """Move straight along the gripper-axis-origin -> object line until the
        fingertip is `stop_dist` from the object.  No absolute IK target: each
        step is an offset from the current pose, turned into a MoveIt2 target."""
        for _ in range(60):
            if self.K is not None and self.rgb is not None and self.right is not None:
                break
            self.spin(0.1)
        if self.K is None or self.rgb is None or self.right is None:
            print("missing camera data"); return False
        fx, cx, cy = self.K[0, 0], self.K[0, 2], self.K[1, 2]
        bbox = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
        pr = cv2.TrackerNano_Params()
        pr.backbone = "/workspace/yolo/nanotrack/bb.onnx"
        pr.neckhead = "/workspace/yolo/nanotrack/head.onnx"
        init_frame = self.rgb if init_frame is None else init_frame
        tr = cv2.TrackerNano_create(pr); tr.init(init_frame, bbox)
        B = 0.05996
        d0 = fx * B / 0.36
        tr_r = cv2.TrackerNano_create(pr)
        tr_r.init(self.right, (int(bbox[0] - d0), int(bbox[1]), int(bbox[2]), int(bbox[3])))
        print("APPROACH init bbox=%s stop=%.2fm" % (str(bbox), stop_dist))
        zs = []
        fails = 0
        reached = False
        for it in range(max_iter):
            self.spin(0.05)
            ok, bbl = tr.update(self.rgb)
            okr, bbr = tr_r.update(self.right)
            x, y, bw, bh = bbl
            xr, yr, wr, hr = bbr
            try:
                self.track_pub.publish(String(data="1,%.1f,%.1f,%.1f,%.1f" % (x, y, bw, bh)))
                self.trackr_pub.publish(String(data="1,%.1f,%.1f,%.1f,%.1f" % (xr, yr, wr, hr)))
            except Exception:
                pass
            if not ok:
                print("it%d L track lost" % it); break
            u, v = x + bw / 2.0, y + bh / 2.0
            dx = u - (xr + wr / 2.0)
            dy = v - (yr + hr / 2.0)
            consistent = okr and abs(dy) < 0.4 * max(bh, 1) and abs(bw - wr) < 0.5 * max(bw, wr)
            if consistent and dx > 2:
                z = fx * B / dx
            else:
                x0, y0 = max(0, int(x)), max(0, int(y))
                win = self.sd[y0:y0 + int(bh) + 1, x0:x0 + int(bw) + 1]
                vals = win[(win > 0.05) & (win < 1.5)]
                if vals.size < 20:
                    print("it%d no depth" % it); continue
                z = float(np.median(vals))
            zs.append(z)
            if len(zs) > 3: zs.pop(0)
            z = float(np.median(zs))
            Pcam = np.array([(u - cx) / fx * z, (v - cy) / self.K[1, 1] * z, z])
            R, t, quat = self.end_pose()
            Pbase = R @ (R_EC @ Pcam + T_EC) + t
            axis = R[:, 0] / max(1e-9, np.linalg.norm(R[:, 0]))
            Pgrip = t + axis * L_TIP
            vec = Pbase - Pgrip
            dist = float(np.linalg.norm(vec))
            lat = float(np.linalg.norm(vec - np.dot(vec, axis) * axis))
            # aim the tool axis at the object; without this the gripper only
            # gets *close* to the object and the object ends up beside it.
            qd, ang = self.aim_quat(R, vec)
            quat_cmd = quat if qd is None else qd
            print("it%02d dist=%.3f lat=%.3f aim=%.0fdeg u=%.0f v=%.0f z=%.3f dx=%.0f" % (
                it, dist, lat, np.degrees(ang), u, v, z, dx))
            if dist <= stop_dist and lat <= 0.025:
                print("REACHED %.3f m, lateral %.3f m -> STOP" % (dist, lat))
                reached = True
                break
            if dist <= stop_dist:
                tgt = t                       # rotate in place to reduce lateral
            else:
                step = min(dist - stop_dist, 0.04 if dist > 0.20 else 0.02)
                tgt = t + vec / dist * step
            r = float(np.hypot(tgt[0], tgt[1]))
            if r > 0.56 or r < 0.10 or tgt[2] < 0.05 or tgt[2] > 0.60:
                print("UNREACHABLE target base=%s r=%.2f -> stop" % (np.round(tgt, 3).tolist(), r))
                break
            if not self.move_pose(tgt, quat_cmd):
                fails += 1
                print("   move fail (%d)" % fails)
                if fails >= 3:
                    print("too many failures -> stop"); break
            else:
                fails = 0
        print("APPROACH done reached=%s" % reached)
        if reached:
            t0 = time.time()
            while time.time() - t0 < hold:
                self.spin(0.05)
                ok, bbl = tr.update(self.rgb)
                okr, bbr = tr_r.update(self.right)
                x, y, bw, bh = bbl
                xr, yr, wr, hr = bbr
                try:
                    self.track_pub.publish(String(data="1,%.1f,%.1f,%.1f,%.1f" % (x, y, bw, bh)))
                    self.trackr_pub.publish(String(data="1,%.1f,%.1f,%.1f,%.1f" % (xr, yr, wr, hr)))
                except Exception:
                    pass
            print("hold finished (no motion)")
        return reached

    def servo(self, u_n, v_n, zoff=0.02, zdes=0.16, max_iter=60, final=True, bbox=None):
        for _ in range(40):
            if self.K is not None and self.rgb is not None and self.sd is not None and self.right is not None:
                break
            self.spin(0.1)
        if self.K is None:
            print("no camera info"); return False
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        h, w = self.rgb.shape[:2]
        if bbox is not None:
            bbox = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
            i = -1
            u = bbox[0] + bbox[2] / 2.0
            v = bbox[1] + bbox[3] / 2.0
            z = 0.36
        else:
            segs = self.segment()
            if not segs:
                print("no object at init"); return False
            pu, pv = u_n * w, v_n * h
            contain = []
            for sc in segs:
                mm = self.masks[sc[0]]
                if 0 <= int(pv) < mm.shape[0] and 0 <= int(pu) < mm.shape[1] and mm[int(pv), int(pu)]:
                    contain.append(sc)
            if contain:
                i, u, v, z, area = min(contain, key=lambda s: s[4])
            else:
                i, u, v, z, area = min(segs, key=lambda s: (s[1]-pu)**2 + (s[2]-pv)**2)
            mm = self.masks[i]
            ys, xs = np.nonzero(mm)
            bbox = (int(xs.min()), int(ys.min()), int(xs.max()-xs.min()), int(ys.max()-ys.min()))
        print("init bbox %s z=%.3f" % (str(bbox), z))
        pr = cv2.TrackerNano_Params()
        pr.backbone = "/workspace/yolo/nanotrack/bb.onnx"
        pr.neckhead = "/workspace/yolo/nanotrack/head.onnx"
        tr = cv2.TrackerNano_create(pr)
        tr.init(self.rgb, bbox)
        B = 0.05996
        d0 = fx * B / max(0.1, z)
        bbox_r = (int(bbox[0]-d0), int(bbox[1]), int(bbox[2]), int(bbox[3]))
        tr_r = cv2.TrackerNano_create(pr)
        tr_r.init(self.right, bbox_r)
        print("init right bbox", bbox_r)
        Pcam = None
        fails = 0
        for it in range(max_iter):
            self.spin(0.3)
            ok, bbl = tr.update(self.rgb)
            okr, bbr = tr_r.update(self.right)
            x, y, bw, bh = bbl
            xr, yr, wr, hr = bbr
            try:
                self.track_pub.publish(String(data="1,%.1f,%.1f,%.1f,%.1f" % (x, y, bw, bh)))
                self.trackr_pub.publish(String(data="1,%.1f,%.1f,%.1f,%.1f" % (xr, yr, wr, hr)))
            except Exception:
                pass
            if not ok or not okr:
                print("it%d track lost L=%s R=%s" % (it, ok, okr)); break
            u, v = x + bw / 2.0, y + bh / 2.0
            dx = u - (xr + wr / 2.0)
            dy = v - (yr + hr / 2.0)
            consistent = (abs(dy) < 0.4 * max(bh, 1)) and (abs(bw - wr) < 0.5 * max(bw, wr))
            if not consistent:
                print("it%d L/R mismatch dy=%.0f wL=%.0f wR=%.0f" % (it, dy, bw, wr))
            if consistent and dx > 2:
                z = fx * B / dx
            else:
                x0, y0 = max(0, int(x)), max(0, int(y))
                win = self.sd[y0:y0 + int(bh) + 1, x0:x0 + int(bw) + 1]
                vals = win[(win > 0.05) & (win < 1.5)]
                if vals.size < 20:
                    print("it%d no depth" % it); continue
                z = float(np.median(vals))
            Pcam = np.array([(u-cx)/fx*z, (v-cy)/fy*z, z])
            ex, ey, ez = Pcam[0], Pcam[1], z - zdes
            print("it%02d u=%.0f v=%.0f z=%.3f ex=%.0f ey=%.0f ez=%.0f mm" % (
                it, u, v, z, ex*1000, ey*1000, ez*1000))
            if abs(ex) < 0.008 and abs(ey) < 0.008 and abs(ez) < 0.02:
                print("CENTRED"); break
            R, t, quat = self.end_pose()
            d = (R @ R_EC) @ np.array([ex, ey, ez])
            n = np.linalg.norm(d)
            if n < 0.004:
                continue
            # larger steps when far (fewer stop-and-go pauses), fine steps near
            step = 0.045 if n > 0.08 else (0.025 if n > 0.03 else 0.012)
            if n > step:
                d *= step / n
            tgt = t + d
            r = float(np.hypot(tgt[0], tgt[1]))
            if r > 0.56 or r < 0.10 or tgt[2] < 0.05 or tgt[2] > 0.60:
                print("UNREACHABLE target base=%s r=%.2f -> stop" % (np.round(tgt,3).tolist(), r))
                return False
            ok = self.move_pose(t + d, quat, 2.0)
            if not ok:
                fails += 1
                print("   move fail (%d)" % fails)
                if fails >= 6:
                    print("too many IK failures -> stop (unreachable)")
                    return False
            else:
                fails = 0
        if not final:
            return True
        if Pcam is None:
            return False
        Pend = R_EC @ Pcam + T_EC
        err = Pend - np.array([L_TIP - zoff, 0.0, 0.0])
        R, t, quat = self.end_pose()
        d = R @ err
        print("FINAL move_mm=%s" % np.round(d*1000,1).tolist())
        ok = self.move_pose(t + d, quat, 4.0)
        self.spin(0.5)
        print("final ok=%s" % ok)
        return ok

    def grasp(self):
        c = self.gripper(0.0, 1.0)
        pos = None if c is None else c.position
        eff = None if c is None else c.effort
        R, t, quat = self.end_pose()
        self.move_pose(t + np.array([0.0, 0.0, 0.07]), quat, 4.0)
        self.spin(0.6)
        if pos is None:
            print("no gripper feedback"); return
        width = -16.545 * pos + 5.247
        print("CLOSE pos=%.3f width=%.1fmm effort=%.3f -> %s" % (
            pos, width, eff, "HELD" if pos < -0.8 else "MISSED"))


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "pick"
    if mode in ("-h", "--help", "help"):
        print(__doc__)
        return
    rclpy.init()
    s = Servo()
    s.spin(1.0)
    s.move.wait_for_server(5.0)
    s.grip.wait_for_server(5.0)
    s.wait_motors(6.0)
    if mode == "status":
        for i in sorted(s.motor):
            print("joint%d status=%d torque=%.2f" % (i, s.motor[i][0], s.motor[i][1]))
        print("safe:", s.health())
    elif mode == "pick":
        s.pick()
    elif mode == "servo":
        u = float(sys.argv[2]); v = float(sys.argv[3])
        zoff = float(sys.argv[4]) if len(sys.argv) > 4 else 0.02
        if s.servo(u, v, zoff):
            s.grasp()
        else:
            print("servo did not converge")
    elif mode == "grasp_now":
        if not s.health():
            print("motion refused: motors not healthy")
            s.destroy_node(); rclpy.shutdown(); return
        adv = float(sys.argv[2]) if len(sys.argv) > 2 else 0.065
        lf = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
        s.grasp_here(adv, lf)
    elif mode == "align_dist":
        if not s.health():
            print("motion refused: motors not healthy")
            s.destroy_node(); rclpy.shutdown(); return
        bb = [float(v) for v in sys.argv[2:6]]
        sd = float(sys.argv[6]) if len(sys.argv) > 6 else 0.05
        s.align_dist(bb, stop_dist=sd, hold=25.0)
    elif mode == "align_obj":
        if not s.health():
            print("motion refused: motors not healthy")
            s.destroy_node(); rclpy.shutdown(); return
        oid = int(sys.argv[2])
        sd = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
        bb, frame = s._obj_bbox_or_fail(oid)
        if bb is None:
            s.destroy_node(); rclpy.shutdown(); return
        s.align_dist(bb, stop_dist=sd, hold=25.0, init_frame=frame)
    elif mode == "approach_dist":
        if not s.health():
            print("mutations refused: motors not healthy")
            s.destroy_node(); rclpy.shutdown(); return
        bb = [float(v) for v in sys.argv[2:6]]
        sd = float(sys.argv[6]) if len(sys.argv) > 6 else 0.10
        s.approach_dist(bb, stop_dist=sd)
    elif mode == "approach_obj":
        if not s.health():
            print("motion refused: motors not healthy")
            s.destroy_node(); rclpy.shutdown(); return
        oid = int(sys.argv[2])
        sd = float(sys.argv[3]) if len(sys.argv) > 3 else 0.10
        bb, frame = s._obj_bbox_or_fail(oid)
        if bb is None:
            s.destroy_node(); rclpy.shutdown(); return
        s.approach_dist(bb, stop_dist=sd, init_frame=frame)
    elif mode == "trackonly":
        bb = [float(v) for v in sys.argv[2:6]]
        secs = float(sys.argv[6]) if len(sys.argv) > 6 else 300.0
        s.track_only(bb, z=0.36, seconds=secs)
    elif mode == "trackobj":
        oid = int(sys.argv[2])
        secs = float(sys.argv[3]) if len(sys.argv) > 3 else 300.0
        s.track_obj(oid, seconds=secs)
    elif mode == "track":
        if not s.health():
            print("refusing to servo: motors not healthy")
            s.destroy_node(); rclpy.shutdown(); return
        bb = [float(v) for v in sys.argv[2:6]]
        zdes = float(sys.argv[6]) if len(sys.argv) > 6 else 0.22
        s.servo(0.5, 0.5, zdes=zdes, max_iter=50, final=False, bbox=bb)
    elif mode == "approach":
        if not s.health():
            print("refusing to servo: motors not healthy")
            s.destroy_node(); rclpy.shutdown(); return
        u = float(sys.argv[2]); v = float(sys.argv[3])
        zdes = float(sys.argv[4]) if len(sys.argv) > 4 else 0.22
        s.servo(u, v, zdes=zdes, max_iter=50, final=False)
    s.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
