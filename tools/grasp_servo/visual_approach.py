"""Shared stereo NanoTrack approach and alignment loops."""
from itertools import count
from pathlib import Path
import time

import cv2
import numpy as np
from std_msgs.msg import String

# calibrated end -> camera_optical (t_end_cam.yaml)
R_EC = np.array([[0.010244, -0.585520, 0.810593],
                 [-0.999491, -0.030496, -0.009398],
                 [0.030223, -0.810084, -0.585534]])
T_EC = np.array([-0.098817, 0.036413, 0.099021])
L_TIP = 0.0356

class StereoApproach:
    nanotrack_dir = Path(__file__).resolve().parents[2] / "yolo" / "nanotrack"
    baseline = 0.05996
    camera_rotation = R_EC
    camera_translation = T_EC
    tip_offset = L_TIP
    min_stereo_depth = None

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

    def _update_stereo_track(self, left, right, params, verify, *, images=None):
        left_image, right_image = (self.rgb, self.right) if images is None else images
        ok, left_box = left.update(left_image)
        right_ok, right_box = right.update(right_image)
        if verify is not None:
            left_box, right_box, frame = verify(left_box if ok else None, right_box if right_ok else None)
            if frame is not None:
                left = cv2.TrackerNano_create(params)
                right = cv2.TrackerNano_create(params)
                left.init(frame.rgb, frame.bbox)
                right.init(frame.right, right_box)
            ok = right_ok = True
        return left, right, ok, left_box, right_ok, right_box

    def align_dist(self, bbox, stop_dist=0.05, tol=0.008, max_iter=30,
                   hold=120.0, init_frame=None, right_bbox=None, init_right_frame=None, verify_target=None):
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
        pr.backbone = str(self.nanotrack_dir / "bb.onnx")
        pr.neckhead = str(self.nanotrack_dir / "head.onnx")
        init_frame = self.rgb if init_frame is None else init_frame
        tr = cv2.TrackerNano_create(pr); tr.init(init_frame, bbox)
        B = self.baseline
        d0 = fx * B / 0.20
        tr_r = cv2.TrackerNano_create(pr)
        if right_bbox is None:
            right_bbox = (int(bbox[0] - d0), bbox[1], bbox[2], bbox[3])
        tr_r.init(self.right if init_right_frame is None else init_right_frame, right_bbox)
        print("ALIGN init bbox=%s target %.2fm on axis" % (str(bbox), stop_dist))
        zs = []
        fails = 0
        reached = False
        for it in range(max_iter):
            self.spin(0.05)
            tr, tr_r, ok, bbl, okr, bbr = self._update_stereo_track(tr, tr_r, pr, verify_target)
            x, y, bw, bh = bbl
            xr, yr, wr, hr = bbr
            try:
                self.track_pub.publish(String(data="1,%.1f,%.1f,%.1f,%.1f" % (x, y, bw, bh)))
                self.trackr_pub.publish(String(data="1,%.1f,%.1f,%.1f,%.1f" % (xr, yr, wr, hr)))
            except Exception:
                pass
            if not ok:
                print("it%d L track lost" % it); break
            self.last_track_box = tuple(map(int, bbl))
            u, v = x + bw / 2.0, y + bh / 2.0
            dx = u - (xr + wr / 2.0)
            dy = v - (yr + hr / 2.0)
            consistent = okr and abs(dy) < 0.4 * max(bh, 1) and abs(bw - wr) < 0.5 * max(bw, wr)
            if consistent and dx > 2:
                z = fx * B / dx
                if self.min_stereo_depth is not None and z < self.min_stereo_depth:
                    print(f"it{it} target optical depth {z * 1000:.0f} mm is below the stereo limit")
                    break
            else:
                x0, y0 = max(0, int(x)), max(0, int(y))
                win = self.sd[y0:y0 + int(bh) + 1, x0:x0 + int(bw) + 1]
                lower = self.min_stereo_depth if self.min_stereo_depth is not None else 0.05
                vals = win[(win >= lower) & (win < 1.5)]
                if vals.size < 20:
                    print("it%d no depth" % it); continue
                z = float(np.median(vals))
            if verify_target is None:
                zs.append(z)
                if len(zs) > 3: zs.pop(0)
                z = float(np.median(zs))
            Pcam = np.array([(u - cx) / fx * z, (v - cy) / self.K[1, 1] * z, z])
            R, t, quat = self.end_pose()
            Pbase = R @ (self.camera_rotation @ Pcam + self.camera_translation) + t
            axis = R[:, 0] / max(1e-9, np.linalg.norm(R[:, 0]))
            Pgrip = t + axis * self.tip_offset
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
            if r > 0.56 or r < 0.10 or tgt[2] < 0.015 or tgt[2] > 0.60:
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
                      init_frame=None, right_bbox=None, init_right_frame=None, verify_target=None,
                      depth_step=None, track_in_motion=False):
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
        pr.backbone = str(self.nanotrack_dir / "bb.onnx")
        pr.neckhead = str(self.nanotrack_dir / "head.onnx")
        init_frame = self.rgb if init_frame is None else init_frame
        tr = cv2.TrackerNano_create(pr); tr.init(init_frame, bbox)
        B = self.baseline
        d0 = fx * B / 0.36
        tr_r = cv2.TrackerNano_create(pr)
        if right_bbox is None:
            right_bbox = (int(bbox[0] - d0), bbox[1], bbox[2], bbox[3])
        tr_r.init(self.right if init_right_frame is None else init_right_frame, right_bbox)
        if depth_step is None:
            print("APPROACH init bbox=%s stop=%.2fm" % (str(bbox), stop_dist))
        else:
            print(f"APPROACH init bbox={bbox} with optical-depth feedback")
        zs = []
        fails = 0
        reached = False
        tracked_frame = None
        tracked_boxes = None

        def update_while_moving():
            nonlocal tracked_frame, tracked_boxes
            if self.rgb_pair is None:
                return None
            stamp, left_image, right_image, _ = self.rgb_pair
            if tracked_frame is not None and stamp <= tracked_frame:
                return False
            _, _, ok, left_box, okr, right_box = self._update_stereo_track(
                tr, tr_r, pr, None, images=(left_image, right_image))
            tracked_frame = stamp
            tracked_boxes = (left_box if ok else None, right_box if okr else None)
            return tracked_boxes if ok and okr else None

        for it in (count() if max_iter is None else range(max_iter)):
            if track_in_motion and tracked_boxes is not None and tracked_frame == self.last_frame_stamp:
                bbl, bbr = tracked_boxes
                ok, okr = bbl is not None, bbr is not None
                if verify_target is not None:
                    bbl, bbr, frame = verify_target(bbl, bbr)
                    if frame is not None:
                        tr = cv2.TrackerNano_create(pr)
                        tr_r = cv2.TrackerNano_create(pr)
                        tr.init(frame.rgb, frame.bbox)
                        tr_r.init(frame.right, bbr)
                    ok = okr = True
            else:
                if not track_in_motion:
                    self.spin(0.05)
                tr, tr_r, ok, bbl, okr, bbr = self._update_stereo_track(tr, tr_r, pr, verify_target)
            tracked_boxes = None
            tracked_frame = self.last_frame_stamp if track_in_motion else None
            if depth_step is not None and (not ok or not okr):
                raise RuntimeError("coarse approach requires consistent binocular tracking")
            x, y, bw, bh = bbl
            xr, yr, wr, hr = bbr
            try:
                self.track_pub.publish(String(data="1,%.1f,%.1f,%.1f,%.1f" % (x, y, bw, bh)))
                self.trackr_pub.publish(String(data="1,%.1f,%.1f,%.1f,%.1f" % (xr, yr, wr, hr)))
            except Exception:
                pass
            if not ok:
                print("it%d L track lost" % it); break
            self.last_track_box = tuple(map(int, bbl))
            u, v = x + bw / 2.0, y + bh / 2.0
            dx = u - (xr + wr / 2.0)
            dy = v - (yr + hr / 2.0)
            consistent = okr and abs(dy) < 0.4 * max(bh, 1) and abs(bw - wr) < 0.5 * max(bw, wr)
            if depth_step is not None and (not consistent or dx <= 2):
                raise RuntimeError("coarse approach requires consistent binocular tracking")
            if consistent and dx > 2:
                z = fx * B / dx
                if self.min_stereo_depth is not None and z < self.min_stereo_depth:
                    print(f"it{it} target optical depth {z * 1000:.0f} mm is below the stereo limit")
                    break
            else:
                x0, y0 = max(0, int(x)), max(0, int(y))
                win = self.sd[y0:y0 + int(bh) + 1, x0:x0 + int(bw) + 1]
                lower = self.min_stereo_depth if self.min_stereo_depth is not None else 0.05
                vals = win[(win >= lower) & (win < 1.5)]
                if vals.size < 20:
                    print("it%d no depth" % it); continue
                z = float(np.median(vals))
            if verify_target is None:
                zs.append(z)
                if len(zs) > 3: zs.pop(0)
                z = float(np.median(zs))
            if depth_step is not None:
                if (depth_step(z, bbl, bbr, update_while_moving) if track_in_motion
                        else depth_step(z, bbl, bbr)):
                    return True
                continue
            Pcam = np.array([(u - cx) / fx * z, (v - cy) / self.K[1, 1] * z, z])
            R, t, quat = self.end_pose()
            Pbase = R @ (self.camera_rotation @ Pcam + self.camera_translation) + t
            axis = R[:, 0] / max(1e-9, np.linalg.norm(R[:, 0]))
            Pgrip = t + axis * self.tip_offset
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
            if r > 0.56 or r < 0.10 or tgt[2] < 0.015 or tgt[2] > 0.60:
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
