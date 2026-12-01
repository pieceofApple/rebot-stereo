# -*- coding: utf-8 -*-
"""实时三维点云建模（双目 3840x1080）

用视差图反投影得到毫米级点云，内置软件渲染器（无需 Open3D）：
  - 鼠标左键拖动：旋转视角
  - 滚轮：缩放
  - r：重置视角      space：冻结/恢复点云更新
  - f：原始/滤波视差  t：时域平滑  z：切换测距范围
  - s：保存 .ply 点云 + 当前视角截图
  - q / ESC：退出

坐标：左目相机坐标系，X 右、Y 下、Z 前，单位 mm。

无界面自检（用一张 3840x1080 帧渲染并保存点云）：
  python pointcloud_3d.py --image frame.jpg
"""
import os
import sys
import time

import cv2
import numpy as np

import camera_config as cc
import stereo_fusion as sf
import cloud_utils as cu

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "output")
os.makedirs(OUT, exist_ok=True)

DEPTH_MIN, DEPTH_MAX = 200.0, 6000.0
STEP = 1                     # 每 STEP x STEP 像素取一个点
VIEW_W, VIEW_H = 960, 720


class Pipeline:
    """采集尺寸无关的深度处理管线。"""

    def __init__(self, work_w, work_h=None):
        self.work_w = work_w
        self.rect = cc.build_rectification(work_w, work_h)
        self.work_h = self.rect["size"][1]
        self.f = self.rect["focal_px"]
        self.b = cc.BASELINE_MM
        self.q = self.rect["Q"]
        self.roi = self.rect["overlap_roi"]
        self.voxel_mm = float(os.environ.get("CLOUD_VOXEL_MM", "2.0"))
        self.fly_rel = float(os.environ.get("CLOUD_FLY_REL", "0.01"))
        self.map1l, self.map2l = self.rect["left_map1"], self.rect["left_map2"]
        self.map1r, self.map2r = self.rect["right_map1"], self.rect["right_map2"]

        bs, uniq = 7, 8
        nd = max(16, min(256, cc.disparities_for_min_depth(self.f, 180.0)))
        self.nd = nd
        self.matcher = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=nd, blockSize=bs,
            P1=8 * 3 * bs * bs, P2=64 * 3 * bs * bs,
            disp12MaxDiff=1, preFilterCap=63, uniquenessRatio=uniq,
            speckleWindowSize=200, speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        try:
            self.right_matcher = cv2.ximgproc.createRightMatcher(self.matcher)
        except AttributeError:
            self.right_matcher = cv2.StereoSGBM_create(
                minDisparity=-(nd - 1), numDisparities=nd, blockSize=bs,
                P1=8 * 3 * bs * bs, P2=64 * 3 * bs * bs,
                disp12MaxDiff=1, preFilterCap=63, uniquenessRatio=uniq,
                speckleWindowSize=200, speckleRange=2,
                mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
            )

    def lr_mask(self, dL, dR, thr=2.0):
        h, w = dL.shape
        d = dL.astype(np.float32) / 16.0
        xs = np.tile(np.arange(w, dtype=np.float32), (h, 1)) - d
        ys = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w))
        wr = cv2.remap(dR.astype(np.float32), xs, ys, cv2.INTER_NEAREST,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return (dL > 0) & (wr < 0) & (np.abs(d + wr / 16.0) < thr)

    def process(self, frame_l, frame_r, filtered=True):
        """输入左右目 BGR 图，返回（视差 px, 校正后的左目彩图）。"""
        small_l = cv2.resize(frame_l, (self.work_w, self.work_h),
                             interpolation=cv2.INTER_AREA)
        small_r = cv2.resize(frame_r, (self.work_w, self.work_h),
                             interpolation=cv2.INTER_AREA)
        color_l = cv2.remap(small_l, self.map1l, self.map2l, cv2.INTER_LINEAR)
        gray_l = cv2.cvtColor(small_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(small_r, cv2.COLOR_BGR2GRAY)
        rect_l = cv2.remap(gray_l, self.map1l, self.map2l, cv2.INTER_LINEAR)
        rect_r = cv2.remap(gray_r, self.map1r, self.map2r, cv2.INTER_LINEAR)

        dL = self.matcher.compute(rect_l, rect_r)
        if filtered:
            dR = self.right_matcher.compute(rect_r, rect_l)
            ok = self.lr_mask(dL, dR, 2.0)
            f = dL.copy()
            f[~ok] = 0
            cv2.filterSpeckles(f, 0, 100, 2)
            f = cv2.medianBlur(f, 5)
            f[~ok] = 0
            disp = f.astype(np.float32) / 16.0
        else:
            disp = dL.astype(np.float32) / 16.0
        return disp, color_l

    def to_cloud(self, disp_px, color_l, step=STEP, zmax=None):
        """视差 -> 点云（mm）+ 颜色。"""
        pts = cv2.reprojectImageTo3D(disp_px, self.q, handleMissingValues=True)
        pts = np.nan_to_num(pts, nan=0.0, posinf=0.0, neginf=0.0)
        Z = pts[..., 2]
        valid = ((disp_px > 0) & sf.roi_mask(disp_px.shape, self.roi)
                 & (Z > DEPTH_MIN) & (Z < DEPTH_MAX))
        valid &= cu.remove_flying_pixels(disp_px, Z, rel=self.fly_rel,
                                         abs_mm=3.0, ksize=5)
        if zmax is not None:
            valid &= Z < zmax
        p3 = pts[::step, ::step][valid[::step, ::step]]
        c3 = color_l[::step, ::step][valid[::step, ::step]].reshape(-1, 3)
        p3, c3 = cu.voxel_downsample(p3, c3, self.voxel_mm)
        return p3.astype(np.float32), c3


class Orbit:
    """简易轨道相机：绕点云中心旋转，透视投影。"""

    def __init__(self):
        self.yaw = 0.30
        self.pitch = 0.15
        self.zoom = 1.0
        self.center = None
        self.radius = 1500.0

    def reset(self):
        self.yaw = 0.30
        self.pitch = 0.15
        self.zoom = 1.0

    def set_cloud(self, pts):
        if pts.size == 0:
            return
        lo = np.percentile(pts, 2, axis=0)
        hi = np.percentile(pts, 98, axis=0)
        self.center = (lo + hi) * 0.5
        self.radius = max(float(np.linalg.norm(hi - lo)) * 0.5, 400.0)

    def render(self, pts_mm, colors_bgr, splat=1):
        if pts_mm.size == 0:
            img = np.zeros((VIEW_H, VIEW_W, 3), np.uint8)
            cv2.putText(img, "no valid points", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            return img

        c = pts_mm - self.center
        cy, sy = np.cos(self.yaw), np.sin(self.yaw)
        x = c[:, 0] * cy + c[:, 2] * sy
        z = -c[:, 0] * sy + c[:, 2] * cy
        y = c[:, 1]

        cp, sp = np.cos(self.pitch), np.sin(self.pitch)
        y2 = y * cp - z * sp
        z2 = y * sp + z * cp
        zc = z2 + self.radius * 1.6 / self.zoom

        ok = zc > 50.0
        if not ok.any():
            return np.zeros((VIEW_H, VIEW_W, 3), np.uint8)

        fpx = 1.0 * VIEW_W
        u = fpx * x[ok] / zc[ok] + VIEW_W * 0.5
        v = fpx * y2[ok] / zc[ok] + VIEW_H * 0.5
        ui = np.rint(u).astype(np.int32)
        vi = np.rint(v).astype(np.int32)
        col = np.clip(colors_bgr[ok].astype(np.float32) * 1.25, 0, 255).astype(np.uint8)
        zz = zc[ok]

        order = np.argsort(-zz)
        img = np.zeros((VIEW_H, VIEW_W, 3), np.uint8)
        for dx in range(splat + 1):
            for dy in range(splat + 1):
                uu = ui[order] + dx
                vv = vi[order] + dy
                inside = (uu >= 0) & (uu < VIEW_W) & (vv >= 0) & (vv < VIEW_H)
                img[vv[inside], uu[inside]] = col[order][inside]
        return img


def save_ply(path, pts, cols):
    """写二进制 PLY（mm，RGB）。"""
    n = pts.shape[0]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment stereo point cloud, left frame, units=mm\n"
        "element vertex %d\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n" % n)
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                   ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    arr = np.empty(n, dt)
    arr["x"], arr["y"], arr["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    arr["red"] = cols[:, 2]
    arr["green"] = cols[:, 1]
    arr["blue"] = cols[:, 0]
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(arr.tobytes())


def bbox_mm(pts):
    lo = np.percentile(pts, 2, axis=0)
    hi = np.percentile(pts, 98, axis=0)
    return lo, hi, hi - lo


def run_image(path):
    """无界面：单帧生成点云并渲染保存。"""
    frame = cv2.imread(path)
    if frame is None:
        raise SystemExit("cannot read %s" % path)
    if frame.shape[1] % 2:
        raise SystemExit("expect side-by-side stereo frame, got %dx%d"
                         % (frame.shape[1], frame.shape[0]))
    eye_w = frame.shape[1] // 2
    eye_h = frame.shape[0]
    work_w = int(os.environ.get("DEPTH_W", min(eye_w, 960)))
    work_h = int(round(work_w * eye_h / float(eye_w)))
    pipe = Pipeline(work_w, work_h)
    disp, color_l = pipe.process(frame[:, :eye_w], frame[:, eye_w:])
    pts, cols = pipe.to_cloud(disp, color_l, step=STEP, zmax=3000.0)
    orbit = Orbit()
    orbit.set_cloud(pts)
    orbit.yaw, orbit.pitch = 0.55, 0.28
    img = orbit.render(pts, cols)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    ply = os.path.join(OUT, "cloud_%s.ply" % stamp)
    png = os.path.join(OUT, "cloud_%s.png" % stamp)
    save_ply(ply, pts, cols)
    cv2.imwrite(png, img)
    print("cloud: %d points" % pts.shape[0])
    if pts.shape[0] == 0:
        print("saved", ply)
        print("saved", png)
        return
    lo, hi, size = bbox_mm(pts)
    print("bbox (2-98%%): X %.0f  Y %.0f  Z %.0f mm" % (size[0], size[1], size[2]))
    print("Z range: %.0f - %.0f mm" % (lo[2], hi[2]))
    print("saved", ply)
    print("saved", png)


def main():
    work_w = int(os.environ.get("DEPTH_W", "960"))
    pipe = Pipeline(work_w)

    cloud_state = {"pts": np.empty((0, 3), np.float32),
                   "col": np.empty((0, 3), np.uint8),
                   "frozen": False}
    orbit = Orbit()
    state = {"filtered": True, "temporal": True, "zmax": 2000.0}
    prev = None
    drag = {"on": False, "x": 0, "y": 0}

    cap = cc.open_capture()
    win = ("Point Cloud 3D | drag rotate | wheel zoom | r reset | "
           "space freeze | f filter | s save | q quit")
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, VIEW_W, VIEW_H)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            drag["on"], drag["x"], drag["y"] = True, x, y
        elif event == cv2.EVENT_LBUTTONUP:
            drag["on"] = False
        elif event == cv2.EVENT_MOUSEMOVE and drag["on"]:
            orbit.yaw += (x - drag["x"]) * 0.008
            orbit.pitch += (y - drag["y"]) * 0.008
            drag["x"], drag["y"] = x, y
        elif event == cv2.EVENT_MOUSEWHEEL:
            orbit.zoom *= 1.1 if flags > 0 else 1 / 1.1
            orbit.zoom = float(np.clip(orbit.zoom, 0.2, 6.0))

    cv2.setMouseCallback(win, on_mouse)

    fps_t, fps_n, fps = time.time(), 0, 0.0
    print("point cloud viewer (left frame): %dx%d, step=%d, nd=%d"
          % (pipe.work_w, pipe.work_h, STEP, pipe.nd), flush=True)

    while True:
        key = cv2.waitKey(1) & 0xFF

        if not cloud_state["frozen"]:
            ret, frame = cap.read()
            if ret and frame is not None:
                frame_l, frame_r = cc.split_frame(frame)
                disp, color_l = pipe.process(frame_l, frame_r, state["filtered"])

                if state["temporal"] and prev is not None:
                    out = disp.copy()
                    both = (disp > 0) & (prev > 0)
                    out[both] = 0.65 * prev[both] + 0.35 * disp[both]
                    disp = out
                prev = disp.copy() if state["temporal"] else None

                pts, cols = pipe.to_cloud(disp, color_l, step=STEP, zmax=state["zmax"])
                cloud_state["pts"] = pts
                cloud_state["col"] = cols
                if orbit.center is None:
                    orbit.set_cloud(pts)

        img = orbit.render(cloud_state["pts"], cloud_state["col"])

        pts_all = cloud_state["pts"]
        if pts_all.shape[0]:
            _, _, size = bbox_mm(pts_all)
            info = ("points %6d | bbox %.0f x %.0f x %.0f mm | yaw %.0f pitch %.0f | %.0f fps | "
                    "%s %s %s | z<%.1fm" % (
                        pts_all.shape[0], size[0], size[1], size[2],
                        np.degrees(orbit.yaw), np.degrees(orbit.pitch), fps,
                        "FILTERED" if state["filtered"] else "RAW",
                        "temporal" if state["temporal"] else "static",
                        "FROZEN" if cloud_state["frozen"] else "live",
                        state["zmax"] / 1000.0))
        else:
            info = "points 0 | %.0f fps" % fps

        cv2.rectangle(img, (0, VIEW_H - 26), (VIEW_W, VIEW_H), (0, 0, 0), -1)
        cv2.putText(img, info, (8, VIEW_H - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(win, img)

        fps_n += 1
        if time.time() - fps_t >= 0.5:
            fps = fps_n / (time.time() - fps_t)
            fps_t, fps_n = time.time(), 0

        if key in (27, ord("q")):
            break
        elif key == ord("r"):
            orbit.reset()
        elif key == ord(" "):
            cloud_state["frozen"] = not cloud_state["frozen"]
        elif key == ord("f"):
            state["filtered"] = not state["filtered"]
            prev = None
        elif key == ord("t"):
            state["temporal"] = not state["temporal"]
            prev = None
        elif key == ord("z"):
            presets = (1000.0, 1500.0, 2000.0, 3000.0, 6000.0)
            i = presets.index(state["zmax"]) if state["zmax"] in presets else 2
            state["zmax"] = presets[(i + 1) % len(presets)]
            orbit.center = None
        elif key == ord("s"):
            stamp = time.strftime("%Y%m%d_%H%M%S")
            ply = os.path.join(OUT, "cloud_%s.ply" % stamp)
            shot = os.path.join(OUT, "cloud_%s.jpg" % stamp)
            pts, cols = cu.clean_cloud(cloud_state["pts"], cloud_state["col"],
                                       voxel_mm=0.0, sor_k=8, sor_std=2.0,
                                       radius_mm=5.0, min_neighbors=4)
            save_ply(ply, pts, cols)
            cv2.imwrite(shot, img)
            if pts.shape[0]:
                _, _, size = bbox_mm(pts)
                print("saved %s (%d -> %d points, bbox %.0f x %.0f x %.0f mm) and %s"
                      % (ply, cloud_state["pts"].shape[0], pts.shape[0],
                         size[0], size[1], size[2], shot), flush=True)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--image":
        run_image(sys.argv[2])
    else:
        main()