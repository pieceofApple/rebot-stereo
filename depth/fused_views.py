# -*- coding: utf-8 -*-
"""融合中心视图：左目 / 右目 / 融合视线图 + 深度 + 点云。

核心变化
--------
1. 只保留左右目公共视场（overlap ROI）和有效视差；
2. 用半视差把左右目搬到左右目中点，合成“融合视线图”；
3. 深度、点云使用 camera_config.Q_center（融合相机中心，X 已减 B/2）；
4. 左目/右目仍保留在画面上，方便对照。

按键：s 保存融合图 + 点云，p 只存点云，q 退出。
无界面测试：
    python fused_views.py --image output/frame_after_calibration.jpg
"""
import os
import sys
import time

import cv2
import numpy as np

import camera_config as cc
import stereo_fusion as sf
from pointcloud_3d import save_ply

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "output")
os.makedirs(OUT, exist_ok=True)

DEFAULT_W = int(os.environ.get("DEPTH_W", "960"))
ALPHA = int(os.environ.get("FUSED_ALPHA", "0"))
PANEL_W, PANEL_H = 640, 360
DEPTH_NEAR, DEPTH_FAR = 200.0, 3000.0
DISP_MAX = 180.0
WIN = "Fused Stereo | s save | p cloud | f filter | t temporal | q quit"


class FusedPipeline:
    def __init__(self, work_w, work_h, alpha=0):
        self.work_w = int(work_w)
        self.work_h = int(work_h)
        self.rect = cc.build_rectification(self.work_w, self.work_h, alpha=alpha)
        self.f = float(self.rect["focal_px"])
        self.b = float(cc.BASELINE_MM)
        self.q_center = self.rect["Q_center"]
        self.roi = self.rect["overlap_roi"]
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

    def lr_mask(self, dl, dr, thr=2.0):
        h, w = dl.shape
        d = dl.astype(np.float32) / 16.0
        xs = np.tile(np.arange(w, dtype=np.float32), (h, 1)) - d
        ys = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w))
        wr = cv2.remap(dr.astype(np.float32), xs, ys, cv2.INTER_NEAREST,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return (dl > 0) & (wr < 0) & (np.abs(d + wr / 16.0) < thr)

    def process(self, frame_l, frame_r, filtered=True):
        small_l = cv2.resize(frame_l, (self.work_w, self.work_h),
                             interpolation=cv2.INTER_AREA)
        small_r = cv2.resize(frame_r, (self.work_w, self.work_h),
                             interpolation=cv2.INTER_AREA)
        color_l = cv2.remap(small_l, self.map1l, self.map2l, cv2.INTER_LINEAR)
        color_r = cv2.remap(small_r, self.map1r, self.map2r, cv2.INTER_LINEAR)
        rect_l = cv2.remap(small_l, self.map1l, self.map2l, cv2.INTER_LINEAR)
        rect_r = cv2.remap(small_r, self.map1r, self.map2r, cv2.INTER_LINEAR)
        gray_l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)

        dl = self.matcher.compute(gray_l, gray_r)
        if filtered:
            dr = self.right_matcher.compute(gray_r, gray_l)
            ok = self.lr_mask(dl, dr, 2.0)
            f = dl.copy()
            f[~ok] = 0
            cv2.filterSpeckles(f, 0, 100, 2)
            f = cv2.medianBlur(f, 5)
            f[~ok] = 0
            disp = f.astype(np.float32) / 16.0
        else:
            disp = dl.astype(np.float32) / 16.0

        fused, overlap, valid_l, valid_r = sf.fuse_center(
            color_l, color_r, disp, self.roi)
        # 融合图只用于显示：在图像域补洞，避免修改视差造成边缘拉伸
        holes = (~(valid_l | valid_r)).astype(np.uint8) * 255
        if holes.any():
            fused = cv2.inpaint(fused, holes, 3, cv2.INPAINT_TELEA)
        # 真实有效区域：公共 ROI 内有视差的像素
        scene_mask = (disp > 0) & sf.roi_mask(disp.shape, self.roi)
        disp_masked = np.where(scene_mask, disp, 0).astype(np.float32)

        ys, xs = np.nonzero(scene_mask)
        if xs.size > 50:
            pad = 4
            x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
            x1, y1 = min(disp.shape[1], xs.max() + 1 + pad), min(disp.shape[0], ys.max() + 1 + pad)
            scene_roi = (x0, y0, x1 - x0, y1 - y0)
        else:
            scene_roi = self.roi

        pts, cols = sf.center_preview(
            disp_masked, self.q_center, color_l, scene_roi,
            z_min=DEPTH_NEAR, z_max=6000.0, step=4)
        p3 = cv2.reprojectImageTo3D(disp_masked, self.q_center,
                                    handleMissingValues=True)
        depth = np.nan_to_num(p3[..., 2], nan=0.0, posinf=0.0, neginf=0.0)
        depth[disp_masked <= 0] = 0
        return dict(color_l=color_l, color_r=color_r, fused=fused,
                    overlap=overlap, valid_l=valid_l, valid_r=valid_r,
                    disp=disp_masked, depth=depth, scene_roi=scene_roi,
                    geom_roi=self.roi, pts=pts, cols=cols)


def fit_panel(img, w=PANEL_W, h=PANEL_H):
    if img is None or img.size == 0:
        return np.zeros((h, w, 3), np.uint8)
    ih, iw = img.shape[:2]
    s = min(w / float(iw), h / float(ih))
    nw, nh = max(1, int(round(iw * s))), max(1, int(round(ih * s)))
    out = np.zeros((h, w, 3), np.uint8)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh),
                                             interpolation=cv2.INTER_AREA)
    return out


def label(img, text, color=(0, 255, 0)):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (min(PANEL_W, len(text) * 11 + 12), 26), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                color, 1, cv2.LINE_AA)
    return out


def color_depth(z):
    zz = np.clip(z, DEPTH_NEAR, DEPTH_FAR)
    zn = (255.0 - (zz - DEPTH_NEAR) / (DEPTH_FAR - DEPTH_NEAR) * 255.0).astype(np.uint8)
    zn[z <= 0] = 0
    return cv2.applyColorMap(zn, cv2.COLORMAP_JET)


def make_canvas(res, fps=0.0, filtered=True, temporal=False):
    roi = res["scene_roi"]
    left = res["color_l"].copy()
    right = res["color_r"].copy()
    x, y, w, h = roi
    for img in (left, right):
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 255), 2)

    fused_c = sf.crop_roi(res["fused"], roi)
    disp_c = sf.crop_roi(res["disp"], roi)
    dvis = np.clip(disp_c / DISP_MAX * 255.0, 0, 255).astype(np.uint8)
    dvis[disp_c <= 0] = 0
    disp_color = cv2.applyColorMap(dvis, cv2.COLORMAP_JET)

    z = sf.crop_roi(res["depth"], roi)
    ok = z > 0
    depth_color = color_depth(z)

    cloud = sf.render_cloud(res["pts"], res["cols"], PANEL_W, PANEL_H,
                            yaw=0.55, pitch=0.25)
    top = np.hstack([
        label(fit_panel(left), "Left rectified"),
        label(fit_panel(right), "Right rectified"),
        label(fit_panel(fused_c), "Fused center view (valid ROI)"),
    ])
    bot = np.hstack([
        label(fit_panel(disp_color), "Disparity %s (0-%.0fpx)" % (
            "FILTERED" if filtered else "RAW", DISP_MAX)),
        label(fit_panel(depth_color), "Depth center frame (0.2-3m)"),
        label(cloud, "Point cloud in center frame"),
    ])
    canvas = np.vstack([top, bot])

    zc = z[ok]
    center_z = float(np.median(zc)) if zc.size else 0.0
    g = res.get("geom_roi", res["scene_roi"])
    info = ("%dx%d | geom %d,%d %dx%d | valid %d,%d %dx%d | %.0f%% | "
            "center Z %.0f mm | %.1f fps | f:%s t:%s | s save  p cloud  q quit"
            % (res["work_w"], res["work_h"], g[0], g[1], g[2], g[3],
               x, y, w, h, ok.mean() * 100, center_z, fps,
               "F" if filtered else "R", "on" if temporal else "off"))
    cv2.rectangle(canvas, (0, canvas.shape[0] - 28),
                  (canvas.shape[1], canvas.shape[0]), (0, 0, 0), -1)
    cv2.putText(canvas, info, (8, canvas.shape[0] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    return canvas


def run_image(path):
    frame = cv2.imread(path)
    if frame is None:
        raise SystemExit("cannot read %s" % path)
    eye_w = frame.shape[1] // 2
    eye_h = frame.shape[0]
    work_w = int(os.environ.get("DEPTH_W", min(eye_w, 960)))
    work_h = int(round(work_w * eye_h / float(eye_w)))
    pipe = FusedPipeline(work_w, work_h, alpha=ALPHA)
    res = pipe.process(frame[:, :eye_w], frame[:, eye_w:])
    res["work_w"], res["work_h"] = work_w, work_h
    canvas = make_canvas(res)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    shot = os.path.join(OUT, "fused_view_%s.jpg" % stamp)
    cv2.imwrite(shot, canvas)
    center = sf.crop_roi(res["fused"], res["scene_roi"])
    cv2.imwrite(os.path.join(OUT, "fused_center_%s.jpg" % stamp), center)
    if res["pts"].shape[0]:
        ply = os.path.join(OUT, "cloud_center_%s.ply" % stamp)
        save_ply(ply, res["pts"], res["cols"])
        p = res["pts"]
        print("center cloud: %d points, X %.0f..%.0f  Y %.0f..%.0f  Z %.0f..%.0f mm"
              % (len(p), np.percentile(p[:, 0], 2), np.percentile(p[:, 0], 98),
                 np.percentile(p[:, 1], 2), np.percentile(p[:, 1], 98),
                 np.percentile(p[:, 2], 2), np.percentile(p[:, 2], 98)))
    print("saved", shot)
    return shot


def main():
    pipe = FusedPipeline(DEFAULT_W, int(round(DEFAULT_W * 1080 / 1920.0)), alpha=ALPHA)
    cap = cc.open_capture()
    state = {"filtered": True, "temporal": False, "prev": None}
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, PANEL_W * 3, PANEL_H * 2 + 28)
    fps_t, fps_n, fps = time.time(), 0, 0.0
    print("fused pipeline: %dx%d, nd=%d, f=%.1f, B=%.2f, overlap=%s"
          % (pipe.work_w, pipe.work_h, pipe.nd, pipe.f, pipe.b, pipe.roi), flush=True)

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        fl, fr = cc.split_frame(frame)
        res = pipe.process(fl, fr, state["filtered"])
        if state["temporal"] and state["prev"] is not None:
            both = (res["disp"] > 0) & (state["prev"] > 0)
            res["disp"][both] = 0.65 * state["prev"][both] + 0.35 * res["disp"][both]
        state["prev"] = res["disp"].copy() if state["temporal"] else None
        res["work_w"], res["work_h"] = pipe.work_w, pipe.work_h

        fps_n += 1
        if time.time() - fps_t >= 0.5:
            fps = fps_n / (time.time() - fps_t)
            fps_t, fps_n = time.time(), 0
        canvas = make_canvas(res, fps, state["filtered"], state["temporal"])
        cv2.imshow(WIN, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        elif key == ord("f"):
            state["filtered"] = not state["filtered"]
            state["prev"] = None
        elif key == ord("t"):
            state["temporal"] = not state["temporal"]
            state["prev"] = None
        elif key in (ord("s"), ord("p")):
            stamp = time.strftime("%Y%m%d_%H%M%S")
            if key == ord("s"):
                cv2.imwrite(os.path.join(OUT, "fused_view_%s.jpg" % stamp), canvas)
                center = sf.crop_roi(res["fused"], res["scene_roi"])
                cv2.imwrite(os.path.join(OUT, "fused_center_%s.jpg" % stamp), center)
            if res["pts"].shape[0]:
                ply = os.path.join(OUT, "cloud_center_%s.ply" % stamp)
                save_ply(ply, res["pts"], res["cols"])
                print("saved %s (%d points)" % (ply, len(res["pts"])), flush=True)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--image":
        run_image(sys.argv[2])
    else:
        main()