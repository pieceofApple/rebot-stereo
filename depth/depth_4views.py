# -*- coding: utf-8 -*-
"""实时深度图 2x2 四视图（3840x1080 双目 / 每目 1920x1080）

  左上：左目原图        右上：右目原图
  左下：视差（滤波后）   右下：深度 mm（近=暖色）

处理链：
  1920x1080 -> 缩放工作分辨率 -> 校正 -> SGBM(3WAY)
  -> 左右一致性(LR) -> speckle -> median5 -> 时域 EMA -> 深度
深度使用左目 Q 反投影（左目相机坐标系）。

按键：
  f  原始 / 滤波 切换
  t  时域平滑 开/关
  h  空洞填充 开/关（仅显示，不参与测距）
  s  保存四视图
  q / ESC 退出
"""
import os
import time

import cv2
import numpy as np

import camera_config as cc
import stereo_fusion as sf

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "output")
os.makedirs(OUT, exist_ok=True)

# 工作分辨率：960 时约 18 FPS，1280 时约 7 FPS，1440 时约 4 FPS
WORK_W = int(os.environ.get("DEPTH_W", "960"))
rect = cc.build_rectification(WORK_W)
WORK_H = rect["size"][1]
F = rect["focal_px"]
B = cc.BASELINE_MM
Q_LEFT = rect["Q"]
ROI = rect["overlap_roi"]
LEFT_MAP1, LEFT_MAP2 = rect["left_map1"], rect["left_map2"]
RIGHT_MAP1, RIGHT_MAP2 = rect["right_map1"], rect["right_map2"]

PANEL_W, PANEL_H = 640, 360
DEPTH_NEAR, DEPTH_FAR = 200.0, 3000.0    # mm，用于伪彩色
DISP_MAX = 180.0                          # 视差伪彩色上限（px）

WIN = "Depth 4 Views | f filter | t temporal | h fill | s save | q quit"
cap = cc.open_capture()

BS = 7
UNIQ = 8
ND = cc.disparities_for_min_depth(F, 180.0)
ND = max(16, min(256, ND))
matcher = cv2.StereoSGBM_create(
    minDisparity=0, numDisparities=ND, blockSize=BS,
    P1=8 * 3 * BS * BS, P2=64 * 3 * BS * BS,
    disp12MaxDiff=1, preFilterCap=63, uniquenessRatio=UNIQ,
    speckleWindowSize=200, speckleRange=2,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
)
try:
    right_matcher = cv2.ximgproc.createRightMatcher(matcher)
except AttributeError:
    right_matcher = cv2.StereoSGBM_create(
        minDisparity=-(ND - 1), numDisparities=ND, blockSize=BS,
        P1=8 * 3 * BS * BS, P2=64 * 3 * BS * BS,
        disp12MaxDiff=1, preFilterCap=63, uniquenessRatio=UNIQ,
        speckleWindowSize=200, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )

cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WIN, PANEL_W * 2, PANEL_H * 2 + 28)

state = {"filtered": True, "temporal": True, "fill": False}
prev = None


def lr_mask(dL, dR, thr=2.0):
    h, w = dL.shape
    d = dL.astype(np.float32) / 16.0
    xs = np.tile(np.arange(w, dtype=np.float32), (h, 1)) - d
    ys = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w))
    wr = cv2.remap(dR.astype(np.float32), xs, ys, cv2.INTER_NEAREST,
                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return (dL > 0) & (wr < 0) & (np.abs(d + wr / 16.0) < thr)


def label(img, text, color=(0, 255, 0)):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (max(180, len(text) * 11 + 12), 26), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)
    return img


def panel(img):
    return cv2.resize(img, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)


fps_t, fps_n, fps = time.time(), 0, 0.0
print("window opened: %dx%d working size, nd=%d, f=%.1f px, B=%.1f mm"
      % (WORK_W, WORK_H, ND, F, B), flush=True)

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        continue

    frameL, frameR = cc.split_frame(frame)

    smallL = cv2.resize(frameL, (WORK_W, WORK_H), interpolation=cv2.INTER_AREA)
    smallR = cv2.resize(frameR, (WORK_W, WORK_H), interpolation=cv2.INTER_AREA)
    grayL = cv2.cvtColor(smallL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(smallR, cv2.COLOR_BGR2GRAY)

    rectL = cv2.remap(grayL, LEFT_MAP1, LEFT_MAP2, cv2.INTER_LINEAR)
    rectR = cv2.remap(grayR, RIGHT_MAP1, RIGHT_MAP2, cv2.INTER_LINEAR)

    dL = matcher.compute(rectL, rectR)
    dR = right_matcher.compute(rectR, rectL)

    if state["filtered"]:
        ok = lr_mask(dL, dR, 2.0)
        f = dL.copy()
        f[~ok] = 0
        cv2.filterSpeckles(f, 0, 100, 2)
        f = cv2.medianBlur(f, 5)
        f[~ok] = 0
        disp_px = f.astype(np.float32) / 16.0
    else:
        ok = dL > 0
        disp_px = dL.astype(np.float32) / 16.0

    if state["temporal"] and prev is not None:
        out = disp_px.copy()
        both = (disp_px > 0) & (prev > 0)
        out[both] = 0.65 * prev[both] + 0.35 * disp_px[both]
        disp_px = out
    prev = disp_px.copy() if state["temporal"] else None

    valid = (disp_px > 0) & sf.roi_mask(disp_px.shape, ROI)
    # 用左目相机反投影
    pts = cv2.reprojectImageTo3D(disp_px, Q_LEFT, handleMissingValues=True)
    Z = np.nan_to_num(pts[..., 2], nan=0.0, posinf=0.0, neginf=0.0)
    Z[~valid] = 0

    # 视差伪彩色（0~180px）
    dvis = np.clip(disp_px / DISP_MAX * 255.0, 0, 255).astype(np.uint8)
    dvis[~valid] = 0
    disp_color = cv2.applyColorMap(dvis, cv2.COLORMAP_JET)

    # 深度伪彩色：近=暖色（红），远=冷色（蓝）
    Zv = np.clip(Z, DEPTH_NEAR, DEPTH_FAR)
    Zn = (255.0 - (Zv - DEPTH_NEAR) / (DEPTH_FAR - DEPTH_NEAR) * 255.0).astype(np.uint8)
    Zn[~valid] = 0
    depth_color = cv2.applyColorMap(Zn, cv2.COLORMAP_JET)

    if state["fill"]:
        m = (~valid).astype(np.uint8) * 255
        disp_color = cv2.inpaint(disp_color, m, 3, cv2.INPAINT_TELEA)
        depth_color = cv2.inpaint(depth_color, m, 3, cv2.INPAINT_TELEA)

    # 中央测距框
    cy0, cy1 = int(WORK_H * 0.40), int(WORK_H * 0.60)
    cx0, cx1 = int(WORK_W * 0.40), int(WORK_W * 0.60)
    zc = Z[cy0:cy1, cx0:cx1]
    zc = zc[(zc > 100) & (zc < 20000)]
    for img in (depth_color, disp_color):
        cv2.rectangle(img, (cx0, cy0), (cx1, cy1), (255, 255, 255), 1)
    if zc.size:
        cv2.putText(depth_color, "center %.0f mm" % np.median(zc),
                    (cx0, cy1 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 2, cv2.LINE_AA)

    # 最近目标（排除边缘噪声）
    core = Z[int(WORK_H * 0.2):int(WORK_H * 0.8), int(WORK_W * 0.05):int(WORK_W * 0.95)]
    core = core[(core > 150) & (core < 20000)]
    nearest = np.percentile(core, 5) if core.size else 0

    f_txt = "FILTERED" if state["filtered"] else "RAW"
    top = np.hstack([label(panel(frameL), "Left original"),
                     label(panel(frameR), "Right original")])
    bot = np.hstack([label(panel(disp_color), "Disparity %s (0-%.0fpx)" % (f_txt, DISP_MAX)),
                     label(panel(depth_color), "Depth 0.2-3m near=warm")])
    canvas = np.vstack([top, bot])

    fps_n += 1
    if time.time() - fps_t >= 0.5:
        fps = fps_n / (time.time() - fps_t)
        fps_t, fps_n = time.time(), 0

    lr_pct = ok.sum() / max((dL > 0).sum(), 1) * 100
    info = ("%dx%d | valid %.0f%% | LR %.0f%% | nearest %.0fmm | %.0f fps | "
            "f:%s t:%s h:%s | s save  q quit"
            % (WORK_W, WORK_H, valid.mean() * 100, lr_pct, nearest, fps,
               "F" if state["filtered"] else "R",
               "on" if state["temporal"] else "off",
               "on" if state["fill"] else "off"))
    cv2.rectangle(canvas, (0, canvas.shape[0] - 28), (canvas.shape[1], canvas.shape[0]), (0, 0, 0), -1)
    cv2.putText(canvas, info, (8, canvas.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (0, 255, 255), 1, cv2.LINE_AA)

    cv2.imshow(WIN, canvas)
    key = cv2.waitKey(1) & 0xFF
    if key in (27, ord("q")):
        break
    elif key == ord("f"):
        state["filtered"] = not state["filtered"]
        prev = None
    elif key == ord("t"):
        state["temporal"] = not state["temporal"]
        prev = None
    elif key == ord("h"):
        state["fill"] = not state["fill"]
    elif key == ord("s"):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        p = os.path.join(OUT, "depth_4views_%s.jpg" % stamp)
        cv2.imwrite(p, canvas)
        zc_save = Z[valid]
        if zc_save.size:
            print("saved %s | depth median %.0f mm  P5 %.0f  P95 %.0f"
                  % (p, np.median(zc_save),
                     np.percentile(zc_save, 5), np.percentile(zc_save, 95)), flush=True)
        else:
            print("saved %s" % p, flush=True)

cap.release()
cv2.destroyAllWindows()