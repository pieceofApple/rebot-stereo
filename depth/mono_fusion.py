# -*- coding: utf-8 -*-
"""左目立体 + 单目深度先验融合（实验）。

四个东西分别是什么
------------------
1. SGBM stereo：左目视差，米制锚点，纹理好时精度高，但弱纹理/遮挡会空洞。
2. mono prior：Depth Anything V2 / MiDaS 的相对逆深度，经 a*m+b 对齐到视差域。
   连续、轮廓清晰，但绝对尺度靠全局拟合，局部可能偏。
3. fused（默认）：
       d_stereo 有效处用双目，空洞处在双目锚点之间对单目视差做分段线性插值。
       既保留双目的米制精度，又用连续的单目先验补洞。
4. refined：以 mono 为骨架，用双目残差的平滑场做局部校正：
       d_refined = d_mono + smooth(d_stereo - d_mono)
   既保留 mono 的连续/清晰，又把双目的局部米制偏差拉回来。

用法
----
单帧：
  python mono_fusion.py --image output/stereo_capture.jpg --show

实时预览（三选一 / 可叠加）：
  python mono_fusion.py --live --show             # 本地 OpenCV 窗口
  python mono_fusion.py --live --stream --port 8080  # 网页 MJPEG 流
  python mono_fusion.py --live --web  --port 8080  # 交互测量页（点击/两点/YOLO）
  python mono_fusion.py --live --record output/mono_fusion.mp4

性能预设（算力 / 连续性 / 精度平衡）：
  --profile fast      640x360，约 13 fps，适合交互预览
  --profile balanced  800x450，约 9 fps，默认，精度和帧率折中
  --profile quality   960x540，约 4 fps，连续性最好
  --mono-size N       单目输入长边（378 能保住杯子把手，308 更省）
  --mono-every N      每 N 帧跑一次单目，其余帧复用先验
  --threads N         OpenCV 线程数

模型（放到 models/ 下）：
  curl -L -o models/depth_anything_v2_small.onnx \
    https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx
"""
import argparse
import os
import time

import cv2
import numpy as np

import camera_config as cc
import cloud_utils as cu
from mjpeg_stream import MjpegStream
from pointcloud_3d import save_ply

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "output")
os.makedirs(OUT, exist_ok=True)

PANEL_W, PANEL_H = 384, 288
DISP_MAX = 180.0


class MonoDepth:
    """Depth Anything V2 / MiDaS ONNX 推理，返回相对逆深度（越大越近）。"""

    def __init__(self, model_path, side=518):
        if not os.path.exists(model_path):
            raise SystemExit(
                "mono model not found: %s\n"
                "download Depth Anything V2 Small:\n"
                "  curl -L -o %s "
                "https://huggingface.co/onnx-community/depth-anything-v2-small/"
                "resolve/main/onnx/model.onnx" % (model_path, model_path))
        self.model_path = model_path
        self.is_midas = "midas" in os.path.basename(model_path).lower()
        self.side = int(side) if side else 518
        # Prefer onnxruntime: OpenCV 4.x cannot load this dynamic-shape ONNX
        # (it logs parseShape errors but does not raise), so the fallback in
        # an exception handler never triggers.  Use cv2.dnn only if ort is
        # not installed.
        self.net = None
        self.ort = None
        try:
            import onnxruntime as ort
            self.ort = ort.InferenceSession(
                model_path, providers=["CPUExecutionProvider"]
            )
            self._ort_input = self.ort.get_inputs()[0].name
        except Exception:  # noqa: BLE001
            self.net = cv2.dnn.readNetFromONNX(model_path)

    def infer(self, bgr):
        h, w = bgr.shape[:2]
        if self.is_midas:
            size = (256, 256)
        else:
            s = float(self.side) / max(h, w)
            size = (max(14, int(round(w * s / 14.0)) * 14),
                    max(14, int(round(h * s / 14.0)) * 14))
        img = cv2.resize(bgr, size, interpolation=cv2.INTER_CUBIC)
        img = img.astype(np.float32) / 255.0
        if not self.is_midas:
            img = img[:, :, ::-1]  # DA2 要 RGB
        mean = np.array([0.485, 0.456, 0.406], np.float32)
        std = np.array([0.229, 0.224, 0.225], np.float32)
        blob = ((img - mean) / std).transpose(2, 0, 1)[None].copy()
        if self.ort is not None:
            out = self.ort.run(None, {self._ort_input: blob})[0]
            while out.ndim > 2:
                out = out[0]
        else:
            self.net.setInput(blob)
            out = self.net.forward()[0]
        return cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)


def robust_affine(mono, disp, valid, max_samples=20000):
    """稳健拟合 disp ≈ a*mono + b。

    先用步长抽样把点数压到 max_samples 量级，再做 3 轮 MAD 剔除；
    比在全图上做 fancy-index 快一个数量级（~2 ms）。
    """
    step = max(1, int(np.sqrt(valid.size / float(max_samples))))
    m = mono[::step, ::step]
    d = disp[::step, ::step]
    v = valid[::step, ::step]
    x = m[v].reshape(-1)
    y = d[v].reshape(-1)
    if x.size < 100:
        return 1.0, 0.0
    a, b = np.polyfit(x, y, 1)
    for _ in range(3):
        r = y - (a * x + b)
        med = float(np.median(r))
        mad = float(np.median(np.abs(r - med))) + 1e-6
        keep = np.abs(r - med) < 3.0 * 1.4826 * mad
        if keep.sum() < 50:
            break
        a, b = np.polyfit(x[keep], y[keep], 1)
    if not np.isfinite(a) or not np.isfinite(b) or a <= 0:
        a = float(np.median(y) / max(np.median(x), 1e-6))
        b = 0.0
    return float(a), float(b)


def _weighted_median(x, w):
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    order = np.argsort(x)
    x, w = x[order], w[order]
    c = np.cumsum(w)
    if c.size == 0 or c[-1] <= 0:
        return float(np.median(x)) if x.size else 0.0
    return float(x[int(np.searchsorted(c, 0.5 * c[-1]))])


def _pava(y, w):
    """Pool-adjacent-violators: monotone non-decreasing fit of y."""
    y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    n = len(y)
    if n == 0:
        return y
    level = np.empty(n)
    weight = np.empty(n)
    start = np.empty(n, dtype=np.int64)
    top = -1
    for i in range(n):
        top += 1
        level[top] = y[i]
        weight[top] = w[i]
        start[top] = i
        while top > 0 and level[top - 1] > level[top]:
            nw = weight[top - 1] + weight[top]
            level[top - 1] = (level[top - 1] * weight[top - 1]
                              + level[top] * weight[top]) / nw
            weight[top - 1] = nw
            top -= 1
    out = np.empty(n)
    for i in range(top + 1):
        end = start[i + 1] if i < top else n
        out[start[i]:end] = level[i]
    return out


def fit_mono_disparity(mono, disp, valid, nd, fx, baseline_mm, roi=None,
                       z_min_mm=150.0, z_max_mm=1000.0, mode="monotone",
                       n_bins=32, min_bin=40, near_weight=True, bounded=False):
    """Fit mono relative depth -> stereo disparity, restricted to the workspace.

    Problems this solves at close range:
      * the old global fit was dominated by far background points, so the
        near object/patch was pushed past ``nd-1`` and 44% of the map was
        a flat saturation plateau;
      * a plain linear fit cannot represent the near/far nonlinearity.

    ``mode='monotone'`` bins the valid points by mono value, takes the
    weighted median disparity in each bin, enforces monotonicity with PAVA
    and interpolates.  Near points get a larger weight so the tabletop
    region, not the far background, anchors the scale.
    """
    z = np.zeros_like(disp, dtype=np.float32)
    k = disp > 0
    z[k] = fx * baseline_mm / disp[k]
    fit = valid & np.isfinite(mono) & (disp > 0) & (z >= z_min_mm) & (z <= z_max_mm)
    if roi is not None:
        x0, y0, x1, y1 = [int(v) for v in roi]
        roi_mask = np.zeros_like(fit)
        roi_mask[max(0, y0):y1, max(0, x0):x1] = True
        fit &= roi_mask

    x = mono[fit].reshape(-1)
    y = disp[fit].reshape(-1)
    zz = z[fit].reshape(-1)
    stats = dict(mode=mode, n_fit=int(fit.sum()), n_valid=int(valid.sum()),
                 z_min_mm=float(z_min_mm), z_max_mm=float(z_max_mm),
                 a=1.0, b=0.0, saturation=0.0, z_median_mm=0.0)
    if x.size < 100 and bounded:
        return np.zeros_like(disp), stats
    if x.size < 100:
        a, b = robust_affine(mono, disp, valid)
        pred = a * mono + b
    else:
        w = np.ones_like(x)
        if near_weight:
            # 1.0 for the nearest depth, 0.1 for z_max
            w = 1.0 - 0.9 * np.clip(
                (zz - z_min_mm) / max(z_max_mm - z_min_mm, 1.0), 0, 1)
        if mode == "monotone":
            qs = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
            cx, cy, cw = [], [], []
            for i in range(len(qs) - 1):
                right_open = i < len(qs) - 2
                sel = ((x >= qs[i]) & (x < qs[i + 1]) if right_open
                       else (x >= qs[i]) & (x <= qs[i + 1]))
                if int(sel.sum()) < min_bin:
                    continue
                cx.append(_weighted_median(x[sel], w[sel]))
                cy.append(_weighted_median(y[sel], w[sel]))
                cw.append(float(sel.sum()))
            if len(cx) >= 3:
                cx = np.array(cx)
                cy = np.array(cy)
                cw = np.array(cw)
                order = np.argsort(cx)
                cx, cy, cw = cx[order], cy[order], cw[order]
                keep = np.concatenate([[True], np.diff(cx) > 1e-6])
                cx, cy, cw = cx[keep], cy[keep], cw[keep]
                cy = _pava(cy, cw)
                if bounded and len(cx) < 3:
                    return np.zeros_like(disp), stats
                pred = np.interp(mono, cx, cy, **({"left": 0, "right": 0} if bounded else {}))
                a, b = (np.polyfit(cx, cy, 1) if len(cx) >= 2
                        else (1.0, 0.0))
            elif bounded:
                return np.zeros_like(disp), stats
            else:
                a, b = robust_affine(mono, disp, valid)
                pred = a * mono + b
        else:
            a, b = np.polyfit(x, y, 1, w=w)
            for _ in range(3):
                r = y - (a * x + b)
                med = float(np.median(r))
                mad = float(np.median(np.abs(r - med))) + 1e-6
                keep = np.abs(r - med) < 3.0 * 1.4826 * mad
                if int(keep.sum()) < 50:
                    break
                a, b = np.polyfit(x[keep], y[keep], 1, w=w[keep])
            pred = a * mono + b
            # soft guard: compress the curve if it would clip at nd-1
            p999 = float(np.percentile(pred, 99.5))
            if p999 > nd - 1:
                s = (nd - 1) / p999
                a, b, pred = a * s, b * s, pred * s

    pred = np.clip(pred, 0, nd - 1).astype(np.float32)
    stats.update(a=float(a), b=float(b),
                 saturation=float(np.mean(pred >= nd - 1)))
    zm = pred > 0
    if zm.any():
        stats["z_median_mm"] = float(np.median(fx * baseline_mm / pred[zm]))
    return pred, stats


def left_right_consistency(left, right, max_difference=2.0):
    """Locate left pixels whose reverse match agrees, using pixel disparities."""
    h, w = left.shape
    xs = np.tile(np.arange(w, dtype=np.float32), (h, 1)) - left
    ys = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w))
    reverse = cv2.remap(right, xs, ys, cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return (left > 0) & (reverse < 0) & (np.abs(left + reverse) < max_difference)


def build_disparity(lr, rr, nd, *, speckle_window=200, min_component=100):
    """左目 SGBM + LR 一致性 + speckle/median。

    没有 cv2.ximgproc 时，用 minDisparity=-nd 的第二个 SGBM 代替
    createRightMatcher，LR 检查结果等价，便于在系统 Python（带 ultralytics）
    下直接跑。
    """
    gl = cv2.cvtColor(lr, cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(rr, cv2.COLOR_BGR2GRAY)
    bs = 7
    params = dict(
        minDisparity=0, numDisparities=nd, blockSize=bs,
        P1=8 * 3 * bs * bs, P2=64 * 3 * bs * bs,
        disp12MaxDiff=1, preFilterCap=63, uniquenessRatio=8,
        speckleWindowSize=speckle_window, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    matcher = cv2.StereoSGBM_create(**params)
    dl = matcher.compute(gl, gr)

    dr = None
    if hasattr(cv2, "ximgproc"):
        try:
            rm = cv2.ximgproc.createRightMatcher(matcher)
            dr = rm.compute(gr, gl).astype(np.float32) / 16.0
        except Exception:  # noqa: BLE001
            dr = None
    if dr is None:
        right_params = dict(params)
        right_params["minDisparity"] = -int(nd)
        rm = cv2.StereoSGBM_create(**right_params)
        dr = rm.compute(gr, gl).astype(np.float32) / 16.0

    valid = left_right_consistency(dl.astype(np.float32) / 16.0, dr)

    f = dl.copy()
    f[~valid] = 0
    cv2.filterSpeckles(f, 0, min_component, 2)
    f = cv2.medianBlur(f, 5)
    f[~valid] = 0
    return f.astype(np.float32) / 16.0


def refine_mono(d_mono, d_stereo, valid, nd, sigma=12.0):
    """mono 骨架 + 双目残差平滑场。

    残差只在双目有效像素上统计。用归一化卷积（boxFilter）一次性把空洞
    补成邻近均值，再高斯平滑；比 cv2.inpaint 快几十倍，效果等价甚至更稳。
    """
    res = np.where(valid, d_stereo - d_mono, 0.0).astype(np.float32)
    res = np.clip(res, -16.0, 16.0)
    v = valid.astype(np.float32)
    k = int(max(3, round(sigma * 2) * 2 + 1))
    num = cv2.boxFilter(res * v, -1, (k, k), normalize=False)
    den = cv2.boxFilter(v, -1, (k, k), normalize=False)
    corr = np.where(den > 1e-3, num / np.maximum(den, 1e-6), 0.0)
    corr = cv2.GaussianBlur(corr.astype(np.float32), (0, 0),
                           sigmaX=float(sigma))
    return np.clip(d_mono + corr, 0, nd - 1)


def color_disparity(disp, vmax=DISP_MAX):
    v = np.clip(disp / vmax * 255.0, 0, 255).astype(np.uint8)
    v[disp <= 0] = 0
    return cv2.applyColorMap(v, cv2.COLORMAP_JET)


def split_frame(frame):
    if frame.shape[1] % 2:
        raise SystemExit("expect side-by-side stereo frame")
    eye_w = frame.shape[1] // 2
    return frame[:, :eye_w], frame[:, eye_w:]


def load_frame(path):
    frame = cv2.imread(path)
    if frame is None:
        raise SystemExit("cannot read %s" % path)
    return split_frame(frame)


def capture_frame(cap, frames=1):
    frame = None
    for _ in range(max(1, int(frames))):
        ok, fr = cap.read()
        if ok and fr is not None:
            frame = fr
    if frame is None:
        raise SystemExit("camera opened but no frame was read")
    return frame


def process_pair(left0, right0, mono, work_w, work_h, rect=None, sigma=12.0,
                 m_prior=None, fit_roi=None, fit_mode="linear",
                 fit_z_min=150.0, fit_z_max=1000.0, fit_near_weight=False,
                 min_depth_mm=150.0):
    left = cv2.resize(left0, (work_w, work_h), interpolation=cv2.INTER_AREA)
    right = cv2.resize(right0, (work_w, work_h), interpolation=cv2.INTER_AREA)
    if rect is None:
        rect = cc.build_rectification(work_w, work_h)
    lr = cv2.remap(left, rect["left_map1"], rect["left_map2"], cv2.INTER_LINEAR)
    rr = cv2.remap(right, rect["right_map1"], rect["right_map2"], cv2.INTER_LINEAR)
    return process_rectified_pair(lr, rr, mono, rect, sigma=sigma, m_prior=m_prior,
                                  fit_roi=fit_roi, fit_mode=fit_mode, fit_z_min=fit_z_min,
                                  fit_z_max=fit_z_max, fit_near_weight=fit_near_weight,
                                  min_depth_mm=min_depth_mm)


def process_rectified_pair(lr, rr, mono, rect, sigma=12.0, m_prior=None, fit_roi=None,
                           fit_mode="linear", fit_z_min=150.0, fit_z_max=1000.0,
                           fit_near_weight=False, min_depth_mm=150.0):
    nd = max(16, min(256, cc.disparities_for_min_depth(rect["focal_px"], min_depth_mm)))
    d_stereo = build_disparity(lr, rr, nd)

    if m_prior is None:
        t0 = time.time()
        m = mono.infer(lr)
        t_mono = time.time() - t0
    else:
        m = m_prior
        t_mono = 0.0
    valid = d_stereo > 0

    if fit_mode != "linear" or fit_roi is not None or fit_near_weight:
        d_mono, fit_stats = fit_mono_disparity(
            m, d_stereo, valid, nd, rect["focal_px"], rect["baseline_mm"],
            roi=fit_roi, z_min_mm=fit_z_min, z_max_mm=fit_z_max,
            mode=fit_mode, near_weight=fit_near_weight)
        a, b = fit_stats["a"], fit_stats["b"]
    else:
        a, b = robust_affine(m, d_stereo, valid)
        d_mono = np.clip(a * m + b, 0, nd - 1)
        zm = d_mono > 0
        fit_stats = dict(
            mode="linear", n_fit=int(valid.sum()), n_valid=int(valid.sum()),
            a=float(a), b=float(b), saturation=float(np.mean(d_mono >= nd - 1)),
            z_median_mm=(float(np.median(rect["focal_px"] * rect["baseline_mm"]
                                         / d_mono[zm])) if zm.any() else 0.0))

    d_refined = refine_mono(d_mono, d_stereo, valid, nd, sigma=sigma)
    # Interpolate the monocular prior between measured stereo anchors only.
    d_filled, _ = fit_mono_disparity(
        m, d_stereo, valid, nd, rect["focal_px"], rect["baseline_mm"],
        roi=fit_roi, z_min_mm=max(fit_z_min, min_depth_mm), z_max_mm=fit_z_max,
        mode="monotone", near_weight=True, bounded=True)
    d_fused = np.where(valid, d_stereo, d_filled)

    return dict(left=lr, right=rr, rect=rect, nd=nd,
                d_stereo=d_stereo, d_mono=d_mono,
                d_fused=d_fused, d_refined=d_refined,
                valid=valid, a=a, b=b, t_mono=t_mono, m=m,
                fit_stats=fit_stats)


def fit_panel(img, w=PANEL_W, h=PANEL_H):
    ih, iw = img.shape[:2]
    s = min(w / float(iw), h / float(ih))
    nw, nh = max(1, int(round(iw * s))), max(1, int(round(ih * s)))
    out = np.zeros((h, w, 3), np.uint8)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh),
                                             interpolation=cv2.INTER_AREA)
    return out


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (min(PANEL_W, len(text) * 10 + 12), 24), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (0, 255, 0), 1, cv2.LINE_AA)
    return out


def make_canvas(res, fps=0.0):
    panels = [
        (res["left"], "left"),
        (color_disparity(res["d_stereo"]), "SGBM stereo"),
        (color_disparity(res["d_mono"]), "mono prior"),
        (color_disparity(res["d_fused"]), "fused"),
        (color_disparity(res["d_refined"]), "refined (mono + stereo corr.)"),
    ]
    canvas = np.hstack([label(fit_panel(img), text) for img, text in panels])
    info = ("%dx%d | stereo valid %.0f%% | mono %.0f ms | %.1f fps | "
            "a=%.3f b=%.2f | q quit"
            % (res["left"].shape[1], res["left"].shape[0],
               res["valid"].mean() * 100, res["t_mono"] * 1000,
               fps, res["a"], res["b"]))
    cv2.rectangle(canvas, (0, canvas.shape[0] - 24),
                  (canvas.shape[1], canvas.shape[0]), (0, 0, 0), -1)
    cv2.putText(canvas, info, (8, canvas.shape[0] - 7),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
    return canvas


def cloud_from_disp(disp, color, q, z_min=200.0, z_max=6000.0, voxel=2.0):
    pts = cv2.reprojectImageTo3D(disp, q, handleMissingValues=True)
    pts = np.nan_to_num(pts, nan=0.0, posinf=0.0, neginf=0.0)
    z = pts[..., 2]
    keep = (disp > 0) & (z > z_min) & (z < z_max)
    p = pts[keep]
    c = color[keep].reshape(-1, 3)
    return cu.voxel_downsample(p, c, voxel)


def save_result(res, canvas, stamp=None):
    stamp = stamp or time.strftime("%Y%m%d_%H%M%S")
    shot = os.path.join(OUT, "mono_fusion_%s.jpg" % stamp)
    cv2.imwrite(shot, canvas)
    paths = [shot]
    for name, disp in (("stereo", res["d_stereo"]),
                       ("fused", res["d_fused"]),
                       ("refined", res["d_refined"])):
        pts, cols = cloud_from_disp(disp, res["left"], res["rect"]["Q"])
        ply = os.path.join(OUT, "cloud_%s_%s.ply" % (name, stamp))
        save_ply(ply, pts, cols)
        paths.append(ply)
        print("saved %-8s %d pts  %s" % (name, len(pts), ply))
    print("saved", shot)
    return paths


class RosStereoPublisher:
    """Publish the rectified left image, metric depth and intrinsics.

    Lets the interactive web UI own ``/dev/video0`` while the ROS grasp
    bridge consumes the same frames, instead of running two processes that
    fight over the camera.
    """

    def __init__(self, frame_id="camera_optical",
                 rgb_topic="/stereo/left/image_raw",
                 depth_topic="/stereo/depth",
                 info_topic="/stereo/left/camera_info",
                 depth_stereo_topic="/stereo/depth_stereo",
                 right_topic="/stereo/right/image_raw",
                 right_info_topic="/stereo/right/camera_info"):
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CameraInfo, Image

        self._rclpy = rclpy
        self._Image = Image
        self._CameraInfo = CameraInfo
        rclpy.init()
        self.node = Node("stereo_camera")
        qos = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                         reliability=ReliabilityPolicy.BEST_EFFORT)
        self.frame_id = frame_id
        self.rgb_pub = self.node.create_publisher(Image, rgb_topic, qos)
        self.depth_pub = self.node.create_publisher(Image, depth_topic, qos)
        self.info_pub = self.node.create_publisher(CameraInfo, info_topic, qos)
        self.depth_stereo_pub = self.node.create_publisher(
            Image, depth_stereo_topic, qos)
        self.right_pub = self.node.create_publisher(Image, right_topic, qos)
        self.right_info_pub = self.node.create_publisher(
            CameraInfo, right_info_topic, qos)

    def _image_msg(self, img, stamp, encoding):
        msg = self._Image()
        msg.header.stamp = stamp
        msg.header.frame_id = self.frame_id
        msg.height, msg.width = img.shape[:2]
        msg.encoding = encoding
        msg.is_bigendian = 0
        ch = 3 if encoding == "bgr8" else 1
        msg.step = msg.width * 4 if encoding == "32fc1" else msg.width * ch
        msg.data = np.ascontiguousarray(img).tobytes()
        return msg

    def _info_msg(self, stamp, width, height, p):
        info = self._CameraInfo()
        info.header.stamp = stamp
        info.header.frame_id = self.frame_id
        info.width, info.height = width, height
        info.distortion_model = "plumb_bob"
        info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        pp = np.asarray(p, dtype=np.float64).reshape(3, 4)
        info.k = [float(v) for v in pp[:3, :3].reshape(-1)]
        info.p = [float(v) for v in pp.reshape(-1)]
        return info

    def publish(self, rgb, depth_m, k, depth_stereo_m=None,
                right=None, right_p=None):
        stamp = self.node.get_clock().now().to_msg()
        msg = self._image_msg(rgb, stamp, "bgr8")
        self.rgb_pub.publish(msg)

        dmsg = self._image_msg(
            np.ascontiguousarray(depth_m, dtype=np.float32), stamp, "32fc1")
        self.depth_pub.publish(dmsg)

        info = self._info_msg(stamp, dmsg.width, dmsg.height, k)
        self.info_pub.publish(info)

        if depth_stereo_m is not None:
            smsg = self._image_msg(
                np.ascontiguousarray(depth_stereo_m, dtype=np.float32),
                stamp, "32fc1")
            self.depth_stereo_pub.publish(smsg)

        if right is not None:
            rmsg = self._image_msg(right, stamp, "bgr8")
            self.right_pub.publish(rmsg)
            if right_p is not None:
                self.right_info_pub.publish(
                    self._info_msg(stamp, rmsg.width, rmsg.height, right_p))

    def shutdown(self):
        try:
            self.node.destroy_node()
        finally:
            if self._rclpy.ok():
                self._rclpy.shutdown()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="", help="左右拼接的双目图")
    ap.add_argument("--camera", action="store_true", help="抓一帧")
    ap.add_argument("--live", action="store_true", help="实时处理")
    ap.add_argument("--stream", action="store_true",
                    help="开启 MJPEG 网页实时流（浏览器访问 http://<ip>:<port>/）")
    ap.add_argument("--web", action="store_true",
                    help="交互测量网页：点击测深度、两点测距、类无关分割")
    ap.add_argument("--yolo", default=os.path.join(
        BASE, "..", "yolo", "yolo11n-seg.pt"),
        help="YOLO 分割权重（.pt）；不存在或 ultralytics 缺失时自动禁用")
    ap.add_argument("--segmenter", default="yolo",
                    choices=("yolo", "fastsam", "none"),
                    help="网页分割后端：fastsam = 类无关全分割（未知物体）")
    ap.add_argument("--no-exclude-gripper", dest="exclude_gripper",
                    action="store_false", default=True,
                    help="web 抓取检测时不要屏蔽腕部夹爪区域（默认屏蔽）")
    ap.add_argument("--gripper-roi", default="0.50,0.68,1.00,1.00",
                    help="夹爪排除区域 x0,y0,x1,y1（归一化 0-1 或像素）；"
                         "腕部 eye-in-hand 相机中夹爪固定在画面右下角")
    ap.add_argument("--no-drop-border", dest="drop_border",
                    action="store_false", default=True,
                    help="不要丢弃接触画面边缘的分割（默认丢弃：夹爪/背景/被裁物体）")
    ap.add_argument("--fastsam", default=os.path.join(
        BASE, "..", "yolo", "FastSAM-s.pt"),
        help="FastSAM 权重路径（--segmenter fastsam）")
    ap.add_argument("--yolo-every", type=int, default=6,
                    help="每 N 帧跑一次分割（越大越省算力）")
    ap.add_argument("--conf", type=float, default=0.35, help="YOLO 置信度阈值")
    ap.add_argument("--imgsz", type=int, default=640, help="YOLO 输入尺寸")
    ap.add_argument("--device", default="cpu", help="YOLO 设备：cpu 或 0")
    ap.add_argument("--no-masks", action="store_true", help="网页默认不画分割掩码")
    ap.add_argument("--depth-min", type=float, default=200.0,
                    help="深度图伪彩色下限 mm（默认 200 = 0.2 m）")
    ap.add_argument("--depth-max", type=float, default=1000.0,
                    help="深度图伪彩色上限 mm（默认 1000 = 1 m）")
    ap.add_argument("--port", type=int, default=8080, help="网页/MJPEG 端口")
    ap.add_argument("--quality", type=int, default=80, help="MJPEG 画质 1-100")
    ap.add_argument("--record", default="", help="可选：同时录制 mp4")
    ap.add_argument("--frames", type=int, default=30, help="抓帧前丢弃的帧数")
    ap.add_argument("--save-raw", default="", help="保存抓到的原始双目帧")
    ap.add_argument("--show", action="store_true", help="打开本地 OpenCV 窗口")
    ap.add_argument("--profile", choices=("fast", "balanced", "quality"),
                    default="balanced",
                    help="实时预设：fast=640/高帧率，balanced=960/均衡，"
                         "quality=960/最强连续性")
    ap.add_argument("--width", type=int, default=0, help="覆盖 profile 的工作宽度")
    ap.add_argument("--mono-size", type=int, default=0,
                    help="单目模型输入长边（14 的倍数），越大越清晰越慢")
    ap.add_argument("--mono-every", type=int, default=0,
                    help="每 N 帧跑一次单目；其余帧复用上一帧先验")
    ap.add_argument("--threads", type=int, default=0, help="OpenCV 线程数")
    ap.add_argument("--sigma", type=float,
                    default=float(os.environ.get("MONO_REFINE_SIGMA", "12.0")),
                    help="refined 双目残差平滑尺度（越大越平滑，只保留低频米制校正）")
    ap.add_argument("--stereo-min-depth", type=float, default=150.0,
                    help="最近工作距离（mm）；决定 SGBM 视差范围，"
                         "0.15 m 需要 960 px 下约 240 个视差")
    ap.add_argument("--fit-mode", default="monotone",
                    choices=("linear", "monotone"),
                    help="mono->disparity 拟合：monotone 按 mono 分桶 + PAVA，"
                         "近距离不饱和；linear 为旧全图线性拟合")
    ap.add_argument("--fit-z-min", type=float, default=150.0,
                    help="只用这个距离内的双目点拟合 mono（mm）")
    ap.add_argument("--fit-z-max", type=float, default=1000.0,
                    help="只用这个距离内的双目点拟合 mono（mm）")
    ap.add_argument("--ros", action="store_true",
                    help="同时发布 ROS 2 话题（/stereo/left/image_raw、"
                         "/stereo/depth、/stereo/left/camera_info）")
    ap.add_argument("--ros-frame", default="camera_optical",
                    help="ROS 图像 frame_id（默认 camera_optical）")
    ap.add_argument("--ros-rgb-topic", default="/stereo/left/image_raw")
    ap.add_argument("--ros-depth-topic", default="/stereo/depth")
    ap.add_argument("--ros-info-topic", default="/stereo/left/camera_info")
    ap.add_argument("--no-near-weight", dest="near_weight",
                    action="store_false", default=True,
                    help="关闭近距离加权")
    ap.add_argument("--model", default=os.environ.get(
        "MONO_MODEL", os.path.join(BASE, "models", "depth_anything_v2_small.onnx")))
    args = ap.parse_args()

    # profile 预设：width / 单目输入长边 / 单目跳帧 / OpenCV 线程
    # 实测（桌面有 VS Code/飞书等负载时）：
    #   fast     ~13 fps，1px@1m ≈ 44 mm
    #   balanced ~9  fps，1px@1m ≈ 36 mm
    #   quality  ~4  fps，1px@1m ≈ 30 mm
    presets = {
        "fast":     dict(width=640, mono_size=308, mono_every=2, threads=8),
        "balanced": dict(width=800, mono_size=378, mono_every=2, threads=12),
        "quality":  dict(width=960, mono_size=518, mono_every=1, threads=16),
    }
    preset = presets[args.profile]
    mono_explicit = args.mono_size > 0
    if args.width <= 0:
        args.width = preset["width"]
    if args.mono_size <= 0:
        args.mono_size = preset["mono_size"]
    # 单帧/抓拍不赶时间，单目默认用最高精度
    if not (args.live or args.stream or args.web) and not mono_explicit:
        args.mono_size = 518
    if args.mono_every <= 0:
        args.mono_every = preset["mono_every"]
    if args.threads <= 0:
        args.threads = preset["threads"]
    cv2.setNumThreads(args.threads)
    print("profile=%s  width=%d  mono_size=%d  mono_every=%d  threads=%d"
          % (args.profile, args.width, args.mono_size,
             args.mono_every, args.threads), flush=True)

    mono = MonoDepth(args.model, side=args.mono_size)

    if args.live or args.stream or args.web:
        cap = cc.open_capture()
        work_w = args.width
        work_h = int(round(work_w * 1080 / 1920.0))
        rect = cc.build_rectification(work_w, work_h)
        ros_pub = None
        if args.ros:
            ros_pub = RosStereoPublisher(
                frame_id=args.ros_frame,
                rgb_topic=args.ros_rgb_topic,
                depth_topic=args.ros_depth_topic,
                info_topic=args.ros_info_topic)
            print("ROS: %s + %s -> %s" % (
                args.ros_rgb_topic, args.ros_depth_topic, args.ros_frame),
                flush=True)
        writer = None
        fps_t, fps_n, fps = time.time(), 0, 0.0
        do_show = args.show or not (args.stream or args.web or args.record)
        stream = None
        server = None
        m_cache = None
        frame_idx = 0
        gripper_roi = None
        if args.gripper_roi:
            try:
                gripper_roi = [float(v) for v in args.gripper_roi.split(",")]
            except ValueError:
                raise SystemExit("--gripper-roi expects x0,y0,x1,y1")
            if len(gripper_roi) != 4:
                raise SystemExit("--gripper-roi expects x0,y0,x1,y1")
        if args.web:
            from web_measure import MeasureServer
            server = MeasureServer(
                port=args.port, yolo_path=(
                    args.fastsam if args.segmenter == "fastsam"
                    else args.yolo),
                conf=args.conf, imgsz=args.imgsz, device=args.device,
                yolo_every=args.yolo_every, overlay=not args.no_masks,
                depth_min=args.depth_min, depth_max=args.depth_max,
                segmenter=args.segmenter,
                exclude_gripper=args.exclude_gripper,
                gripper_roi=gripper_roi,
                drop_border=args.drop_border)
            server.start()
            print("web UI: http://<本机IP>:%d/  (Ctrl+C 退出)" % args.port,
                  flush=True)
        elif args.stream:
            stream = MjpegStream(args.port, args.quality)
            port = stream.start()
            print("MJPEG stream: http://<本机IP>:%d/  (Ctrl+C 退出)" % port,
                  flush=True)
        if do_show:
            cv2.namedWindow("mono fusion", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("mono fusion", PANEL_W * 5, PANEL_H)
        print("live: %dx%d, model=%s" % (work_w, work_h, args.model), flush=True)
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                if server is not None and server.frozen:
                    continue
                left0, right0 = split_frame(frame)
                reuse = (m_cache is not None and
                         frame_idx % max(1, args.mono_every) != 0)
                res = process_pair(left0, right0, mono, work_w, work_h, rect,
                                   sigma=args.sigma,
                                   m_prior=m_cache if reuse else None,
                                   fit_mode=args.fit_mode,
                                   fit_z_min=args.fit_z_min,
                                   fit_z_max=args.fit_z_max,
                                   fit_near_weight=args.near_weight,
                                   min_depth_mm=args.stereo_min_depth)
                m_cache = res["m"]
                if ros_pub is not None:
                    disp = (res["d_fused"] if mono is not None
                            else res["d_stereo"])
                    depth_m = np.zeros(disp.shape, np.float32)
                    okd = disp > 0.1
                    depth_m[okd] = (
                        rect["focal_px"] * rect["baseline_mm"]
                        / disp[okd]) / 1000.0
                    dstr = res["d_stereo"]
                    depth_s = np.zeros(dstr.shape, np.float32)
                    oks = dstr > 0.1
                    depth_s[oks] = (
                        rect["focal_px"] * rect["baseline_mm"]
                        / dstr[oks]) / 1000.0
                    # ROS CameraInfo P is in pixels; the proven stereo node
                    # expects the translation column in metres, while our
                    # rectification matrices come from a millimetre calibration.
                    right_p = rect["P2"][:3, :4].copy()
                    right_p[:, 3] /= 1000.0
                    ros_pub.publish(
                        res["left"], depth_m, rect["P1"][:3, :4],
                        depth_stereo_m=depth_s, right=res["right"],
                        right_p=right_p)
                frame_idx += 1
                fps_n += 1
                if time.time() - fps_t >= 1.0:
                    fps = fps_n / (time.time() - fps_t)
                    fps_t, fps_n = time.time(), 0
                    print("fps %.1f | stereo valid %.0f%% | mono %s"
                          % (fps, res["valid"].mean() * 100,
                             "reuse" if reuse else "%.0f ms" % (res["t_mono"] * 1000)),
                          flush=True)
                if server is not None:
                    server.update(res["left"], res, fps)
                canvas = make_canvas(res, fps)
                if writer is None and args.record:
                    h, w = canvas.shape[:2]
                    writer = cv2.VideoWriter(
                        args.record, cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
                if writer is not None:
                    writer.write(canvas)
                if stream is not None:
                    stream.publish(canvas)
                if do_show:
                    cv2.imshow("mono fusion", canvas)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        break
                    if key == ord("s"):
                        save_result(res, canvas)
        except KeyboardInterrupt:
            print("\nstopped", flush=True)
        finally:
            cap.release()
            if ros_pub is not None:
                ros_pub.shutdown()
            if writer is not None:
                writer.release()
            if stream is not None:
                stream.stop()
            if server is not None:
                server.stop()
            if do_show:
                cv2.destroyAllWindows()
        return

    if args.camera:
        cap = cc.open_capture()
        try:
            raw = capture_frame(cap, args.frames)
        finally:
            cap.release()
        if args.save_raw:
            cv2.imwrite(args.save_raw, raw)
            print("saved raw", args.save_raw)
        left0, right0 = split_frame(raw)
    elif args.image:
        left0, right0 = load_frame(args.image)
    else:
        raise SystemExit("use --image <file>, --camera or --live")

    eye_w, eye_h = left0.shape[1], left0.shape[0]
    work_w = args.width or int(os.environ.get("DEPTH_W", min(eye_w, 960)))
    work_h = int(round(work_w * eye_h / float(eye_w)))
    res = process_pair(left0, right0, mono, work_w, work_h, sigma=args.sigma,
                       fit_mode=args.fit_mode, fit_z_min=args.fit_z_min,
                       fit_z_max=args.fit_z_max,
                       fit_near_weight=args.near_weight,
                       min_depth_mm=args.stereo_min_depth)
    canvas = make_canvas(res)
    if args.show:
        cv2.namedWindow("mono fusion", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("mono fusion", PANEL_W * 5, PANEL_H)
        cv2.imshow("mono fusion", canvas)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    save_result(res, canvas)


if __name__ == "__main__":
    main()
