# -*- coding: utf-8 -*-
"""双目融合视图与中心坐标系工具。

左右目校正后，真实共视区域是两幅校正图的交集。把左右目各自按
半视差平移，就能在左右目中点（融合相机中心）合成一幅视图：

    左目像素  u_l -> 中心视图 u_c = u_l - d/2
    右目像素  u_r -> 中心视图 u_c = u_r + d/2

其中 d = u_l - u_r 是左目视差（px）。融合图只保留 d>0 且落在
overlap ROI 内的像素，深度/点云使用 camera_config.Q_center。
"""
import cv2
import numpy as np


def roi_mask(shape, roi):
    """由 (x, y, w, h) 生成布尔掩码。"""
    h, w = shape[:2]
    mask = np.zeros((h, w), np.uint8)
    if roi is None:
        mask[:] = 1
        return mask.astype(bool)
    x, y, rw, rh = (int(v) for v in roi)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + rw), min(h, y + rh)
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = 1
    return mask.astype(bool)


def fuse_center(left_rect, right_rect, disp_px, roi=None, min_valid=0.0,
                disp_warp=None):
    """把左右目校正图融合到左右目中点。

    参数
    ----
    left_rect, right_rect : 校正后的 BGR 图
    disp_px : 左目视差（float32，无效为 0 或负数）
    roi : 公共视场 (x, y, w, h)，None 表示全图
    min_valid : 融合像素占两目权重的最低比例，0 表示不限制

    返回
    ----
    fused : 中心视图 BGR
    overlap : 左右目都有效的掩码
    valid_l, valid_r : 单目有效掩码（供调试）
    """
    h, w = disp_px.shape
    d = disp_px.astype(np.float32, copy=False)
    dw = d if disp_warp is None else disp_warp.astype(np.float32, copy=False)
    xs = np.arange(w, dtype=np.float32)[None, :].repeat(h, axis=0)
    ys = np.arange(h, dtype=np.float32)[:, None].repeat(w, axis=1)

    # 目标中心像素 -> 左/右目源像素（disp_warp 只用于显示补洞）
    map_l = xs + dw * 0.5
    map_r = xs - dw * 0.5
    left_w = cv2.remap(left_rect, map_l, ys, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    right_w = cv2.remap(right_rect, map_r, ys, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

    mask = roi_mask((h, w), roi)
    base = (dw > 0) & mask
    valid_l = base & (map_l >= 0) & (map_l < w - 1)
    valid_r = base & (map_r >= 0) & (map_r < w - 1)
    overlap = valid_l & valid_r

    # 以左目为基准搬到中心，右目只补左目看不到的边缘；
    # 不做平均，避免视差误差造成的重影。
    fused = left_w.astype(np.float32)
    fill = (~valid_l) & valid_r
    fused[fill] = right_w[fill]
    fused[~(valid_l | valid_r)] = 0
    return fused.astype(np.uint8), overlap, valid_l, valid_r


def crop_roi(img, roi):
    """按 (x, y, w, h) 裁剪；roi 为 None 时原样返回。"""
    if roi is None:
        return img
    x, y, w, h = (int(v) for v in roi)
    return img[max(0, y):y + h, max(0, x):x + w]


def render_cloud(pts_mm, colors_bgr, width, height,
                 yaw=0.55, pitch=0.25, zoom=1.0):
    """轻量轨道相机渲染，用于四视图里的点云预览。"""
    img = np.zeros((height, width, 3), np.uint8)
    if pts_mm is None or len(pts_mm) == 0:
        cv2.putText(img, "no valid points", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return img

    pts = np.asarray(pts_mm, np.float32)
    col = np.asarray(colors_bgr, np.uint8)
    lo = np.percentile(pts, 2, axis=0)
    hi = np.percentile(pts, 98, axis=0)
    center = (lo + hi) * 0.5
    radius = max(float(np.linalg.norm(hi - lo)) * 0.5, 300.0)

    c = pts - center
    cy, sy = np.cos(yaw), np.sin(yaw)
    x = c[:, 0] * cy + c[:, 2] * sy
    z = -c[:, 0] * sy + c[:, 2] * cy
    y = c[:, 1]
    cp, sp = np.cos(pitch), np.sin(pitch)
    y2 = y * cp - z * sp
    z2 = y * sp + z * cp
    zc = z2 + radius * 1.6 / max(zoom, 1e-3)

    ok = zc > 50.0
    if not ok.any():
        return img
    fpx = float(width)
    u = fpx * x[ok] / zc[ok] + width * 0.5
    v = fpx * y2[ok] / zc[ok] + height * 0.5
    ui = np.rint(u).astype(np.int32)
    vi = np.rint(v).astype(np.int32)
    cc = np.clip(col[ok].astype(np.float32) * 1.2, 0, 255).astype(np.uint8)
    zz = zc[ok]
    order = np.argsort(-zz)
    ui, vi, cc = ui[order], vi[order], cc[order]
    inside = (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
    img[vi[inside], ui[inside]] = cc[inside]
    return img


def center_preview(disp_px, q_center, color, roi=None,
                   z_min=200.0, z_max=6000.0, step=4):
    """视差 -> 融合中心坐标系点云，返回 (pts, colors)。"""
    pts = cv2.reprojectImageTo3D(disp_px, q_center, handleMissingValues=True)
    pts = np.nan_to_num(pts, nan=0.0, posinf=0.0, neginf=0.0)
    z = pts[..., 2]
    mask = roi_mask(disp_px.shape, roi)
    valid = (disp_px > 0) & mask & (z > z_min) & (z < z_max)
    sl = (slice(None, None, step), slice(None, None, step))
    p = pts[sl][valid[sl]]
    c = color[sl][valid[sl]]
    return p.astype(np.float32), c.reshape(-1, 3)