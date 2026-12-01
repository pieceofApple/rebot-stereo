# -*- coding: utf-8 -*-
"""点云后处理：飞点剔除、体素下采样、统计/半径离群点去除。"""
import cv2
import numpy as np

try:
    from scipy.spatial import cKDTree
except Exception:  # pragma: no cover
    cKDTree = None


def remove_flying_pixels(disp, z, rel=0.01, abs_mm=3.0, ksize=5):
    """去掉深度不连续处的飞点：和 5x5 邻域中值差太多的像素。"""
    valid = disp > 0
    if not valid.any():
        return valid
    zmed = cv2.medianBlur(z.astype(np.float32), ksize)
    thr = np.maximum(float(abs_mm), float(rel) * np.abs(z))
    keep = ~(valid & (np.abs(z - zmed) > thr))
    return keep & valid


def voxel_downsample(pts, cols, voxel_mm=2.0):
    """按体素取平均，返回 (pts, cols)。"""
    pts = np.asarray(pts, np.float32)
    cols = np.asarray(cols, np.uint8)
    if len(pts) == 0 or voxel_mm <= 0:
        return pts, cols
    keys = np.floor(pts / float(voxel_mm)).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    n = int(inv.max()) + 1
    cnt = np.bincount(inv).astype(np.float32)
    out = np.empty((n, 3), np.float32)
    oc = np.empty((n, 3), np.float32)
    for k in range(3):
        out[:, k] = np.bincount(inv, weights=pts[:, k]) / cnt
        oc[:, k] = np.bincount(inv, weights=cols[:, k].astype(np.float32)) / cnt
    return out, np.clip(oc, 0, 255).astype(np.uint8)


def remove_statistical_outlier(pts, cols, k=8, std_ratio=2.0):
    """统计离群点：到 k 个近邻的平均距离超过 mean + std_ratio*std 的点。"""
    pts = np.asarray(pts, np.float32)
    cols = np.asarray(cols, np.uint8)
    if cKDTree is None or len(pts) <= k + 1:
        return pts, cols
    tree = cKDTree(pts)
    dist, _ = tree.query(pts, k=k + 1)
    mean = dist[:, 1:].mean(axis=1)
    thr = float(mean.mean() + std_ratio * mean.std())
    keep = mean <= thr
    return pts[keep], cols[keep]


def remove_radius_outlier(pts, cols, radius_mm=6.0, min_neighbors=4):
    """半径离群点：半径内邻居少于 min_neighbors 的点。"""
    pts = np.asarray(pts, np.float32)
    cols = np.asarray(cols, np.uint8)
    if cKDTree is None or len(pts) == 0:
        return pts, cols
    tree = cKDTree(pts)
    try:
        counts = tree.query_ball_point(pts, float(radius_mm), return_length=True) - 1
    except TypeError:
        counts = np.array([len(tree.query_ball_point(p, radius_mm)) - 1 for p in pts])
    keep = counts >= int(min_neighbors)
    return pts[keep], cols[keep]


def clean_cloud(pts, cols, voxel_mm=0.0, sor_k=8, sor_std=2.0,
                radius_mm=0.0, min_neighbors=4):
    """保存前的点云清理：可选体素下采样 + 统计 + 半径离群点。"""
    pts, cols = np.asarray(pts, np.float32), np.asarray(cols, np.uint8)
    if voxel_mm and voxel_mm > 0:
        pts, cols = voxel_downsample(pts, cols, voxel_mm)
    if sor_k and sor_k > 0:
        pts, cols = remove_statistical_outlier(pts, cols, sor_k, sor_std)
    if radius_mm and radius_mm > 0:
        pts, cols = remove_radius_outlier(pts, cols, radius_mm, min_neighbors)
    return pts, cols