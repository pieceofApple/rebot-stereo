# -*- coding: utf-8 -*-
"""HGGD inference core (CPU / ONNX-friendly reimplementation of the host side).

Only the four network definitions are taken from THU-VCLab/HGGD (MIT).
The host-side logic (2D decode, region aggregation, 6D decode) is rewritten
here with explicit camera intrinsics, so it runs on ARM/CPU without
pytorch3d / cupoch.

Reference: Chen et al., "Efficient Heatmap-Guided 6-Dof Grasp Detection in
Cluttered Scenes", RA-L 2023.  https://github.com/THU-VCLab/HGGD
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from vendor.hggd_models.anchornet import AnchorNetOriginal          # noqa: E402
from vendor.hggd_models.localgraspnet import LocalNetOriginal, PointMultiGraspNet  # noqa: E402
from vendor.hggd_models.pointnet import PointNetfeat                # noqa: E402

ANCHOR_K = 6          # in-plane rotation anchors
ANCHOR_N = 7          # gamma / beta anchors
ANCHOR_W = 50.0       # grasp width anchor (model pixels)
ANCHOR_Z = 20.0       # grasp depth anchor (mm)
GRID = 8              # centre grid
RATIO = 8             # attribute heat-map downsample
FEAT_DIM = 128


class HGGD:
    """Loaded HGGD models + camera intrinsics."""

    def __init__(self, checkpoint: str, device: str = "cpu"):
        self.device = torch.device(device)
        ck = torch.load(checkpoint, map_location=self.device, weights_only=False)

        self.anchor_model = AnchorNetOriginal(
            feature_dim=FEAT_DIM, ratio=RATIO, anchor_k=ANCHOR_K,
            in_dim=4, mode="34").to(self.device)
        ori_local = LocalNetOriginal(
            info_size=3, k_cls=ANCHOR_N ** 2, feature_len=3).to(self.device)
        ori_local.load_state_dict(ck["local"])
        self.pointnet = ori_local.pointnet
        self.localnet = PointMultiGraspNet(
            info_size=3, k_cls=ANCHOR_N ** 2).to(self.device)
        self.localnet.load_state_dict(
            {k: v for k, v in ori_local.state_dict().items()
             if not k.startswith("pointnet.")})

        self.anchor_model.load_state_dict(ck["anchor"])

        for m in (self.anchor_model, self.pointnet, self.localnet):
            m.eval()

        self.gamma = ck["gamma"].float()   # normalised anchors in [-1, 1]
        self.beta = ck["beta"].float()

    # ------------------------------------------------------------------ #
    # preprocessing
    # ------------------------------------------------------------------ #
    @staticmethod
    def preprocess(rgb_bgr: np.ndarray, depth_mm: np.ndarray,
                   size=(320, 160), depth_scale: float = 1.0,
                   depth_clip_mm: float = 1000.0):
        """Replicates the official demo preprocessing.

        The network sees a *transposed* image: tensor H is the original image
        width, tensor W is the original image height.  depth is millimetres,
        clipped, /1000, then mean-centred to [-1, 1].
        """
        h0, w0 = depth_mm.shape
        iw, ih = size

        rgb = rgb_bgr[:, :, ::-1].astype(np.float32) / 255.0     # RGB
        rgb_t = np.transpose(rgb, (1, 0, 2))                     # (W0, H0, 3)
        rgb_m = np.ascontiguousarray(rgb_t)
        # cv2.resize dsize is (width, height) -> output (IW, IH)
        rgb_m = _resize(rgb_m, (ih, iw))

        d = np.clip(depth_mm.astype(np.float32) * depth_scale, 0, depth_clip_mm)
        d = _resize(np.ascontiguousarray(d.T), (ih, iw),
                    interpolation="nearest") / 1000.0
        d = np.clip(d - d.mean(), -1, 1)

        x = np.concatenate([d[None], rgb_m.transpose(2, 0, 1)], axis=0)[None]
        return torch.from_numpy(x).float()

    # ------------------------------------------------------------------ #
    # 2D grasp heat-map
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def forward_2d(self, x: torch.Tensor):
        x = x.to(self.device)
        (loc, cls, theta, depth, width), feats = self.anchor_model(x)
        return loc, cls, theta, depth, width, feats

    @staticmethod
    def decode_2d(loc, cls, th_off, dp_off, wd_off,
                  center_num=64, sigma=10.0, nms_px=GRID,
                  score_thr=0.01, rotation_num=1, mask=None):
        """Mirror of anchor_output_process + select_2d_center + jit_detect_2d.

        ``mask`` is an optional boolean map in *model* coordinates
        (320 x 160, rows = image x).  Masked pixels are removed from the
        heat-map before centre sampling (used for the person mask).
        """
        import cv2
        loc = torch.clamp(torch.sigmoid(loc), 1e-4, 1 - 1e-4)
        loc_np = cv2.GaussianBlur(loc[0, 0].cpu().numpy(), (9, 9), sigma)
        if mask is not None:
            loc_np = loc_np.copy()
            loc_np[mask] = 0.0

        cls_np = torch.clamp(torch.sigmoid(cls), 1e-4, 1 - 1e-4)[0].cpu().numpy()
        th = th_off[0].clamp(-0.5, 0.5).cpu().numpy()
        dp = dp_off[0].clamp(-0.5, 0.5).cpu().numpy()
        wd = wd_off[0].clamp(-1, 1).cpu().numpy()

        h, w = loc_np.shape
        gh, gw = h // GRID, w // GRID
        heat = loc_np[:gh * GRID, :gw * GRID].reshape(gh, GRID, gw, GRID)
        heat = heat.max(axis=(1, 3))
        k = min(center_num, heat.size)
        order = np.argsort(heat.ravel())[::-1][:k]

        centers = []
        for flat in order:
            gy, gx = divmod(int(flat), gw)
            y0, y1 = gy * GRID, (gy + 1) * GRID
            x0, x1 = gx * GRID, (gx + 1) * GRID
            sub = loc_np[y0:y1, x0:x1]
            dy, dx = np.unravel_index(int(np.argmax(sub)), sub.shape)
            centers.append((y0 + int(dy), x0 + int(dx)))

        grasps = []
        for (r, c) in centers:
            score = float(loc_np[r, c])
            if score < score_thr:
                continue
            gr, gc = r // GRID, c // GRID
            q = cls_np[:, gr, gc]
            for a in np.argsort(q)[::-1][:rotation_num]:
                a = int(a)
                theta = (math.pi / ANCHOR_K) * (a + th[a, gr, gc] + 0.5) - math.pi / 2
                dd = float(dp[a, gr, gc]) * ANCHOR_Z * 2.0
                w_px = float(ANCHOR_W * math.exp(wd[a, gr, gc]))

                new = True
                for g in grasps:
                    if (math.hypot(g["r"] - r, g["c"] - c) < nms_px and
                            abs(_ang_diff(g["theta"], theta)) < math.pi / 6):
                        new = False
                        break
                if new:
                    grasps.append(dict(r=r, c=c, theta=theta, depth_delta=dd,
                                       width_px=w_px, score=score))
                if len(grasps) >= center_num:
                    break
            if len(grasps) >= center_num:
                break
        return grasps

    # ------------------------------------------------------------------ #
    # point cloud / region aggregation
    # ------------------------------------------------------------------ #
    @staticmethod
    def make_cloud(depth_mm: np.ndarray, K: np.ndarray):
        """Left-camera cloud in metres + per-point pixel coordinates."""
        h, w = depth_mm.shape
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        v, u = np.mgrid[0:h, 0:w]
        z = depth_mm.astype(np.float32) / 1000.0
        valid = z > 0
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        pts = np.stack([x, y, z], axis=-1)[valid]
        uv = np.stack([u[valid], v[valid]], axis=-1)
        return pts.astype(np.float32), uv.astype(np.int32)

    @staticmethod
    def lift_pixel(x: float, y: float, z_mm: float, K: np.ndarray):
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        z = z_mm / 1000.0
        return np.array([(x - cx) * z / fx, (y - cy) * z / fy, z], np.float32)

    def _features_at(self, feats: torch.Tensor, uv: np.ndarray,
                     orig_size, model_size):
        """Sample the 32-ch per-pixel feature map at original pixel coords."""
        w0, h0 = orig_size
        iw, ih = model_size
        fm = feats[0].cpu().numpy()                     # (32, 40, 20)
        fm_h, fm_w = fm.shape[1], fm.shape[2]
        rm = uv[:, 0] * (iw / w0) / RATIO
        cm = uv[:, 1] * (ih / h0) / RATIO
        ri = np.clip(rm.astype(np.int32), 0, fm_h - 1)
        ci = np.clip(cm.astype(np.int32), 0, fm_w - 1)
        return fm[:, ri, ci].T.astype(np.float32)       # (N, 32)

    # ------------------------------------------------------------------ #
    # 6-DoF
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def decode_6d(self, grasps, feats, pts, uv, depth_mm, K, model_size,
                  topk=10, max_width_m=0.09, min_points=32, group_num=512,
                  z_min_mm=150.0, z_max_mm=1000.0, roi=None, stats=None,
                  ball_scale=None, rng=None, min_width_m=0.005):
        """Decode 6-DoF grasps.

        ``depth_mm`` / ``K`` / ``pts`` are in the full-image frame.
        ``uv`` is the pixel coordinate of every point *inside the ROI crop*
        (it matches ``feats``, which came from the cropped network input).
        """
        if stats is None:
            stats = {}
        stats.setdefault("total2d", len(grasps))
        for key in ("no_depth", "z_range", "width", "few_points", "gamma"):
            stats.setdefault(key, 0)

        if not grasps:
            return []

        full_h, full_w = depth_mm.shape
        iw, ih = model_size
        if roi is None:
            x0, y0, x1, y1 = 0, 0, full_w, full_h
        else:
            x0, y0, x1, y1 = [int(v) for v in roi]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(full_w, x1), min(full_h, y1)
        crop_w, crop_h = x1 - x0, y1 - y0
        rng = rng or np.random.default_rng(0)

        info, groups, valid = [], [], []
        for g in grasps:
            # model pixel -> full-image pixel
            x = x0 + g["r"] * (crop_w / iw)
            y = y0 + g["c"] * (crop_h / ih)
            z = _median_depth(depth_mm, x, y, 2)
            if z <= 0:
                stats["no_depth"] += 1
                continue
            if not (z_min_mm <= z <= z_max_mm):
                stats["z_range"] += 1
                continue
            z += g["depth_delta"]
            if z <= 0:
                stats["z_range"] += 1
                continue
            # width in metres: model px -> crop px -> metres at depth z
            # (same construction as RectGrasp.get_6d_width)
            width_m = (g["width_px"] * (crop_w / iw) * (z / 1000.0)
                       / float(K[0, 0]))
            if width_m > max_width_m or width_m < min_width_m:
                stats["width"] += 1
                continue
            center = self.lift_pixel(x, y, z, K)

            # The reference implementation uses width_px * depth / fx_full
            # as the ball-query radius (RectGrasp.get_6d_width), i.e. a
            # smaller neighbourhood than the final metric width.  LocalNet
            # was trained with that convention; ball_scale=1 uses the full
            # width instead (useful for a quick A/B test).
            if ball_scale is None:
                radius_m = (g["width_px"] * (z / 1000.0)
                            / float(K[0, 0]))
            else:
                radius_m = width_m * float(ball_scale)
            radius_m = max(radius_m, 0.01)

            d = np.linalg.norm(pts - center, axis=1)
            idx = np.nonzero(d < radius_m)[0]
            if idx.size < min_points:
                stats["few_points"] += 1
                continue
            if idx.size >= group_num:
                idx = rng.choice(idx, group_num, replace=False)
            else:
                idx = rng.choice(idx, group_num, replace=True)
            xyz = (pts[idx] - center).astype(np.float32)
            f = self._features_at(feats, uv[idx], (crop_w, crop_h), model_size)
            groups.append(np.concatenate([xyz, f], axis=1))
            info.append([g["theta"], g["width_px"], g["depth_delta"]])
            valid.append(dict(g, x=x, y=y, z_mm=z, width_m=width_m,
                              center=center))

        if not groups:
            return []

        pc = torch.from_numpy(np.stack(groups)).permute(0, 2, 1).float().to(self.device)
        inf = torch.tensor(info, dtype=torch.float32, device=self.device)
        feat = self.pointnet(pc)
        pred, off = self.localnet(feat, inf)

        pred = torch.sigmoid(pred).cpu().numpy()
        off = (0.02 * torch.clip(off, -1, 1)).cpu().numpy()
        k = min(topk, pred.shape[1])
        idxs = np.argsort(pred, axis=1)[:, ::-1][:, :k]

        out = []
        for i, g in enumerate(valid):
            for j in range(k):
                a = int(idxs[i, j])
                gamma = float(self.gamma[a % ANCHOR_N]) * math.pi / 2
                beta = float(self.beta[a // ANCHOR_N]) * math.pi / 2
                if abs(gamma) > math.pi / 3:
                    stats["gamma"] += 1
                    continue
                center = g["center"] + off[i, a].astype(np.float32)
                rot = _rotation_from_2d(dict(g, gamma=gamma, beta=beta))
                out.append(dict(
                    translation=center.tolist(),
                    rotation=rot.tolist(),
                    score=float(pred[i, a]),
                    width=float(g["width_m"]),
                    theta=float(g["theta"]),
                    gamma=gamma, beta=beta,
                    pixel=[float(g["x"]), float(g["y"])],
                    depth=float(g["z_mm"]) / 1000.0,
                    anchor=a,
                ))
        out.sort(key=lambda d: d["score"], reverse=True)
        return _nms_6d(out)


    # ------------------------------------------------------------------ #
    def run(self, rgb_bgr, depth_mm, K, model_size=(320, 160),
            depth_scale=1.0, center_num=64, topk=10, max_width_m=0.09,
            z_min_mm=150.0, z_max_mm=1000.0, roi=None, ball_scale=None,
            mask=None, min_width_m=0.005):
        """Run the whole 2D -> 6D chain.

        ``roi = (x0, y0, x1, y1)`` in pixels of ``rgb_bgr`` restricts the
        detector to a tabletop region.  HGGD was trained on object-centric
        images; feeding a whole room (person, walls, background) makes the
        heat-map fire on the nearest clutter instead of the objects.
        """
        if roi is None:
            x0 = y0 = 0
            x1, y1 = rgb_bgr.shape[1], rgb_bgr.shape[0]
        else:
            x0, y0, x1, y1 = [int(v) for v in roi]
            x0, y0 = max(0, x0), max(0, y0)
            x1 = min(rgb_bgr.shape[1], x1)
            y1 = min(rgb_bgr.shape[0], y1)
        crop_rgb = rgb_bgr[y0:y1, x0:x1]
        crop_depth = depth_mm[y0:y1, x0:x1]
        if crop_rgb.size == 0:
            raise ValueError(f"empty ROI {roi}")

        x = self.preprocess(crop_rgb, crop_depth, model_size, depth_scale)
        loc, cls, th, dp, wd, feats = self.forward_2d(x)

        mask_model = None
        if mask is not None:
            import cv2
            mc = (mask[y0:y1, x0:x1].astype(np.uint8) * 255)
            # model H is image x, model W is image y -> transpose before resize
            mask_model = cv2.resize(np.ascontiguousarray(mc.T),
                                    (model_size[1], model_size[0]),
                                    interpolation=cv2.INTER_NEAREST) > 0
        g2 = self.decode_2d(loc, cls, th, dp, wd, center_num=center_num,
                            mask=mask_model)

        # Build the ROI cloud in the *crop* pixel frame (the first principal
        # point has to be shifted too), which keeps every point within a few
        # centimetres of the grasp centre.  Coordinates stay in the left
        # camera frame, so no post-hoc offset is needed.
        crop_K = K.copy()
        crop_K[0, 2] -= x0
        crop_K[1, 2] -= y0
        pts, uv = self.make_cloud(crop_depth, crop_K)

        stats = {}
        g6 = self.decode_6d(g2, feats, pts, uv, depth_mm, K, model_size,
                            topk=topk, max_width_m=max_width_m,
                            z_min_mm=z_min_mm, z_max_mm=z_max_mm,
                            roi=(x0, y0, x1, y1), stats=stats,
                            ball_scale=ball_scale,
                            min_width_m=min_width_m)
        return dict(grasps2d=g2, grasps6d=g6, loc_map=loc,
                    pts=pts, uv=uv, input=x, roi=(x0, y0, x1, y1),
                    stats=stats)


def _nms_6d(grasps, dist_m=0.02):
    """Greedy spatial NMS: keep the best pose per 2 cm neighbourhood."""
    keep = []
    for g in grasps:
        t = np.asarray(g["translation"], np.float32)
        if all(np.linalg.norm(t - np.asarray(k["translation"], np.float32)) >= dist_m
               for k in keep):
            keep.append(g)
    return keep

# ---------------------------------------------------------------------- #
# helpers
# ---------------------------------------------------------------------- #
def _resize(img, dsize, interpolation="linear"):
    import cv2
    interp = cv2.INTER_NEAREST if interpolation == "nearest" else cv2.INTER_LINEAR
    return cv2.resize(img, dsize, interpolation=interp)


def _ang_diff(a, b):
    d = abs(a - b) % math.pi
    return min(d, math.pi - d)


def _median_depth(depth_mm, x, y, r=2):
    h, w = depth_mm.shape
    x0, x1 = max(0, int(x) - r), min(w, int(x) + r + 1)
    y0, y1 = max(0, int(y) - r), min(h, int(y) + r + 1)
    patch = depth_mm[y0:y1, x0:x1]
    vals = patch[patch > 0]
    if vals.size == 0:
        return 0.0
    return float(np.median(vals))


def _rotation_from_2d(g):
    """Same construction as RectGrasp.to_6d_grasp_group (camera frame).

    The open / upper key points are built in normalised image coordinates,
    which makes the result independent of the working resolution.
    """
    z = max(g["z_mm"] / 1000.0, 1e-6)
    half = (g["width_m"] / z) / 2.0
    th = g["theta"]
    ox = -half * math.cos(th)
    oy = half * math.sin(th)
    ux, uy = -oy, ox          # perpendicular (CCW in image coordinates)

    def unit(x, y):
        # The open / upper key points sit at the *same* depth as the grasp
        # centre (RectGrasp.to_6d_grasp_group), so their 3-D vectors have
        # z = 0.  Putting 1.0 here (as an earlier version did) tilts the
        # gripper axes out of the image plane and makes the drawn axes look
        # offset from the objects.
        v = np.array([x, y, 0.0], np.float32)
        n = float(np.linalg.norm(v))
        if n < 1e-9:
            return np.array([1.0, 0.0, 0.0], np.float32)
        return v / n

    x_axis = np.array([0, 0, 1], np.float32)
    R = np.stack([x_axis, unit(ox, oy), unit(ux, uy)], axis=1)

    ca, sa = math.cos(g["gamma"]), math.sin(g["gamma"])
    Rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]], np.float32)
    cb, sb = math.cos(g["beta"]), math.sin(g["beta"])
    Ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]], np.float32)
    return (R @ Rz @ Ry).astype(np.float32)


def project(points_xyz, K):
    p = np.asarray(points_xyz, np.float32)
    z = np.clip(p[:, 2], 1e-4, None)
    u = p[:, 0] / z * K[0, 0] + K[0, 2]
    v = p[:, 1] / z * K[1, 1] + K[1, 2]
    return np.stack([u, v], 1)