#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Feed a real stereo pair into HGGD and print / draw the detected grasps.

Usage:
    python3 tools/hggd/stereo_hggd.py \
        --image samples/stereo_capture_test.jpg --work 960

    # live camera (3840x1080 side-by-side, or any side-by-side frame)
    python3 tools/hggd/stereo_hggd.py --camera 0 --frames 3

Outputs (default tools/hggd/out/):
    01_left_depth.jpg   rectified left + depth colour map
    02_heatmap.jpg      grasp heat-map
    03_grasps2d.jpg     2D grasp rectangles
    04_grasps3d.jpg     projected 6-DoF grasp axes
    grasps.json         6-DoF poses in the left camera frame (metres)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "depth"))

import camera_config as cc                      # noqa: E402
from mono_fusion import (MonoDepth, build_disparity,  # noqa: E402
                         process_pair)
from hggd_core import HGGD, project, _median_depth  # noqa: E402


# --------------------------------------------------------------------- #
def split_stereo(frame):
    if frame.shape[1] % 2:
        raise SystemExit(f"expect side-by-side stereo, got {frame.shape}")
    w = frame.shape[1] // 2
    return frame[:, :w], frame[:, w:]


def grab(args):
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise SystemExit(f"cannot read {args.image}")
        return split_stereo(frame)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.cam_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.cam_height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    last = None
    for _ in range(max(1, args.frames)):
        ok, frame = cap.read()
        if ok and frame is not None:
            last = frame
    cap.release()
    if last is None:
        raise SystemExit("camera returned no frame")
    return split_stereo(last)


def stereo_depth(left, right, work_w, source="fused", mono_model=None,
                 fit_roi=None, fit_mode="monotone",
                 fit_z_min=150.0, fit_z_max=1000.0, min_depth_mm=150.0):
    """Return (rectified left, depth mm, K, disparity, stereo_ms, mono_ms,
    fit_stats).

    ``source``:
      - ``stereo``  : raw SGBM only.  Fast, but holes exactly on low-texture
                      and transparent objects.
      - ``fused``   : SGBM where valid, refined (mono + stereo residual) in
                      the holes.  Default; same policy as the MuJoCo
                      ``gpu_stereo_node`` (``fusion_mode:=fused``).
      - ``refined`` : mono skeleton + low-frequency stereo correction.
    """
    rect = cc.build_rectification(work_w)
    w, h = rect["size"]
    t0 = time.time()
    if source == "stereo":
        left_r = cv2.resize(left, (w, h), interpolation=cv2.INTER_AREA)
        right_r = cv2.resize(right, (w, h), interpolation=cv2.INTER_AREA)
        lr = cv2.remap(left_r, rect["left_map1"], rect["left_map2"], cv2.INTER_LINEAR)
        rr = cv2.remap(right_r, rect["right_map1"], rect["right_map2"], cv2.INTER_LINEAR)
        nd = max(16, min(256, cc.disparities_for_min_depth(rect["focal_px"], min_depth_mm)))
        disp = build_disparity(lr, rr, nd)
        t_mono = 0.0
        fit_stats = None
    else:
        if mono_model is None:
            raise SystemExit("--depth-source %s needs --mono-model" % source)
        res = process_pair(left, right, mono_model, w, h, rect=rect,
                           fit_roi=fit_roi, fit_mode=fit_mode,
                           fit_z_min=fit_z_min, fit_z_max=fit_z_max,
                           fit_near_weight=True, min_depth_mm=min_depth_mm)
        lr, rr, nd = res["left"], res["right"], res["nd"]
        disp = res["d_fused"] if source == "fused" else res["d_refined"]
        t_mono = res["t_mono"]
        fit_stats = res.get("fit_stats")
    dt = time.time() - t0
    xyz = cv2.reprojectImageTo3D(disp, rect["Q"], handleMissingValues=True)
    z = np.nan_to_num(xyz[..., 2], nan=0.0, posinf=0.0, neginf=0.0)
    z[(z < 100) | (z > 6000)] = 0
    K = rect["P1"][:3, :3].copy()
    return lr, z.astype(np.float32), K, disp, dt, t_mono, fit_stats


def depth_color(z, roi=None):
    """Near red / far blue, auto-stretched to the current scene.

    If ``roi`` is given the stretch is computed inside the tabletop region,
    otherwise the far background dominates and the workspace becomes one
    flat colour.
    """
    sample = z
    if roi is not None:
        x0, y0, x1, y1 = [int(v) for v in roi]
        sample = z[max(0, y0):y1, max(0, x0):x1]
    valid = sample[sample > 0]
    if valid.size:
        lo, hi = np.percentile(valid, [2, 98])
        hi = max(hi, lo + 40.0)
    else:
        lo, hi = 200.0, 3000.0
    v = np.clip((z - lo) / (hi - lo), 0, 1)
    v = (v * 255).astype(np.uint8)
    out = cv2.applyColorMap(255 - v, cv2.COLORMAP_JET)   # near red, far blue
    out[z <= 0] = 0
    return out


def draw_rects(img, grasps, roi, iw, ih, limit=12, K=None):
    out = img.copy()
    for g in grasps[:limit]:
        x0, y0, x1, y1 = g.get("roi", roi)
        sx, sy = (x1 - x0) / iw, (y1 - y0) / ih
        if "pixel" in g:
            cx, cy = g["pixel"]
        else:
            cx, cy = x0 + g["r"] * sx, y0 + g["c"] * sy
        if "width_px" in g:
            w = g["width_px"] * sx
        elif "width" in g and "depth" in g and K is not None:
            w = g["width"] * float(K[0, 0]) / max(g["depth"], 1e-6)
        else:
            w = 20.0
        h = 20 * sy
        th = g["theta"]
        corners = []
        for dx, dy in ((-w / 2, -h / 2), (w / 2, -h / 2),
                       (w / 2, h / 2), (-w / 2, h / 2)):
            corners.append((int(cx + dx * math.cos(th) - dy * math.sin(th)),
                            int(cy + dx * math.sin(th) + dy * math.cos(th))))
        cv2.polylines(out, [np.array(corners)], True, (0, 0, 255), 2)
        cv2.putText(out, f"{g['score']:.2f}", (int(cx) - 10, int(cy) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    return out


def draw_heatmap(img, loc_map, roi, suppress=None, outline=None, label=None):
    """Overlay the heat-map inside the ROI.

    ``suppress`` zeroes pixels (person / background), ``outline`` draws
    the kept object (target mask or person mask) and ``label`` annotates it.
    """
    x0, y0, x1, y1 = roi
    loc = loc_map[0, 0].detach().cpu().numpy()
    loc = (loc - loc.min()) / (loc.max() - loc.min() + 1e-9)
    hm = cv2.resize(np.ascontiguousarray(loc.T), (x1 - x0, y1 - y0))
    if suppress is not None:
        hm = hm.copy()
        hm[suppress[y0:y1, x0:x1]] = 0.0
    out = img.copy()
    heat = cv2.applyColorMap((hm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    out[y0:y1, x0:x1] = cv2.addWeighted(out[y0:y1, x0:x1], 0.45, heat, 0.55, 0)
    if outline is not None and outline.any():
        contours, _ = cv2.findContours(outline.astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (255, 255, 255), 2)
        if label:
            cv2.putText(out, label, (x0 + 6, max(16, y0 + 18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return out


def draw_axes(img, grasps, K, limit=8):
    out = img.copy()
    axis_len = 0.03
    for g in grasps[:limit]:
        c = np.array(g["translation"], np.float32).reshape(1, 3)
        R = np.array(g["rotation"], np.float32)
        ends = np.stack([c[0] + axis_len * R[:, i] for i in range(3)])
        uv = project(np.vstack([c, ends]), K).astype(int)
        cv2.line(out, tuple(uv[0]), tuple(uv[1]), (0, 0, 255), 2)   # X
        cv2.line(out, tuple(uv[0]), tuple(uv[2]), (0, 255, 0), 2)   # Y
        cv2.line(out, tuple(uv[0]), tuple(uv[3]), (255, 0, 0), 2)   # Z
        cv2.circle(out, tuple(uv[0]), 2, (255, 255, 255), -1)
        p = uv[0]
        cv2.putText(out, f"{g['depth']*1000:.0f}mm", (p[0] + 6, p[1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return out


def save_ply(path, pts, colors):
    if len(pts) == 0:
        return
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(pts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for (x, y, z), c in zip(pts, colors):
            f.write(f"{x/1000.0:.4f} {y/1000.0:.4f} {z/1000.0:.4f} {int(c[0])} {int(c[1])} {int(c[2])}\n")


def yolo_predict(rgb, model_path, conf=0.25):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("warning: ultralytics not installed, YOLO features disabled")
        return None
    if not os.path.exists(model_path):
        print(f"warning: {model_path} not found, YOLO features disabled")
        return None
    net = YOLO(model_path)
    return net(rgb, verbose=False, conf=float(conf))[0]


def person_mask_from(res, shape):
    """YOLO11n-seg person mask in full-image pixel coordinates."""
    if res is None or res.masks is None:
        return None
    h, w = shape
    mask = np.zeros((h, w), np.uint8)
    classes = res.boxes.cls.int().cpu().tolist() if res.boxes is not None else []
    for cid, m in zip(classes, res.masks.data.cpu().numpy()):
        if int(cid) != 0:           # COCO person
            continue
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        mask |= (m > 0.5).astype(np.uint8)
    return mask.astype(bool) if mask.any() else None


def target_roi_from(res, target, shape, pad=0.25):
    """Crop + instance mask around the best YOLO box for ``target``.

    ``target`` can be a COCO class name (``"cell phone"``, ``"cup"``,
    ``"keyboard"``) or an integer id.  Returning the instance mask lets
    the caller suppress the heat-map outside the object, which is what
    makes a multi-object desk behave like the "single object" case.
    """
    if res is None or res.boxes is None or not len(res.boxes):
        return None, None
    h, w = shape
    names = res.names
    cands = []
    for idx, (cid, conf, box) in enumerate(zip(
            res.boxes.cls.int().cpu().tolist(),
            res.boxes.conf.cpu().tolist(),
            res.boxes.xyxy.cpu().tolist())):
        name = names[int(cid)]
        hit = (int(target) == int(cid)) if str(target).isdigit() else \
            (str(target).lower() in name.lower())
        if not hit:
            continue
        x0, y0, x1, y1 = box
        cands.append((float(conf), (x1 - x0) * (y1 - y0),
                      (x0, y0, x1, y1), name, idx))
    if not cands:
        print(f"warning: YOLO found no target '{target}', keeping --roi")
        return None, None
    conf, _area, box, name, idx = max(cands, key=lambda c: (c[0], c[1]))
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    px, py = max(20.0, bw * pad), max(20.0, bh * pad)
    x0, x1 = max(0, int(x0 - px)), min(w, int(x1 + px))
    y0, y1 = max(0, int(y0 - py)), min(h, int(y1 + py))
    if x1 - x0 < 48 or y1 - y0 < 48:
        return None, None

    mask = None
    if res.masks is not None:
        m = res.masks.data[idx].cpu().numpy()
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        m = (m > 0.5).astype(np.uint8)
        m = cv2.dilate(m, np.ones((9, 9), np.uint8), iterations=1)
        mask = m.astype(bool)
    print(f"target '{name}' conf {conf:.2f} -> ROI {(x0, y0, x1, y1)}"
          + (" + instance mask" if mask is not None else ""))
    return (x0, y0, x1, y1), mask


_FASTSAM_CACHE = {}


def fastsam_predict(rgb, model_path, conf=0.4, iou=0.9, imgsz=1024,
                    device="cpu"):
    """Class-agnostic "segment everything" pass (FastSAM).

    FastSAM predicts class-agnostic instance masks; unlike YOLO11n-seg it
    does not need the object to belong to one of the COCO classes, so it
    works for unknown objects (pouches, bags, boxes, ...).
    """
    try:
        from ultralytics import FastSAM
    except ImportError:
        print("warning: ultralytics not installed, --segment-all disabled")
        return None
    if not os.path.exists(model_path):
        print(f"warning: {model_path} not found, --segment-all disabled")
        return None
    net = _FASTSAM_CACHE.get(model_path)
    if net is None:
        net = FastSAM(model_path)
        _FASTSAM_CACHE[model_path] = net
    return net(rgb, device=device, retina_masks=True, imgsz=int(imgsz),
               conf=float(conf), iou=float(iou), verbose=False)[0]


def touches_border(mask, border_px=2):
    """True if a mask reaches the outer ``border_px`` pixels of the frame.

    Robot hardware (the gripper/jaw, a wrist cable) enters the eye-in-hand
    image from the frame edge and is therefore clipped by the border.  A
    target object sitting on the table is normally fully inside the frame,
    so this is a cheap and class-agnostic way to reject the gripper.
    """
    if mask is None or not mask.any():
        return False
    k = max(1, int(border_px))
    return bool(mask[:k, :].any() or mask[-k:, :].any()
                or mask[:, :k].any() or mask[:, -k:].any())


def exclusion_mask(shape, rois):
    """Union of ``x0,y0,x1,y1`` exclusion rectangles (pixels or 0-1)."""
    h, w = shape
    out = np.zeros((h, w), bool)
    for spec in rois or ():
        x0, y0, x1, y1 = parse_roi(spec, w, h)
        out[y0:y1, x0:x1] = True
    return out


def gripper_instances_mask(res, shape, rois, border_px=3, min_frac=0.7):
    """Mask of the FastSAM instances that make up the wrist gripper.

    ``rois`` says *where* the gripper is expected; a segment is treated as
    the gripper only when most of its pixels lie inside that region *and* it
    touches the bottom edge of the frame.  Excluding the instance masks (not
    the whole rectangle) keeps tabletop objects that overlap the region.
    """
    if res is None or getattr(res, "masks", None) is None:
        return None
    h, w = shape
    data = res.masks.data.cpu().numpy()
    if data.ndim == 4:
        data = data[:, 0]
    out = np.zeros((h, w), bool)
    for spec in rois or ():
        x0, y0, x1, y1 = parse_roi(spec, w, h)
        roi = np.zeros((h, w), bool)
        roi[max(0, y0):y1, max(0, x0):x1] = True
        for raw in data:
            m = cv2.resize(raw.astype(np.float32), (w, h),
                           interpolation=cv2.INTER_NEAREST) > 0.5
            area = float(m.sum())
            if area <= 0:
                continue
            if float((m & roi).sum()) < min_frac * area:
                continue
            ys, _xs = np.nonzero(m)
            if ys.size == 0 or int(ys.max()) < h - border_px:
                continue          # not attached to the wrist edge -> keep it
            out |= m
    return out if out.any() else None


def segment_all_masks(res, shape, roi, min_area=0.002, max_area=0.55,
                      drop_largest=None, exclude=None, drop_border=False,
                      border_px=2):
    """Extract ROI-restricted class-agnostic masks from a FastSAM result.

    ``min_area`` / ``max_area`` are fractions of the ROI area.  Large
    masks are usually the table or the background, so ``drop_largest``
    (a fraction) drops any mask bigger than that before building the
    union.  ``exclude`` (bool mask) removes pixels that must never be
    grasped (e.g. the robot gripper); ``drop_border`` rejects masks that
    are clipped by the frame edge.  Returns ``(union, masks)``; ``masks``
    is a list of bool arrays.
    """
    if res is None or getattr(res, "masks", None) is None:
        return None, []
    h, w = shape
    data = res.masks.data.cpu().numpy()
    if data.ndim == 4:
        data = data[:, 0]
    x0, y0, x1, y1 = roi
    roi_mask = np.zeros((h, w), bool)
    roi_mask[max(0, y0):y1, max(0, x0):x1] = True
    roi_area = float(roi_mask.sum())
    kept = []
    for raw in data:
        m = cv2.resize(raw.astype(np.float32), (w, h),
                       interpolation=cv2.INTER_NEAREST) > 0.5
        if exclude is not None:
            m = m & ~exclude
        area = float(m.sum())
        if area <= 0:
            continue
        if drop_border and touches_border(m, border_px):
            continue
        inter = float((m & roi_mask).sum())
        if inter < 0.5 * area:          # mostly outside the tabletop ROI
            continue
        frac = inter / max(roi_area, 1.0)
        if frac < min_area or frac > max_area:
            continue
        kept.append((frac, m))
    if drop_largest is not None and drop_largest > 0:
        filtered = [(f, m) for f, m in kept if f <= drop_largest]
        if filtered:
            kept = filtered
    kept.sort(key=lambda p: p[0], reverse=True)
    masks = [m for _, m in kept]
    if not masks:
        return None, []
    union = np.zeros((h, w), bool)
    for m in masks:
        union |= m
    return union, masks


def group_segments(masks, rgb, gap_px=10, color_thresh=30.0):
    """Merge FastSAM fragments that are the same physical object.

    FastSAM often returns several nested / overlapping masks for one object
    (top, side, a label, ...).  Two masks are merged when one is mostly
    contained in the other or when their overlap is large.  Unlike a
    bbox/colour rule this does *not* merge two touching objects that happen
    to have the same colour (e.g. a dark transmitter next to a dark pouch).
    ``rgb`` / ``gap_px`` / ``color_thresh`` are kept for CLI compatibility.
    """
    n = len(masks)
    if n <= 1:
        return list(masks)
    areas = [float(m.sum()) for m in masks]
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            inter = float((masks[i] & masks[j]).sum())
            if inter <= 0:
                continue
            small = max(1.0, min(areas[i], areas[j]))
            union_area = areas[i] + areas[j] - inter
            containment = inter / small
            iou = inter / max(1.0, union_area)
            if containment > 0.60 or iou > 0.35:
                union(i, j)

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    out = []
    for ids in groups.values():
        m = np.zeros(masks[0].shape, bool)
        for i in ids:
            m |= masks[i]
        out.append(m)
    return out


def draw_segments(img, masks, labels=None):
    """Colour overlay for class-agnostic masks (for debugging)."""
    out = img.copy()
    rng = np.random.default_rng(7)
    palette = rng.integers(40, 255, size=(max(1, len(masks)), 3))
    for i, m in enumerate(masks):
        color = palette[i % len(palette)].astype(np.uint8)
        layer = np.zeros_like(out)
        layer[m] = color
        out = cv2.addWeighted(out, 1.0, layer, 0.45, 0)
        if labels and i < len(labels):
            ys, xs = np.nonzero(m)
            if xs.size:
                cv2.putText(out, labels[i], (int(xs.mean()), int(ys.mean())),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            tuple(int(v) for v in color), 1)
    return out


def make_body_mask(mask, open_px=15):
    """Remove thin protrusions (antenna, cable, handle) from an object mask.

    HGGD tends to fire on a thin antenna because it looks easy to grasp,
    even when the real object is the box it is attached to.  A
    morphological opening with a kernel larger than the protrusion keeps
    the compact body.  If the object itself is small, the opened mask is
    discarded and the original is returned.
    """
    if open_px is None or int(open_px) <= 1:
        return mask
    k = int(open_px)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    body = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN,
                            ker).astype(bool)
    if body.sum() < 0.25 * mask.sum():
        return mask
    return body


def footprint_from_mask(mask, depth_mm, K, min_points=80, z_fallback=None):
    """Top-down footprint (minimum-area rectangle) of a masked object.

    Returns width (short side, metres), length (long side), centre in the
    camera x-y plane, the closing-axis angle and the median depth.  Pixels
    without depth use the segment median (and, if the whole object has no
    depth, the local/scene median), so sparse stereo or a black object
    does not break the rectangle.
    """
    valid = mask & (depth_mm > 0)
    ys, xs = np.nonzero(mask)
    if xs.size < min_points:
        return None
    if int(valid.sum()) >= min_points:
        z_med = float(np.median(depth_mm[valid]))
    else:
        y0, y1 = max(0, int(ys.min())), int(ys.max()) + 1
        x0, x1 = max(0, int(xs.min())), int(xs.max()) + 1
        near = depth_mm[y0:y1, x0:x1]
        near = near[near > 0]
        z_med = float(np.median(near)) if near.size >= min_points \
            else float(z_fallback or 0.0)
        if z_med <= 0:
            return None
    z = np.where(depth_mm[ys, xs] > 0, depth_mm[ys, xs], z_med)
    z = z.astype(np.float32) / 1000.0
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    pts = np.stack([(xs - cx) * z / fx, (ys - cy) * z / fy], 1)
    rect = cv2.minAreaRect(pts.astype(np.float32))
    box = cv2.boxPoints(rect)
    d1, d2 = box[1] - box[0], box[2] - box[1]
    n1, n2 = float(np.linalg.norm(d1)), float(np.linalg.norm(d2))
    if n1 <= n2:
        short, width, length = d1, n1, n2
    else:
        short, width, length = d2, n2, n1
    if width <= 1e-6:
        return None
    theta = float(math.atan2(short[1], short[0]))
    return dict(center=[float(rect[0][0]), float(rect[0][1])],
                width=width, length=length, theta=theta,
                z_mm=z_med, pixel=[float(xs.mean()), float(ys.mean())],
                n=int(mask.sum()))


def mask_thickness_m(mask, z_mm, K):
    """Largest inscribed-circle diameter of a mask, in metres.

    A thin antenna/cable has a small value even if its bounding rectangle
    is inflated by a thick connector; a box body has a large value.
    """
    if not mask.any() or z_mm <= 0:
        return 0.0
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    return 2.0 * float(dist.max()) * (z_mm / 1000.0) / float(K[0, 0])


def geometric_grasp(fp, max_width, min_width, width_bias=0.0):
    """Build a top-down 2.5D grasp from a footprint.

    Closing axis = short side of the footprint, approach = camera +z,
    finger-length axis = the perpendicular.  This is the same rotation
    convention as ``_rotation_from_2d`` (column 0 = approach).
    """
    width = float(fp["width"])
    if width > max_width or width < min_width:
        return None
    a = float(fp["theta"])
    x_axis = np.array([0.0, 0.0, 1.0], np.float32)
    y_axis = np.array([math.cos(a), math.sin(a), 0.0], np.float32)
    z_axis = np.array([-math.sin(a), math.cos(a), 0.0], np.float32)
    R = np.stack([x_axis, y_axis, z_axis], axis=1)
    # ``width`` follows the HGGD convention: finger distance at contact
    # (the object width), not a pre-open.  The gripper driver should open
    # wider before approaching and close with its force/current limit.
    # ``width_bias`` can compensate a systematic mask-boundary offset.
    grasp_w = min(max_width, max(min_width, width + float(width_bias)))
    return dict(
        translation=[float(fp["center"][0]), float(fp["center"][1]),
                     float(fp["z_mm"]) / 1000.0],
        rotation=R.tolist(), score=0.52, width=float(grasp_w),
        theta=a, gamma=0.0, beta=0.0,
        depth=float(fp["z_mm"]) / 1000.0,
        pixel=[int(fp["pixel"][0]), int(fp["pixel"][1])],
        source="geometric")


def parse_roi(text, width, height):
    """x0,y0,x1,y1 -> integer pixel ROI."""
    try:
        vals = [float(v) for v in text.split(",")]
    except ValueError:
        raise SystemExit("--roi expects x0,y0,x1,y1")
    if len(vals) != 4:
        raise SystemExit("--roi expects x0,y0,x1,y1")
    x0, y0, x1, y1 = vals
    if max(vals) <= 1.0:          # normalised
        x0, y0, x1, y1 = x0 * width, y0 * height, x1 * width, y1 * height
    x0, x1 = sorted((int(round(x0)), int(round(x1))))
    y0, y1 = sorted((int(round(y0)), int(round(y1))))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(width, x1), min(height, y1)
    if x1 - x0 < 16 or y1 - y0 < 16:
        raise SystemExit(f"ROI too small: {(x0, y0, x1, y1)}")
    return x0, y0, x1, y1


# --------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="side-by-side stereo image")
    ap.add_argument("--rgb", help="aligned RGB image (with --depth)")
    ap.add_argument("--depth", help="aligned depth PNG, uint16 millimetres")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--cam-width", type=int, default=3840)
    ap.add_argument("--cam-height", type=int, default=1080)
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--work", type=int, default=960, help="stereo processing width")
    ap.add_argument("--input-w", type=int, default=320)
    ap.add_argument("--input-h", type=int, default=160)
    ap.add_argument("--checkpoint", default=os.path.join(HERE, "vendor", "hggd_checkpoint.pth"))
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    ap.add_argument("--center-num", type=int, default=64)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--max-width", type=float, default=0.09,
                    help="gripper limit (m); B601-DM = 0.09")
    ap.add_argument("--min-width", type=float, default=0.010,
                    help="reject grasps narrower than this (m); sub-10 mm "
                         "grasps are usually buttons / texture")
    ap.add_argument("--depth-scale", default="auto",
                    help="'auto' scales the model depth channel so median=600 mm")
    ap.add_argument("--depth-source", default="fused",
                    choices=("fused", "refined", "stereo"),
                    help="fused = SGBM where valid + refined holes (default, "
                         "matches the MuJoCo fusion_mode:=fused policy); "
                         "refined = mono + stereo residual; "
                         "stereo = raw SGBM (holes on keyboard / transparent objects)")
    ap.add_argument("--fit-mode", default="monotone",
                    choices=("linear", "monotone"),
                    help="mono->disparity fit: 'monotone' bins by mono value "
                         "and enforces a monotone curve (better close range); "
                         "'linear' is the old global affine fit")
    ap.add_argument("--fit-z-min", type=float, default=150.0,
                    help="only use stereo points at least this close (mm) to fit mono")
    ap.add_argument("--fit-z-max", type=float, default=1000.0,
                    help="only use stereo points at most this far (mm) to fit mono")
    ap.add_argument("--fit-roi", default=None,
                    help="ROI for the mono fit, e.g. 0.15,0.20,0.75,1.00; "
                         "defaults to the grasp ROI if --roi is set")
    ap.add_argument("--stereo-min-depth", type=float, default=150.0,
                    help="closest depth (mm) the SGBM search range must cover; "
                         "0.15 m work range needs ~240 disparities at 960 px")
    ap.add_argument("--mono-model",
                    default=os.path.join(ROOT, "depth", "models",
                                         "depth_anything_v2_small.onnx"))
    ap.add_argument("--roi", default="0.15,0.20,0.75,1.00",
                    help="tabletop ROI as x0,y0,x1,y1 (normalised 0-1 or pixels). "
                         "HGGD needs an object-centric crop; the full room makes "
                         "the heat-map fire on the person / nearest clutter. "
                         "Default is the B601 desk workspace; use 0,0,1,1 for "
                         "the full frame.")
    ap.add_argument("--fx", type=float, default=None)
    ap.add_argument("--fy", type=float, default=None)
    ap.add_argument("--cx", type=float, default=None)
    ap.add_argument("--cy", type=float, default=None)
    ap.add_argument("--z-min", type=float, default=150.0, help="mm")
    ap.add_argument("--z-max", type=float, default=1000.0, help="mm")
    ap.add_argument("--ball-scale", type=float, default=None,
                    help="region-aggregation radius = width_m * ball_scale; "
                         "default reproduces HGGD's get_6d_width() convention")
    ap.add_argument("--target", default=None,
                    help="(legacy / debug) YOLO class name/id to steer the ROI, "
                         "e.g. 'cell phone'. Uses COCO classes, so it does NOT "
                         "generalise to unknown objects; prefer --segment-all.")
    ap.add_argument("--segment-all", dest="segment_all", action="store_true",
                    help="class-agnostic FastSAM 'segment everything' pass; "
                         "builds a union mask over the tabletop ROI so HGGD can "
                         "work on unknown objects without any class labels")
    ap.add_argument("--target-point", default="",
                    help="operator-selected object point 'u,v' (normalized 0..1 "
                         "or pixels); only FastSAM segments containing it are "
                         "used. Class-agnostic target selection.")
    ap.add_argument("--fastsam-model",
                    default=os.path.join(ROOT, "yolo", "FastSAM-s.pt"))
    ap.add_argument("--seg-conf", type=float, default=0.4)
    ap.add_argument("--seg-iou", type=float, default=0.9)
    ap.add_argument("--seg-imgsz", type=int, default=1024)
    ap.add_argument("--seg-min-area", type=float, default=0.002,
                    help="drop segment masks smaller than this fraction of the ROI")
    ap.add_argument("--seg-max-area", type=float, default=0.55,
                    help="drop segment masks bigger than this fraction of the ROI")
    ap.add_argument("--seg-drop-largest", type=float, default=0.40,
                    help="drop masks bigger than this fraction of the ROI "
                         "(usually the table/background); 0 disables")
    ap.add_argument("--seg-mode", default="per-mask",
                    choices=("per-mask", "union"),
                    help="per-mask runs HGGD on every class-agnostic segment "
                         "(recovers the single-object behaviour in clutter); "
                         "union runs it once on the union mask (no 2.5D "
                         "fallback)")
    ap.add_argument("--seg-gap", type=int, default=12,
                    help="merge touching segment fragments within this many px")
    ap.add_argument("--seg-color", type=float, default=32.0,
                    help="max mean-Lab distance for merging adjacent fragments")
    ap.add_argument("--exclude-roi", action="append", default=None,
                    help="exclude x0,y0,x1,y1 (normalised 0-1 or pixels) "
                         "from the class-agnostic masks; e.g. the robot "
                         "gripper. Repeatable. Excluded pixels are removed "
                         "from every segment and from the union.")
    ap.add_argument("--drop-border", action="store_true",
                    help="drop segments clipped by the image border; robot "
                         "hardware / the gripper usually enters from an edge")
    ap.add_argument("--border-px", type=int, default=2,
                    help="border band width in px for --drop-border")
    ap.add_argument("--body-open", type=int, default=15,
                    help="morphological opening (px) to drop thin protrusions "
                         "(antenna/cable) before HGGD; 0 disables")
    ap.add_argument("--thin-width", type=float, default=0.012,
                    help="a segment narrower than this (m) and attached to a "
                         "larger object is treated as a protrusion and skipped")
    ap.add_argument("--no-fallback-2d", dest="fallback_2d",
                    action="store_false", default=True,
                    help="disable the geometric top-down grasp fallback")
    ap.add_argument("--width-bias", type=float, default=0.0,
                    help="subtract/add this to the geometric grasp width (m); "
                         "e.g. -0.002 compensates the mask-boundary offset")
    ap.add_argument("--mask", default=None,
                    help="binary mask PNG (white = allowed region). Use this "
                         "for objects YOLO cannot name (custom detector / SAM / "
                         "colour threshold). The ROI is the mask bounding box.")
    ap.add_argument("--exclude-instances-roi", action="append", default=None,
                    help="remove only the FastSAM instances that lie inside "
                         "x0,y0,x1,y1 and touch the bottom edge (the wrist "
                         "gripper); unlike --exclude-roi this does not blank "
                         "the whole rectangle")
    ap.add_argument("--exclude-person", dest="exclude_person",
                    action="store_true", default=True,
                    help="remove YOLO person pixels from the heat-map (default)")
    ap.add_argument("--no-exclude-person", dest="exclude_person",
                    action="store_false",
                    help="keep the raw HGGD heat-map")
    ap.add_argument("--yolo-model",
                    default=os.path.join(ROOT, "yolo", "yolo11n-seg.pt"))
    ap.add_argument("--yolo-conf", type=float, default=0.25)
    ap.add_argument("--dump-frame", action="store_true",
                    help="save the captured stereo pair next to the outputs")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    mono = None
    if args.rgb and args.depth:
        # ``.npy`` lets the ROS bridge hand over arrays without requiring
        # OpenCV in the rclpy process; ordinary PNG/JPG still uses cv2.
        if args.rgb.lower().endswith(".npy"):
            lr = np.load(args.rgb)
        else:
            lr = cv2.imread(args.rgb, cv2.IMREAD_COLOR)
        if args.depth.lower().endswith(".npy"):
            depth = np.load(args.depth)
        else:
            depth = cv2.imread(args.depth, cv2.IMREAD_UNCHANGED)
        depth = np.asarray(depth, dtype=np.float32)
        if depth.ndim == 3:
            depth = depth[..., 0]
        if lr is None or depth is None:
            raise SystemExit("cannot read --rgb/--depth")
        h0, w0 = lr.shape[:2]
        if depth.shape[:2] != (h0, w0):
            depth = cv2.resize(depth, (w0, h0), interpolation=cv2.INTER_NEAREST)
        K = np.array([[args.fx or 927.16973877, 0, args.cx or 651.31506348],
                      [0, args.fy or 927.36688232, args.cy or 349.62133789],
                      [0, 0, 1]], np.float32)
        t_stereo = t_mono = 0.0
        fit_stats = None
        if args.depth_source != "stereo":
            print("note: --rgb/--depth already supplies depth; "
                  "--depth-source is ignored")
    else:
        if args.depth_source != "stereo":
            mono = MonoDepth(args.mono_model)
        left, right = grab(args)
        h0, w0 = left.shape[:2]
        if args.dump_frame:
            cv2.imwrite(os.path.join(args.out, "frame_left.png"), left)
            cv2.imwrite(os.path.join(args.out, "frame_right.png"), right)
        fit_roi = None
        fit_spec = args.fit_roi or args.roi
        if fit_spec and args.depth_source != "stereo":
            fit_roi = parse_roi(fit_spec, args.work,
                                int(args.work * h0 / max(w0, 1)))
        lr, depth, K, disp, t_stereo, t_mono, fit_stats = stereo_depth(
            left, right, args.work, args.depth_source, mono,
            fit_roi=fit_roi, fit_mode=args.fit_mode,
            fit_z_min=args.fit_z_min, fit_z_max=args.fit_z_max,
            min_depth_mm=args.stereo_min_depth)

    valid = depth[depth > 0]
    med = float(np.median(valid)) if valid.size else 0.0
    if args.depth_scale == "auto":
        scale = 600.0 / med if med > 0 else 1.0
        scale = float(np.clip(scale, 0.3, 2.0))
    else:
        scale = float(args.depth_scale)

    roi = (0, 0, lr.shape[1], lr.shape[0])
    if args.roi:
        roi = parse_roi(args.roi, lr.shape[1], lr.shape[0])

    print(f"depth source {args.depth_source}: {t_stereo*1000:.0f} ms total"
          + (f" (mono {t_mono*1000:.0f} ms)" if t_mono else "")
          + f" | median {med:.0f} mm, valid {valid.size/depth.size*100:.0f}%")
    if fit_stats:
        print(f"mono fit {fit_stats.get('mode')}: "
              f"a={fit_stats.get('a', 0):.2f} b={fit_stats.get('b', 0):.2f} "
              f"n={fit_stats.get('n_fit', 0)} "
              f"z={fit_stats.get('z_median_mm', 0):.0f} mm "
              f"sat={fit_stats.get('saturation', 0)*100:.1f}%")
    print(f"model depth scale x{scale:.2f} (so median -> {med*scale:.0f} mm)")

    base_roi = roi
    exclude = None
    if args.exclude_roi:
        exclude = exclusion_mask(lr.shape[:2], args.exclude_roi)
        if exclude.any():
            print(f"exclude ROI: {exclude.mean()*100:.1f}% of frame")
        else:
            exclude = None
    person_mask = None
    target_mask = None
    yolo_res = None
    seg_count = 0
    if args.exclude_person or args.target:
        t0 = time.time()
        yolo_res = yolo_predict(lr, args.yolo_model, args.yolo_conf)
        if yolo_res is not None:
            print(f"YOLO: {time.time()-t0:.2f} s")
    if args.exclude_person and yolo_res is not None:
        person_mask = person_mask_from(yolo_res, lr.shape[:2])
        if person_mask is not None:
            print(f"person mask: {person_mask.mean()*100:.1f}% of frame")
    if args.target:
        print("warning: --target matches COCO classes only; use --segment-all "
              "for objects the system has never seen")
        target_roi, target_mask = target_roi_from(
            yolo_res, args.target, lr.shape[:2])
        if target_roi is not None:
            roi = target_roi

    # suppression mask: zero the heat-map outside the chosen target, and
    # always remove the operator / robot gripper.  This makes a cluttered
    # desk behave like the "single object on a blank table" case HGGD was
    # trained for.
    suppress = None if exclude is None else exclude.copy()
    if person_mask is not None:
        suppress = (person_mask if suppress is None
                    else (suppress | person_mask))
    outline = person_mask
    mask_label = "person excluded" if person_mask is not None else None
    if exclude is not None:
        mask_label = (mask_label + ", gripper excluded" if mask_label
                      else "gripper excluded")
    if target_mask is not None:
        suppress = ~target_mask
        if person_mask is not None:
            suppress = suppress | person_mask
        if exclude is not None:
            suppress = suppress | exclude
        outline = target_mask
        mask_label = f"target: {args.target}"
    seg_targets = []
    if args.segment_all:
        t0 = time.time()
        seg_res = fastsam_predict(lr, args.fastsam_model, args.seg_conf,
                                  args.seg_iou, args.seg_imgsz, args.device)
        if args.exclude_instances_roi:
            gmask = gripper_instances_mask(
                seg_res, lr.shape[:2], args.exclude_instances_roi,
                border_px=args.border_px)
            if gmask is not None:
                exclude = gmask if exclude is None else (exclude | gmask)
                print(f"gripper instance mask: {gmask.mean()*100:.1f}% "
                      f"of frame")
        union, seg_masks = segment_all_masks(
            seg_res, lr.shape[:2], base_roi,
            min_area=args.seg_min_area, max_area=args.seg_max_area,
            drop_largest=(None if args.seg_drop_largest <= 0
                          else args.seg_drop_largest),
            exclude=exclude, drop_border=args.drop_border,
            border_px=args.border_px)
        if union is not None:
            if person_mask is not None:
                union = union & ~person_mask
            if union.any():
                raw_count = len(seg_masks)
                grouped = group_segments(seg_masks, lr,
                                         gap_px=args.seg_gap,
                                         color_thresh=args.seg_color)
                # Grouping can re-join pixels: re-apply the gripper
                # exclusion and the border rule to the merged masks.
                seg_masks = []
                for m in grouped:
                    if exclude is not None:
                        m = m & ~exclude
                    if person_mask is not None:
                        m = m & ~person_mask
                    if not m.any():
                        continue
                    if args.drop_border and touches_border(
                            m, args.border_px):
                        continue
                    seg_masks.append(m)
                if seg_masks:
                    union = np.zeros_like(union)
                    for m in seg_masks:
                        union |= m
                else:
                    union = None
        if union is not None and union.any():
            pad = 12
            cands = []
            for i, m in enumerate(seg_masks):
                body = make_body_mask(m, args.body_open)
                fp = footprint_from_mask(body, depth, K, z_fallback=med)
                ys, xs = np.nonzero(body)
                if not xs.size:
                    continue
                bbox = (max(0, int(xs.min()) - pad),
                        max(0, int(ys.min()) - pad),
                        min(lr.shape[1], int(xs.max()) + pad + 1),
                        min(lr.shape[0], int(ys.max()) + pad + 1))
                cands.append((body, bbox, i, fp))

            # A thin segment touching a larger one is a protrusion
            # (antenna, cable, handle): skip it so HGGD cannot pick it.
            protrusion = set()
            for a, (ba, _bb, _ia, fpa) in enumerate(cands):
                if fpa is None:
                    continue
                thick = mask_thickness_m(ba, fpa["z_mm"], K)
                thin_measure = min(fpa["width"], thick)
                if thin_measure >= args.thin_width:
                    continue
                da = cv2.dilate(ba.astype(np.uint8),
                                np.ones((7, 7), np.uint8)).astype(bool)
                for b, (bb, _b2, _ib, _fpb) in enumerate(cands):
                    if a == b or bb.sum() <= ba.sum():
                        continue
                    if (da & bb).any():
                        protrusion.add(a)
                        break
            thin = 0
            for a, (body, bbox, i, fp) in enumerate(cands):
                if a in protrusion:
                    thin += 1
                    continue
                if fp is not None and fp["width"] < args.min_width:
                    thin += 1
                    continue
                seg_targets.append((body, bbox, i, fp))
            if thin:
                print(f"  skipped {thin} thin/protrusion segment(s)")
            if str(args.target_point or "").strip():
                try:
                    tu, tv = [float(v) for v in
                              str(args.target_point).split(",")[:2]]
                    if tu <= 1.0 and tv <= 1.0:
                        tu *= lr.shape[1]
                        tv *= lr.shape[0]
                    hit = [t for t in seg_targets
                           if t[0][int(round(tv)), int(round(tu))]]
                    if hit:
                        keep = hit[0][2]
                        seg_targets = [t for t in seg_targets if t[2] == keep]
                        print(f"  target point ({tu:.0f},{tv:.0f}) -> "
                              f"segment #{keep}")
                    else:
                        print(f"  warning: target point ({tu:.0f},{tv:.0f}) "
                              f"is not inside any kept segment")
                except (ValueError, IndexError):
                    print(f"  warning: bad --target-point {args.target_point!r}")
            seg_count = len(seg_targets)
            suppress = ~union
            outline = union
            mask_label = f"class-agnostic: {len(seg_targets)} object(s)"
            if thin:
                mask_label += f", {thin} thin part(s) ignored"
            ys, xs = np.nonzero(union)
            roi = (max(0, int(xs.min()) - pad),
                   max(0, int(ys.min()) - pad),
                   min(lr.shape[1], int(xs.max()) + pad + 1),
                   min(lr.shape[0], int(ys.max()) + pad + 1))
            seg_img = draw_segments(
                lr, seg_masks,
                [f"#{i}" for i in range(len(seg_masks))])
            cv2.imwrite(os.path.join(args.out, "05_segments.jpg"), seg_img)
            print(f"FastSAM: {time.time()-t0:.2f} s, "
                  f"{raw_count} raw -> {len(seg_masks)} grouped, "
                  f"{len(seg_targets)} kept, "
                  f"union {union.mean()*100:.1f}% of frame")
        else:
            print("warning: FastSAM segments are all outside the ROI")
    if args.mask:
        m = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise SystemExit(f"cannot read --mask {args.mask}")
        m = cv2.resize(m, (lr.shape[1], lr.shape[0]),
                       interpolation=cv2.INTER_NEAREST) > 127
        if exclude is not None:
            m = m & ~exclude
        if not m.any():
            raise SystemExit(f"--mask {args.mask} is empty")
        suppress = ~m
        if person_mask is not None:
            suppress = suppress | person_mask
        outline = m
        mask_label = "custom mask"
        ys, xs = np.nonzero(m)
        pad = 12
        roi = (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
               min(lr.shape[1], int(xs.max()) + pad + 1),
               min(lr.shape[0], int(ys.max()) + pad + 1))
    print(f"ROI {roi}  ({roi[2]-roi[0]}x{roi[3]-roi[1]})")

    model = HGGD(args.checkpoint, device=args.device)
    t0 = time.time()
    if (args.segment_all and args.seg_mode == "per-mask"):
        all2d, all6d = [], []
        st = {}
        best = None
        first_res = None
        for m, bbox, idx, fp in seg_targets:
            s_suppress = ~m
            if person_mask is not None:
                s_suppress = s_suppress | person_mask
            r = model.run(lr, depth, K,
                          model_size=(args.input_w, args.input_h),
                          depth_scale=scale, center_num=args.center_num,
                          topk=args.topk, max_width_m=args.max_width,
                          min_width_m=args.min_width,
                          z_min_mm=args.z_min, z_max_mm=args.z_max,
                          roi=bbox, ball_scale=args.ball_scale,
                          mask=s_suppress)
            if first_res is None:
                first_res = r
            for g in r["grasps2d"]:
                g["segment"] = idx
                g["roi"] = list(bbox)
            for g in r["grasps6d"]:
                g["segment"] = idx
                g["roi"] = list(bbox)
                g["source"] = "hggd"
            all2d.extend(r["grasps2d"])
            all6d.extend(r["grasps6d"])
            for k in ("total2d", "no_depth", "z_range", "width",
                      "few_points", "gamma"):
                st[k] = st.get(k, 0) + r["stats"].get(k, 0)
            if r["grasps6d"] and (best is None or
                                  r["grasps6d"][0]["score"] >
                                  best["grasps6d"][0]["score"]):
                best = r
            if args.fallback_2d and fp is not None:
                gg = geometric_grasp(fp, args.max_width, args.min_width,
                                     width_bias=args.width_bias)
                if gg is not None:
                    gg["segment"] = idx
                    gg["roi"] = list(bbox)
                    all6d.append(gg)
                    print(f"  segment {idx}: geometric grasp "
                          f"w={gg['width']*1000:.1f} mm "
                          f"({fp['length']*1000:.1f} mm long)")
        all6d.sort(key=lambda g: g["score"], reverse=True)
        all6d = all6d[:args.topk]
        base = best or first_res
        if base is None:
            # no segment at all: fall back to the union run for the heat-map
            r = model.run(lr, depth, K,
                          model_size=(args.input_w, args.input_h),
                          depth_scale=scale, center_num=args.center_num,
                          topk=args.topk, max_width_m=args.max_width,
                          min_width_m=args.min_width,
                          z_min_mm=args.z_min, z_max_mm=args.z_max,
                          roi=roi, ball_scale=args.ball_scale, mask=suppress)
            if args.segment_all and args.seg_mode == "per-mask":
                # every segment was filtered as thin: keep the heat-map but
                # do not resurrect the protrusion grasps from the union run
                res = dict(grasps2d=[], grasps6d=[], loc_map=r["loc_map"],
                           pts=r["pts"], uv=r["uv"], input=r["input"],
                           roi=r["roi"], stats=r["stats"])
                st = r["stats"]
            else:
                res = r
                st = r["stats"]
        else:
            res = dict(grasps2d=all2d, grasps6d=all6d,
                       loc_map=base["loc_map"], pts=base["pts"],
                       uv=base["uv"], input=base["input"],
                       roi=base["roi"], stats=st)
    else:
        res = model.run(lr, depth, K,
                        model_size=(args.input_w, args.input_h),
                        depth_scale=scale, center_num=args.center_num,
                        topk=args.topk, max_width_m=args.max_width,
                        min_width_m=args.min_width,
                        z_min_mm=args.z_min, z_max_mm=args.z_max, roi=roi,
                        ball_scale=args.ball_scale, mask=suppress)
        st = res["stats"]
    print(f"HGGD: {time.time()-t0:.2f} s  2D={len(res['grasps2d'])}  "
          f"6D={len(res['grasps6d'])}")
    print(f"  rejected: no-depth={st.get('no_depth', 0)} "
          f"z-outside={st.get('z_range', 0)} "
          f"width>{args.max_width*1000:.0f}mm={st.get('width', 0)} "
          f"few-points={st.get('few_points', 0)} "
          f"|gamma|>60deg={st.get('gamma', 0)}")

    # ---- outputs ----
    cv2.imwrite(os.path.join(args.out, "01_left_depth.jpg"),
                np.hstack([lr, depth_color(depth, base_roi)]))

    heat_img = draw_heatmap(lr, res["loc_map"], res["roi"],
                            suppress=suppress, outline=outline,
                            label=mask_label)
    cv2.rectangle(heat_img, (roi[0], roi[1]), (roi[2] - 1, roi[3] - 1),
                  (0, 255, 255), 1)
    cv2.imwrite(os.path.join(args.out, "02_heatmap.jpg"), heat_img)

    rect_img = draw_rects(lr, res["grasps6d"] or res["grasps2d"], roi,
                          args.input_w, args.input_h, K=K)
    cv2.rectangle(rect_img, (roi[0], roi[1]), (roi[2] - 1, roi[3] - 1),
                  (0, 255, 255), 1)
    cv2.imwrite(os.path.join(args.out, "03_grasps2d.jpg"), rect_img)
    cv2.imwrite(os.path.join(args.out, "04_grasps3d.jpg"),
                draw_axes(lr, res["grasps6d"], K))

    payload = dict(image=args.image, work=args.work,
                   depth_source=args.depth_source,
                   depth_median_mm=med, depth_scale=scale,
                   depth_fit=fit_stats,
                   segment_all=bool(args.segment_all),
                   segments=seg_count,
                   roi=list(roi), grasp2d=len(res["grasps2d"]),
                   person_masked_px=int(person_mask.sum())
                   if person_mask is not None else 0,
                   rejected=res["stats"],
                   grasps=[{k: g[k] for k in
                            ("translation", "rotation", "score", "width",
                             "theta", "gamma", "beta", "depth", "pixel",
                             "segment", "roi", "source")
                             if k in g}
                           for g in res["grasps6d"]])
    with open(os.path.join(args.out, "grasps.json"), "w") as f:
        json.dump(payload, f, indent=2)

    if res["grasps6d"]:
        pts, uv = res["pts"], res["uv"]
        step = max(1, len(pts) // 60000)
        rx0, ry0 = res["roi"][0], res["roi"][1]
        cols = lr[uv[::step, 1] + ry0, uv[::step, 0] + rx0][:, ::-1]
        save_ply(os.path.join(args.out, "cloud.ply"),
                 (pts[::step] * 1000.0).astype(np.float32), cols)
        print("\ntop grasps (camera frame, metres):")
        for g in res["grasps6d"][:8]:
            t = g["translation"]
            print(f"  score {g['score']:.3f}  Z {g['depth']*1000:7.1f} mm  "
                  f"w {g['width']*1000:5.1f} mm  "
                  f"XYZ ({t[0]:+.3f},{t[1]:+.3f},{t[2]:+.3f})  "
                  f"g/b {math.degrees(g['gamma']):+6.1f}/{math.degrees(g['beta']):+6.1f}")
    else:
        print("no 6-DoF grasp survived filtering")
        if res["grasps2d"]:
            rx0, ry0, rx1, ry1 = res["roi"]
            sx = (rx1 - rx0) / args.input_w
            sy = (ry1 - ry0) / args.input_h
            zs = [_median_depth(depth, rx0 + g["r"] * sx,
                                ry0 + g["c"] * sy, 3)
                  for g in res["grasps2d"]]
            zs = [z for z in zs if z > 0]
            print(f"  2D found {len(res['grasps2d'])} candidates, "
                  f"valid depth at centres: {len(zs)}"
                  + (f" (median {np.median(zs):.0f} mm)" if zs else ""))
        hints = []
        if st.get("no_depth", 0):
            hints.append("--depth-source fused (fill SGBM holes)")
        if st.get("width", 0):
            hints.append(f"predicted widths exceed {args.max_width*1000:.0f} mm; "
                         "move closer or tighten --roi")
        if st.get("z_range", 0):
            hints.append(f"centres outside {args.z_min:.0f}-{args.z_max:.0f} mm")
        if not args.roi:
            hints.append("--roi x0,y0,x1,y1 around the tabletop "
                         "(full room -> heat-map on the person/clutter)")
        if hints:
            print("  hints: " + "; ".join(hints))

    print(f"\nwrote {args.out}/01_left_depth.jpg ... 04_grasps3d.jpg, grasps.json")


if __name__ == "__main__":
    main()