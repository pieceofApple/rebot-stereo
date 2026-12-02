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
from mono_fusion import build_disparity         # noqa: E402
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


def stereo_depth(left, right, work_w):
    rect = cc.build_rectification(work_w)
    w, h = rect["size"]
    left = cv2.resize(left, (w, h), interpolation=cv2.INTER_AREA)
    right = cv2.resize(right, (w, h), interpolation=cv2.INTER_AREA)
    lr = cv2.remap(left, rect["left_map1"], rect["left_map2"], cv2.INTER_LINEAR)
    rr = cv2.remap(right, rect["right_map1"], rect["right_map2"], cv2.INTER_LINEAR)
    nd = max(16, min(256, cc.disparities_for_min_depth(rect["focal_px"], 180.0)))
    t0 = time.time()
    disp = build_disparity(lr, rr, nd)
    dt = time.time() - t0
    xyz = cv2.reprojectImageTo3D(disp, rect["Q"], handleMissingValues=True)
    z = np.nan_to_num(xyz[..., 2], nan=0.0, posinf=0.0, neginf=0.0)
    z[(z < 100) | (z > 6000)] = 0
    K = rect["P1"][:3, :3].copy()
    return lr, z.astype(np.float32), K, disp, dt


def depth_color(z):
    v = np.clip((z - 200.0) / (3000.0 - 200.0), 0, 1)
    v = (v * 255).astype(np.uint8)
    out = cv2.applyColorMap(255 - v, cv2.COLORMAP_JET)   # near red, far blue
    out[z <= 0] = 0
    return out


def draw_rects(img, grasps, iw, ih, limit=20):
    out = img.copy()
    sx, sy = img.shape[1] / iw, img.shape[0] / ih
    for g in grasps[:limit]:
        cx, cy = g["r"] * sx, g["c"] * sy
        w = g["width_px"] * sx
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


def draw_axes(img, grasps, K, limit=12):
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
    ap.add_argument("--depth-scale", default="auto",
                    help="'auto' scales the model depth channel so median=600 mm")
    ap.add_argument("--fx", type=float, default=None)
    ap.add_argument("--fy", type=float, default=None)
    ap.add_argument("--cx", type=float, default=None)
    ap.add_argument("--cy", type=float, default=None)
    ap.add_argument("--z-min", type=float, default=150.0, help="mm")
    ap.add_argument("--z-max", type=float, default=1000.0, help="mm")
    ap.add_argument("--dump-frame", action="store_true",
                    help="save the captured stereo pair next to the outputs")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    if args.rgb and args.depth:
        lr = cv2.imread(args.rgb, cv2.IMREAD_COLOR)
        depth = cv2.imread(args.depth, cv2.IMREAD_UNCHANGED).astype(np.float32)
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
        t_stereo = 0.0
    else:
        left, right = grab(args)
        h0, w0 = left.shape[:2]
        if args.dump_frame:
            cv2.imwrite(os.path.join(args.out, "frame_left.png"), left)
            cv2.imwrite(os.path.join(args.out, "frame_right.png"), right)
        t0 = time.time()
        lr, depth, K, disp, t_stereo = stereo_depth(left, right, args.work)
    valid = depth[depth > 0]
    med = float(np.median(valid)) if valid.size else 0.0
    if args.depth_scale == "auto":
        scale = 600.0 / med if med > 0 else 1.0
        scale = float(np.clip(scale, 0.3, 2.0))
    else:
        scale = float(args.depth_scale)

    print(f"stereo {args.work}px: {t_stereo*1000:.0f} ms, "
          f"depth median {med:.0f} mm, valid {valid.size/depth.size*100:.0f}%")
    print(f"model depth scale x{scale:.2f} (so median -> {med*scale:.0f} mm)")

    model = HGGD(args.checkpoint, device=args.device)
    t0 = time.time()
    res = model.run(lr, depth, K, model_size=(args.input_w, args.input_h),
                    depth_scale=scale, center_num=args.center_num,
                    topk=args.topk, max_width_m=args.max_width,
                    z_min_mm=args.z_min, z_max_mm=args.z_max)
    print(f"HGGD: {time.time()-t0:.2f} s  2D={len(res['grasps2d'])}  6D={len(res['grasps6d'])}")

    # ---- outputs ----
    cv2.imwrite(os.path.join(args.out, "01_left_depth.jpg"),
                np.hstack([lr, depth_color(depth)]))

    loc = res["loc_map"][0, 0].detach().cpu().numpy()
    loc = (loc - loc.min()) / (loc.max() - loc.min() + 1e-9)
    loc_img = cv2.resize(np.ascontiguousarray(loc.T), (lr.shape[1], lr.shape[0]))
    heat = cv2.applyColorMap((loc_img * 255).astype(np.uint8), cv2.COLORMAP_JET)
    cv2.imwrite(os.path.join(args.out, "02_heatmap.jpg"),
                cv2.addWeighted(lr, 0.45, heat, 0.55, 0))

    cv2.imwrite(os.path.join(args.out, "03_grasps2d.jpg"),
                draw_rects(lr, res["grasps2d"], args.input_w, args.input_h))
    cv2.imwrite(os.path.join(args.out, "04_grasps3d.jpg"),
                draw_axes(lr, res["grasps6d"], K))

    payload = dict(image=args.image, work=args.work, depth_median_mm=med,
                   depth_scale=scale, grasp2d=len(res["grasps2d"]),
                   grasps=[{k: g[k] for k in
                            ("translation", "rotation", "score", "width",
                             "theta", "gamma", "beta", "depth", "pixel")}
                           for g in res["grasps6d"]])
    with open(os.path.join(args.out, "grasps.json"), "w") as f:
        json.dump(payload, f, indent=2)

    if res["grasps6d"]:
        pts, uv = res["pts"], res["uv"]
        step = max(1, len(pts) // 60000)
        cols = lr[uv[::step, 1], uv[::step, 0]][:, ::-1]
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
        print("no 6-DoF grasp survived width/length filtering")
        if res["grasps2d"]:
            zs = []
            for g in res["grasps2d"]:
                zs.append(_median_depth(depth, g["r"] * (depth.shape[1] / args.input_w),
                                        g["c"] * (depth.shape[0] / args.input_h), 2))
            zs = [z for z in zs if z > 0]
            print(f"  2D found {len(res['grasps2d'])} candidates, "
                  f"valid depth at centres: {len(zs)}"
                  + (f" (median {np.median(zs):.0f} mm)" if zs else ""))
            if not zs:
                print("  hint: the centres have no stereo depth; point the camera "
                      "at a textured object 0.15-1.0 m away")

    print(f"\nwrote {args.out}/01_left_depth.jpg ... 04_grasps3d.jpg, grasps.json")


if __name__ == "__main__":
    main()