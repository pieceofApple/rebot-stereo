# -*- coding: utf-8 -*-
"""交互式双目测量网页：点击测深度 / 两点测直线距离 / YOLO 分割。

由 mono_fusion.py --web 启动：

    python3 mono_fusion.py --live --web --port 8080

浏览器打开 http://<本机IP>:8080/ ：

  - 点一下画面：测该像素的视差 / 深度 / 左目 XYZ
  - 点两下：测两点三维直线距离（可用直尺读数校验）
  - 右侧实例列表：点一下把 A 放到分割中心
  - “检测抓取”：冻结当前帧，跑 HGGD，显示最高分 6-DoF 抓取
  - 冻结画面、切换 fused / refined / stereo、显示/隐藏掩码

接口：
  /                 页面
  /stream           RGB MJPEG（已叠加掩码）
  /snapshot         当前 RGB JPEG
  /depth            深度图 MJPEG（?source=fused|refined|stereo）
  /depth_snapshot   当前深度图 JPEG
  /api/status       状态
  /api/measure      ?u=&v=&source=fused|refined|stereo
  /api/distance     ?u1=&v1=&u2=&v2=&source=
  /api/seg          实例列表（含中心点深度）
  /api/grasp        触发抓取检测（后台线程）
  /api/grasp_status 抓取检测进度 / 最高分抓取
  /api/freeze       ?on=1|0
  /api/overlay      ?on=1|0
  /api/depth_range  ?min=&max=（mm，深度伪彩色范围）
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(BASE, ".."))
GRASP_SCRIPT = os.path.join(ROOT, "tools", "hggd", "stereo_hggd.py")
# The B601-DM camera is wrist-mounted (eye-in-hand), so the gripper is
# rigidly fixed in the image.  It enters from the lower-right corner; this
# region is excluded from segmentation/grasp so the detector does not pick
# the robot's own jaw as the best "object".  Normalised x0,y0,x1,y1 and
# adjustable from the web UI (/api/exclude).
DEFAULT_GRIPPER_ROI = (0.50, 0.68, 1.0, 1.0)
COLORS = [
    ((80, 220, 120), "#50dc78"),
    ((255, 180, 60), "#ffb43c"),
    ((200, 90, 240), "#c85af0"),
    ((70, 210, 250), "#46d2fa"),
    ((120, 120, 255), "#7878ff"),
    ((250, 120, 180), "#fa78b4"),
]


def _load_html():
    path = os.path.join(BASE, "web_ui.html")
    try:
        with open(path, "r", encoding="utf-8") as fp:
            return fp.read()
    except OSError:
        return "<h1>web_ui.html 不存在</h1>"


class YoloSeg:
    """Ultralytics 实例分割封装；不可用时静默降级。"""

    def __init__(self, path, conf=0.35, imgsz=640, device="cpu", every=4):
        self.ok = False
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.device = device
        self.every = max(1, int(every))
        # ultralytics 导入时会把 cv2 线程数改成 1，这里记下来并恢复，
        # 否则 SGBM / DA2 会慢 4 倍。
        self._cv_threads = max(1, cv2.getNumThreads())
        if not path or not os.path.exists(path):
            print("[web] YOLO 权重不存在: %s" % path, flush=True)
            return
        try:
            import torch
            torch.set_num_threads(min(4, os.cpu_count() or 4))
            from ultralytics import YOLO
            self.model = YOLO(path)
            if getattr(self.model, "task", None) != "segment":
                raise RuntimeError("not segmentation weights")
            self.ok = True
            print("[web] YOLO ready: %s (%s)" % (path, self.device), flush=True)
        except Exception as exc:  # noqa: BLE001
            print("[web] YOLO 未启用: %s" % exc, flush=True)
        finally:
            cv2.setNumThreads(self._cv_threads)

    def infer(self, bgr):
        if not self.ok:
            return []
        try:
            res = self.model.predict(
                bgr, imgsz=self.imgsz, conf=self.conf, retina_masks=True,
                device=self.device, verbose=False)[0]
            if res.masks is None:
                return []
            names = res.names
            masks = res.masks.data.cpu().numpy()
            polys = res.masks.xy
            out = []
            h, w = bgr.shape[:2]
            for i, box in enumerate(res.boxes):
                mask = masks[i] > 0.5
                if mask.shape != (h, w):
                    mask = cv2.resize(mask.astype(np.uint8), (w, h),
                                      interpolation=cv2.INTER_NEAREST) > 0
                poly = None
                if i < len(polys) and len(polys[i]) >= 3:
                    poly = np.asarray(polys[i], np.float32)
                out.append({
                    "name": str(names[int(box.cls)]),
                    "conf": float(box.conf),
                    "bbox": [float(v) for v in box.xyxy[0].tolist()],
                    "mask": mask,
                    "poly": poly,
                })
            return out
        finally:
            cv2.setNumThreads(self._cv_threads)


class FastSeg:
    """Class-agnostic FastSAM wrapper with the same interface as YoloSeg.

    FastSAM segments "everything" with no class labels, so the measurement
    UI can list objects that YOLO (COCO 80) has never seen.
    """

    def __init__(self, path, conf=0.4, imgsz=640, device="cpu", every=6):
        self.ok = False
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.device = device
        self.every = max(1, int(every))
        self._cv_threads = max(1, cv2.getNumThreads())
        if not path or not os.path.exists(path):
            print("[web] FastSAM 权重不存在: %s" % path, flush=True)
            return
        try:
            import torch
            torch.set_num_threads(min(4, os.cpu_count() or 4))
            from ultralytics import FastSAM
            self.model = FastSAM(path)
            self.ok = True
            print("[web] FastSAM ready: %s (%s)" % (path, self.device),
                  flush=True)
        except Exception as exc:  # noqa: BLE001
            print("[web] FastSAM 未启用: %s" % exc, flush=True)
        finally:
            cv2.setNumThreads(self._cv_threads)

    def infer(self, bgr):
        if not self.ok:
            return []
        try:
            res = self.model.predict(
                bgr, imgsz=self.imgsz, conf=self.conf, retina_masks=True,
                device=self.device, verbose=False)[0]
            if res.masks is None:
                return []
            masks = res.masks.data.cpu().numpy()
            polys = res.masks.xy
            out = []
            h, w = bgr.shape[:2]
            for i, box in enumerate(res.boxes):
                mask = masks[i] > 0.5
                if mask.shape != (h, w):
                    mask = cv2.resize(mask.astype(np.uint8), (w, h),
                                      interpolation=cv2.INTER_NEAREST) > 0
                poly = None
                if i < len(polys) and len(polys[i]) >= 3:
                    poly = np.asarray(polys[i], np.float32)
                out.append({
                    "name": "object %d" % (i + 1),
                    "conf": float(box.conf),
                    "bbox": [float(v) for v in box.xyxy[0].tolist()],
                    "mask": mask,
                    "poly": poly,
                })
            return out
        finally:
            cv2.setNumThreads(self._cv_threads)


class MeasureServer:
    def __init__(self, port=8080, yolo_path="", conf=0.35, imgsz=640,
                 device="cpu", yolo_every=4, overlay=True,
                 depth_min=200.0, depth_max=1000.0, segmenter="yolo",
                 exclude_gripper=True, gripper_roi=None,
                 drop_border=True):
        self.port = int(port)
        self.html = _load_html()
        if segmenter == "fastsam":
            self.yolo = FastSeg(yolo_path, conf, imgsz, device, yolo_every)
        elif segmenter == "none":
            self.yolo = YoloSeg("", conf, imgsz, device, yolo_every)
        else:
            self.yolo = YoloSeg(yolo_path, conf, imgsz, device, yolo_every)
        self._overlay = bool(overlay)
        self._exclude_gripper = bool(exclude_gripper)
        self._drop_border = bool(drop_border)
        self._gripper_roi = tuple(float(v) for v in (
            gripper_roi if gripper_roi is not None
            else DEFAULT_GRIPPER_ROI))
        if len(self._gripper_roi) != 4:
            self._gripper_roi = tuple(DEFAULT_GRIPPER_ROI)
        self._depth_min = float(depth_min)
        self._depth_max = max(float(depth_max), self._depth_min + 1.0)
        self._range_gen = 0
        self._frozen = False
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._jpeg = None
        self._seq = 0
        self._depth_jpeg = {"fused": None, "refined": None, "stereo": None}
        self._depth_seq = {"fused": 0, "refined": 0, "stereo": 0}
        self._fps = 0.0
        self._left = None
        self._d_stereo = None
        self._d_fused = None
        self._d_refined = None
        self._valid = None
        self._Q = None
        self._K = None
        self._seg = []
        self._frame_idx = 0
        self._httpd = None
        self._thread = None
        # grasp detection (runs the HGGD CLI on the frozen frame)
        self._grasp = None
        self._grasp_result = None
        self._grasp_error = None
        self._grasp_running = False
        self._grasp_lock = threading.Lock()

    # ---------- 状态 ----------
    @property
    def frozen(self):
        return self._frozen

    def set_frozen(self, on):
        with self._cond:
            self._frozen = bool(on)
            self._cond.notify_all()

    def set_overlay(self, on):
        with self._cond:
            self._overlay = bool(on)

    def _gripper_px(self, shape):
        """Gripper exclusion ROI in pixels for a frame shape."""
        h, w = shape[:2]
        x0, y0, x1, y1 = self._gripper_roi
        if max(abs(v) for v in (x0, y0, x1, y1)) <= 1.0:
            x0, y0, x1, y1 = x0 * w, y0 * h, x1 * w, y1 * h
        x0, x1 = sorted((int(round(x0)), int(round(x1))))
        y0, y1 = sorted((int(round(y0)), int(round(y1))))
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        return x0, y0, x1, y1

    def set_exclude(self, on=None, roi=None):
        """Toggle / move the gripper exclusion region.

        ``roi`` is ``x0,y0,x1,y1`` either normalised (all values <= 1) or
        pixels.  The values are stored as given and resolved per frame.
        """
        with self._cond:
            if on is not None:
                self._exclude_gripper = bool(on)
            if roi is not None:
                try:
                    vals = [float(v) for v in roi]
                except (TypeError, ValueError):
                    return {"ok": False, "error": "roi must be 4 numbers"}
                if len(vals) != 4:
                    return {"ok": False, "error": "roi must be x0,y0,x1,y1"}
                if max(abs(v) for v in vals) <= 1.0:
                    x0, x1 = sorted((vals[0], vals[2]))
                    y0, y1 = sorted((vals[1], vals[3]))
                    if not (0.0 <= x0 < x1 <= 1.0 and
                            0.0 <= y0 < y1 <= 1.0):
                        return {"ok": False,
                                "error": "normalised roi must be 0<=x0<x1<=1 "
                                         "and 0<=y0<y1<=1"}
                    self._gripper_roi = (x0, y0, x1, y1)
                else:
                    if self._left is None:
                        return {"ok": False,
                                "error": "no frame yet; use normalised roi"}
                    h, w = self._left.shape[:2]
                    x0, x1 = sorted((vals[0], vals[2]))
                    y0, y1 = sorted((vals[1], vals[3]))
                    x0, x1 = max(0.0, min(w, x0)), max(0.0, min(w, x1))
                    y0, y1 = max(0.0, min(h, y0)), max(0.0, min(h, y1))
                    if x1 - x0 < 8 or y1 - y0 < 8:
                        return {"ok": False, "error": "roi too small"}
                    self._gripper_roi = (x0 / w, y0 / h, x1 / w, y1 / h)
            self._cond.notify_all()
        self._refresh_jpeg()
        with self._cond:
            return {"ok": True,
                    "exclude_gripper": self._exclude_gripper,
                    "gripper_roi": list(self._gripper_roi)}

    def set_depth_range(self, lo=None, hi=None):
        """Set the JET colour range (mm), re-encoding the current frame."""
        try:
            lo = float(lo) if lo is not None else self._depth_min
            hi = float(hi) if hi is not None else self._depth_max
        except (TypeError, ValueError):
            return {"ok": False, "error": "min/max must be numbers"}
        if not (lo >= 0 and hi > lo):
            return {"ok": False, "error": "require 0 <= min < max"}
        if hi - lo < 10:
            return {"ok": False, "error": "range must be at least 10 mm"}
        with self._cond:
            self._depth_min, self._depth_max = lo, hi
            self._range_gen += 1
            if self._Q is not None:
                for key, disp in (("fused", self._d_fused),
                                  ("refined", self._d_refined),
                                  ("stereo", self._d_stereo)):
                    buf = self._encode_depth(disp, self._Q)
                    if buf is not None:
                        self._depth_jpeg[key] = buf
                        self._depth_seq[key] += 1
            self._cond.notify_all()
            return {"ok": True,
                    "depth_range": [self._depth_min, self._depth_max]}

    # ---------- 抓取检测 ----------
    def _depth_mm(self, disp, q):
        xyz = cv2.reprojectImageTo3D(disp, q, handleMissingValues=True)
        z = np.nan_to_num(xyz[..., 2], nan=0.0, posinf=0.0, neginf=0.0)
        z[(z < 100) | (z > 6000)] = 0
        return z.astype(np.float32)

    def start_grasp(self):
        """Run HGGD on the current (preferably frozen) frame in a thread."""
        with self._grasp_lock:
            if self._grasp_running:
                return {"ok": True, "running": True}
            with self._lock:
                if self._left is None:
                    return {"ok": False, "error": "no frame yet"}
                left = self._left.copy()
                disp = (self._d_fused if self._d_fused is not None
                        else self._d_refined).copy()
                q = self._Q.copy()
                K = self._K.copy() if self._K is not None else None
                frame_idx = self._frame_idx
                gripper_roi = (tuple(self._gripper_roi)
                               if self._exclude_gripper else None)
                drop_border = self._drop_border
            if K is None:
                return {"ok": False, "error": "no camera intrinsics yet"}
            self._grasp_running = True
            self._grasp_error = None
            self._grasp_result = None
            threading.Thread(target=self._run_grasp,
                             args=(left, disp, q, K, frame_idx, gripper_roi,
                                   drop_border),
                             daemon=True).start()
        return {"ok": True, "running": True}

    def _run_grasp(self, left, disp, q, K, frame_idx, gripper_roi=None,
                   drop_border=True):
        t0 = time.time()
        tmp = None
        try:
            depth = self._depth_mm(disp, q)
            tmp = tempfile.mkdtemp(prefix="web_grasp_")
            rgb_path = os.path.join(tmp, "left.png")
            depth_path = os.path.join(tmp, "depth.png")
            out_dir = os.path.join(tmp, "out")
            cv2.imwrite(rgb_path, left)
            cv2.imwrite(depth_path,
                        np.clip(depth, 0, 65535).astype(np.uint16))
            cmd = [
                sys.executable, GRASP_SCRIPT,
                "--rgb", rgb_path, "--depth", depth_path,
                "--fx", "%.6f" % K[0, 0], "--fy", "%.6f" % K[1, 1],
                "--cx", "%.6f" % K[0, 2], "--cy", "%.6f" % K[1, 2],
                "--roi", "0,0,1,1",
                "--segment-all", "--no-exclude-person",
                "--out", out_dir,
            ]
            if gripper_roi is not None:
                cmd += ["--exclude-instances-roi",
                        "%.4f,%.4f,%.4f,%.4f" % gripper_roi]
            if drop_border:
                cmd.append("--drop-border")
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=180)
            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout or "")[-1500:]
                raise RuntimeError("grasp process failed:\n" + tail)
            with open(os.path.join(out_dir, "grasps.json")) as fp:
                data = json.load(fp)
            if os.environ.get("REBOT_GRASP_DEBUG"):
                dst = os.path.join(ROOT, "depth", "output", "web_grasp")
                os.makedirs(dst, exist_ok=True)
                for name in ("02_heatmap.jpg", "03_grasps2d.jpg",
                             "05_segments.jpg", "grasps.json"):
                    src = os.path.join(out_dir, name)
                    if os.path.exists(src):
                        shutil.copy2(src, os.path.join(dst, name))
            grasps = data.get("grasps") or []
            top = grasps[0] if grasps else None
            with self._lock:
                fresh = self._frozen and self._frame_idx == frame_idx
            if not fresh:
                with self._grasp_lock:
                    self._grasp_error = "frame changed; run again"
                    self._grasp_running = False
                return
            result = {
                "top": top,
                "count": len(grasps),
                "grasps": grasps[:3],
                "segments": data.get("segments"),
                "depth_median_mm": data.get("depth_median_mm"),
                "elapsed_s": round(time.time() - t0, 2),
            }
            with self._grasp_lock:
                self._grasp = top
                self._grasp_result = result
                self._grasp_error = None
                self._grasp_running = False
            self._refresh_jpeg()
            print("[web] grasp: %s" % (
                "none" if top is None else
                "score %.3f w=%.1fmm Z=%.1fmm" % (
                    top.get("score", 0), top.get("width", 0) * 1000,
                    top.get("depth", 0) * 1000)), flush=True)
        except Exception as exc:  # noqa: BLE001
            with self._grasp_lock:
                self._grasp = None
                self._grasp_result = None
                self._grasp_error = str(exc)
                self._grasp_running = False
            print("[web] grasp failed: %s" % exc, flush=True)
        finally:
            if tmp is not None:
                shutil.rmtree(tmp, ignore_errors=True)

    def grasp_status(self):
        with self._grasp_lock:
            return {"ok": True, "running": self._grasp_running,
                    "result": self._grasp_result,
                    "error": self._grasp_error}

    def _refresh_jpeg(self):
        with self._cond:
            if self._left is None:
                return
            img = self._annotate(self._left, self._seg)
            ok, jpg = cv2.imencode(".jpg", img,
                                    [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok:
                self._jpeg = jpg.tobytes()
                self._seq += 1
                self._cond.notify_all()

    # ---------- 主循环调用 ----------
    def update(self, left, res, fps=0.0):
        if self._frozen:
            return
        self._frame_idx += 1
        ds = res["d_stereo"]
        df = res["d_fused"]
        dr = res["d_refined"]
        valid = res["valid"]
        q = res["rect"]["Q"]

        seg = self._seg
        if self.yolo.ok and self._frame_idx % self.yolo.every == 0:
            try:
                seg = self.yolo.infer(left)
                for i, inst in enumerate(seg):
                    inst.update(self._instance_depth(inst, ds, df, dr, valid, q))
                    inst["color_bgr"], inst["color"] = COLORS[i % len(COLORS)]
            except Exception as exc:  # noqa: BLE001
                print("[web] YOLO infer failed: %s" % exc, flush=True)
                seg = self._seg

        img = self._annotate(left, seg)
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
        with self._lock:
            rng = (self._depth_min, self._depth_max)
            gen = self._range_gen
        depth_jpg = {
            "fused": self._encode_depth(df, q, rng),
            "refined": self._encode_depth(dr, q, rng),
            "stereo": self._encode_depth(ds, q, rng),
        }
        with self._cond:
            self._left = left
            self._d_stereo = ds
            self._d_fused = df
            self._d_refined = dr
            self._valid = valid
            self._Q = q
            self._K = res["rect"]["P1"][:3, :3].copy()
            self._seg = seg
            self._grasp = None
            self._grasp_result = None
            self._fps = float(fps)
            if ok:
                self._jpeg = jpg.tobytes()
                self._seq += 1
            if gen == self._range_gen:
                for key, buf in depth_jpg.items():
                    if buf is not None:
                        self._depth_jpeg[key] = buf
                        self._depth_seq[key] += 1
            self._cond.notify_all()

    def _encode_depth(self, disp, q, depth_range=None):
        """视差 -> 深度(mm) -> JET 伪彩色 JPEG。"""
        if disp is None:
            return None
        # Z = (Q22*d + Q23) / (Q32*d + Q33)，对 stereoRectify 的 Q 与符号无关
        q22, q23 = float(q[2, 2]), float(q[2, 3])
        q32, q33 = float(q[3, 2]), float(q[3, 3])
        if abs(q23) < 1e-12 or abs(q32) < 1e-12:
            return None
        d = np.maximum(disp.astype(np.float32), 1e-6)
        den = q32 * d + q33
        den = np.where(np.abs(den) < 1e-9, 1e-9, den)
        z = (q22 * d + q23) / den
        lo, hi = depth_range if depth_range is not None else (
            self._depth_min, self._depth_max)
        span = hi - lo
        # 近红远蓝：z 越小 -> v 越大 -> JET 越红；z 越大 -> v 越小 -> 越蓝
        v = np.clip((hi - z) / span * 255.0, 0, 255).astype(np.uint8)
        col = cv2.applyColorMap(v, cv2.COLORMAP_JET)
        col[disp <= 0] = (0, 0, 0)
        ok, buf = cv2.imencode(".jpg", col, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buf.tobytes() if ok else None

    # ---------- 三维换算 ----------
    @staticmethod
    def _project(u, v, d, q):
        out = q @ np.array([u, v, d, 1.0], np.float64)
        if abs(out[3]) < 1e-9:
            return None
        return out[:3] / out[3]

    @classmethod
    def _measure_arrays(cls, u, v, source, ds, df, dr, valid, q):
        h, w = ds.shape
        ui, vi = int(round(u)), int(round(v))
        if not (0 <= ui < w and 0 <= vi < h):
            return {"ok": False, "u": ui, "v": vi, "source": "none"}
        r = 3
        y0, y1 = max(0, vi - r), min(h, vi + r + 1)
        x0, x1 = max(0, ui - r), min(w, ui + r + 1)
        pv = valid[y0:y1, x0:x1]
        pd = ds[y0:y1, x0:x1]
        count = int(pv.sum())
        stereo_d = float(np.median(pd[pv])) if count >= 5 else 0.0
        px_stereo = float(ds[vi, ui]) if ds[vi, ui] > 0 else stereo_d
        px_fused = float(df[vi, ui]) if df[vi, ui] > 0 else 0.0
        px_ref = float(dr[vi, ui]) if dr[vi, ui] > 0 else 0.0
        if source == "stereo":
            d, src = px_stereo, ("stereo" if px_stereo > 0 else "none")
        elif source == "fused":
            if px_fused > 0:
                d, src = px_fused, "fused"
            elif px_stereo > 0:
                d, src = px_stereo, "stereo"
            else:
                d, src = 0.0, "none"
        else:
            if px_ref > 0:
                d, src = px_ref, "refined"
            elif px_stereo > 0:
                d, src = px_stereo, "stereo"
            else:
                d, src = 0.0, "none"
        out = {"ok": False, "u": ui, "v": vi, "source": src,
               "disparity": float(d), "stereo_valid": count >= 5,
               "valid_count": count}
        if d <= 0:
            return out
        xyz = cls._project(ui, vi, d, q)
        if xyz is None:
            return out
        out.update(ok=True, x_mm=float(xyz[0]), y_mm=float(xyz[1]),
                   depth_mm=float(xyz[2]))
        return out

    def measure(self, u, v, source="fused"):
        with self._lock:
            if self._left is None:
                return {"ok": False, "error": "no frame yet"}
            ds, df, dr = self._d_stereo, self._d_fused, self._d_refined
            valid, q = self._valid, self._Q
        return self._measure_arrays(u, v, source, ds, df, dr, valid, q)

    def distance(self, u1, v1, u2, v2, source="fused"):
        a = self.measure(u1, v1, source)
        b = self.measure(u2, v2, source)
        if not (a.get("ok") and b.get("ok")):
            return {"ok": False, "a": a, "b": b}
        pa = np.array([a["x_mm"], a["y_mm"], a["depth_mm"]], np.float64)
        pb = np.array([b["x_mm"], b["y_mm"], b["depth_mm"]], np.float64)
        dv = pb - pa
        return {
            "ok": True, "a": a, "b": b,
            "dist_mm": float(np.linalg.norm(dv)),
            "dist_xy_mm": float(np.hypot(dv[0], dv[1])),
            "dx_mm": float(dv[0]), "dy_mm": float(dv[1]), "dz_mm": float(dv[2]),
            "dist_px": float(np.hypot(u2 - u1, v2 - v1)),
        }

    def _instance_depth(self, inst, ds, df, dr, valid, q, source="fused"):
        mask = inst["mask"]
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            return {"ok": False, "centroid": [0, 0]}
        cx, cy = int(round(xs.mean())), int(round(ys.mean()))
        use = mask if source != "stereo" else (mask & (ds > 0))
        if source == "stereo":
            dmap = ds
        elif source == "fused":
            dmap = df
        else:
            dmap = dr
        ys, xs = np.nonzero(use)
        d = dmap[ys, xs].astype(np.float64)
        keep = d > 0
        if int(keep.sum()) < 12:
            out = self._measure_arrays(cx, cy, source, ds, df, dr, valid, q)
            out["centroid"] = [cx, cy]
            return out
        xs, ys, d = xs[keep], ys[keep], d[keep]
        vec = np.stack([xs, ys, d, np.ones_like(d)], 1)
        out = vec @ q.T
        wt = out[:, 3]
        good = np.abs(wt) > 1e-9
        xyz = out[good, :3] / wt[good][:, None]
        if xyz.shape[0] < 12:
            out = self._measure_arrays(cx, cy, source, ds, df, dr, valid, q)
            out["centroid"] = [cx, cy]
            return out
        med = np.median(xyz, axis=0)
        return {"ok": True, "centroid": [cx, cy],
                "x_mm": float(med[0]), "y_mm": float(med[1]),
                "depth_mm": float(med[2]), "source": source,
                "disparity": float(np.median(d))}

    # ---------- 绘制 / 编码 ----------
    def _draw_grasp(self, img, grasp):
        if not grasp or self._K is None:
            return img
        K = self._K
        try:
            x, y, z = [float(v) for v in grasp["translation"]]
            R = np.asarray(grasp["rotation"], np.float32)
            width = float(grasp.get("width", 0.0))
            depth = max(float(grasp.get("depth", z)), 1e-6)
        except (KeyError, TypeError, ValueError):
            return img
        out = img.copy()
        # 2D rectangle at the grasp pixel
        u, v = grasp.get("pixel", [0, 0])
        w_px = width * float(K[0, 0]) / depth
        h_px = 18.0
        th = float(grasp.get("theta", 0.0))
        corners = []
        for dx, dy in ((-w_px / 2, -h_px / 2), (w_px / 2, -h_px / 2),
                       (w_px / 2, h_px / 2), (-w_px / 2, h_px / 2)):
            corners.append((int(u + dx * math.cos(th) - dy * math.sin(th)),
                            int(v + dx * math.sin(th) + dy * math.cos(th))))
        cv2.polylines(out, [np.array(corners)], True, (0, 255, 255), 2,
                      cv2.LINE_AA)
        cv2.drawMarker(out, (int(u), int(v)), (0, 255, 255),
                       cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA)
        # 3D axes: column 0 = approach (red), 1 = closing (green), 2 = finger (blue)
        c = np.array([[x, y, z]], np.float32)
        ends = np.stack([c[0] + 0.03 * R[:, i] for i in range(3)])
        pts = np.vstack([c, ends])
        uv = np.stack([pts[:, 0] / np.maximum(pts[:, 2], 1e-6) * K[0, 0] + K[0, 2],
                       pts[:, 1] / np.maximum(pts[:, 2], 1e-6) * K[1, 1] + K[1, 2]],
                       axis=1).astype(int)
        for i, color in enumerate(((0, 0, 255), (0, 255, 0), (255, 0, 0))):
            cv2.line(out, tuple(uv[0]), tuple(uv[i + 1]), color, 2,
                     cv2.LINE_AA)
        label = "GRASP %.2f  w=%.0fmm  Z=%.0fmm" % (
            float(grasp.get("score", 0.0)), width * 1000, depth * 1000)
        (tw, tht), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                        0.52, 1)
        tx = int(max(4, min(int(u) - tw // 2, out.shape[1] - tw - 6)))
        ty = int(max(tht + 6, int(v) - h_px - 8))
        cv2.rectangle(out, (tx - 4, ty - tht - 4),
                      (tx + tw + 4, ty + bl + 2), (20, 20, 20), -1)
        cv2.putText(out, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, (0, 255, 255), 1, cv2.LINE_AA)
        return out

    def _gripper_indices(self, seg, shape):
        """Indices of the segments that make up the wrist gripper.

        ``gripper_roi`` only says *where* to look: a segment counts as the
        gripper when most of its pixels lie inside that region and it
        touches the bottom edge.  Only those instance masks are hidden or
        excluded, so tabletop objects overlapping the region stay visible.
        """
        if not self._exclude_gripper or not seg:
            return set()
        h, w = shape[:2]
        x0, y0, x1, y1 = self._gripper_px(shape)
        out = set()
        for i, inst in enumerate(seg):
            m = inst.get("mask")
            if m is None or m.shape[:2] != (h, w):
                continue
            area = float(m.sum())
            if area <= 0:
                continue
            inside = float(m[max(0, y0):y1, max(0, x0):x1].sum())
            if inside < 0.7 * area:
                continue
            ys, _xs = np.nonzero(m)
            if ys.size and int(ys.max()) >= h - 3:
                out.add(i)
        return out

    def _annotate(self, left, seg):
        img = left.copy()
        hidden = self._gripper_indices(seg, img.shape)

        if self._overlay and seg:
            ov = img.copy()
            drawn = []
            for i, inst in enumerate(seg):
                if i in hidden:
                    continue
                poly = inst.get("poly")
                if poly is None or len(poly) < 3:
                    continue
                pts = np.asarray(poly, np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(ov, [pts], inst["color_bgr"])
                drawn.append((pts, inst["color_bgr"]))
            if drawn:
                img = cv2.addWeighted(ov, 0.22, img, 0.78, 0)
            for pts, color in drawn:
                cv2.polylines(img, [pts], True, color, 2, cv2.LINE_AA)
            for i, inst in enumerate(seg):
                if i in hidden:
                    continue
                cx, cy = inst.get("centroid", [0, 0])
                color = inst["color_bgr"]
                cv2.drawMarker(img, (int(cx), int(cy)), color,
                               cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
                label = inst["name"]
                if inst.get("ok"):
                    label += " Z=%.0fmm" % inst["depth_mm"]
                (tw, th), bl = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                x = max(0, min(int(cx) + 8, img.shape[1] - tw - 6))
                y = max(th + 6, min(int(cy) - 8, img.shape[0] - bl - 4))
                cv2.rectangle(img, (x, y - th - 4), (x + tw + 6, y + bl + 2),
                              (20, 20, 20), -1)
                cv2.putText(img, label, (x + 3, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, color, 1, cv2.LINE_AA)
        if self._overlay and hidden:
            union = np.zeros(img.shape[:2], bool)
            for i in hidden:
                m = seg[i].get("mask")
                if m is not None:
                    union |= m.astype(bool)
            if union.any():
                cnts, _ = cv2.findContours(union.astype(np.uint8),
                                           cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(img, cnts, -1, (0, 140, 255), 1,
                                 cv2.LINE_AA)
                ys, xs = np.nonzero(union)
                ux, uy = int(xs.mean()), int(ys.min())
                cv2.putText(img, "gripper excluded (instance)",
                            (max(4, ux - 90), max(14, uy - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 140, 255), 1,
                            cv2.LINE_AA)
        if self._frozen:
            cv2.putText(img, "FROZEN", (img.shape[1] - 110, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2,
                        cv2.LINE_AA)
        img = self._draw_grasp(img, self._grasp)
        return img

    # ---------- 查询 ----------
    def status(self):
        with self._lock:
            left = self._left
            size = [int(left.shape[1]), int(left.shape[0])] if left is not None else [0, 0]
            return {"ok": True, "size": size, "fps": self._fps,
                    "frozen": self._frozen, "overlay": self._overlay,
                    "yolo": self.yolo.ok, "seg_count": len(self._seg),
                    "grasp_running": self._grasp_running,
                    "has_grasp": self._grasp is not None,
                    "exclude_gripper": self._exclude_gripper,
                    "drop_border": self._drop_border,
                    "gripper_roi": list(self._gripper_roi),
                    "depth_range": [self._depth_min, self._depth_max]}

    def segments(self):
        with self._lock:
            seg = list(self._seg)
            left = self._left
        hidden_idx = (self._gripper_indices(seg, left.shape)
                      if left is not None else set())
        out = []
        hidden = 0
        for i, inst in enumerate(seg):
            if i in hidden_idx:
                hidden += 1
                continue
            item = {"name": inst.get("name", "object"),
                    "conf": inst.get("conf", 0.0),
                    "color": inst.get("color", "#50dc78"),
                    "centroid": inst.get("centroid", [0, 0]),
                    "ok": bool(inst.get("ok")),
                    "bbox": inst.get("bbox", [])}
            for key in ("depth_mm", "x_mm", "y_mm", "disparity"):
                if inst.get(key) is not None:
                    item[key] = float(inst[key])
            out.append(item)
        return {"ok": True, "instances": out, "count": len(out),
                "excluded": hidden}

    # ---------- 推流 ----------
    def snapshot(self):
        with self._lock:
            return self._jpeg

    def wait_jpeg(self, last_seq, timeout=2.0):
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout)
            return self._jpeg, self._seq

    def depth_snapshot(self, source="fused"):
        with self._lock:
            return self._depth_jpeg.get(source)

    def wait_depth(self, source, last_seq, timeout=2.0):
        with self._cond:
            seq = self._depth_seq.get(source, 0)
            if seq == last_seq:
                self._cond.wait(timeout)
            return (self._depth_jpeg.get(source),
                    self._depth_seq.get(source, 0))

    # ---------- 服务 ----------
    def start(self):
        handler = type("_MeasureHandler", (_Handler,), {"srv": self})
        self._httpd = ThreadingHTTPServer(("0.0.0.0", self.port), handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever,
                                        daemon=True)
        self._thread.start()
        return self.port

    def stop(self):
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None


class _Handler(BaseHTTPRequestHandler):
    srv = None

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)
        srv = self.srv
        try:
            if path in ("/", "/index.html"):
                self._send(srv.html.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/stream":
                self._stream(srv)
            elif path == "/snapshot":
                data = srv.snapshot()
                if data is None:
                    self.send_error(503, "no frame yet")
                else:
                    self._send(data, "image/jpeg")
            elif path == "/depth":
                src = query.get("source", ["fused"])[0]
                if src not in ("fused", "refined", "stereo"):
                    src = "fused"
                self._stream_depth(srv, src)
            elif path == "/depth_snapshot":
                src = query.get("source", ["fused"])[0]
                if src not in ("fused", "refined", "stereo"):
                    src = "fused"
                data = srv.depth_snapshot(src)
                if data is None:
                    self.send_error(503, "no frame yet")
                else:
                    self._send(data, "image/jpeg")
            elif path == "/api/status":
                self._json(srv.status())
            elif path == "/api/measure":
                self._json(srv.measure(
                    float(query.get("u", ["0"])[0]),
                    float(query.get("v", ["0"])[0]),
                    query.get("source", ["fused"])[0]))
            elif path == "/api/distance":
                self._json(srv.distance(
                    float(query.get("u1", ["0"])[0]),
                    float(query.get("v1", ["0"])[0]),
                    float(query.get("u2", ["0"])[0]),
                    float(query.get("v2", ["0"])[0]),
                    query.get("source", ["fused"])[0]))
            elif path == "/api/seg":
                self._json(srv.segments())
            elif path == "/api/grasp":
                self._json(srv.start_grasp())
            elif path == "/api/grasp_status":
                self._json(srv.grasp_status())
            elif path == "/api/freeze":
                on = query.get("on", ["1"])[0].lower() not in ("0", "false", "no", "")
                srv.set_frozen(on)
                self._json({"ok": True, "frozen": srv.frozen})
            elif path == "/api/overlay":
                on = query.get("on", ["1"])[0].lower() not in ("0", "false", "no", "")
                srv.set_overlay(on)
                self._json({"ok": True, "overlay": on})
            elif path == "/api/exclude":
                on = query.get("on", [None])[0]
                if on is not None:
                    on = on.lower() not in ("0", "false", "no", "")
                roi = query.get("roi", [None])[0]
                self._json(srv.set_exclude(
                    on=on, roi=(roi.split(",") if roi else None)))
            elif path == "/api/depth_range":
                lo = query.get("min", [None])[0]
                hi = query.get("max", [None])[0]
                self._json(srv.set_depth_range(lo, hi))
            else:
                self.send_error(404)
        except Exception as exc:  # noqa: BLE001
            self._json({"ok": False, "error": str(exc)})

    def _send(self, data, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send(data, "application/json; charset=utf-8")

    def _stream(self, srv):
        self._stream_loop(lambda last: srv.wait_jpeg(last))

    def _stream_depth(self, srv, source):
        self._stream_loop(lambda last: srv.wait_depth(source, last))

    def _stream_loop(self, getter):
        self.send_response(200)
        self.send_header(
            "Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Pragma", "no-cache")
        self.end_headers()
        last = -1
        try:
            while True:
                data, seq = getter(last)
                if data is None:
                    time.sleep(0.05)
                    continue
                last = seq
                self.wfile.write(b"--frame\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(
                    ("Content-Length: %d\r\n\r\n" % len(data)).encode())
                self.wfile.write(data)
                self.wfile.write(b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass