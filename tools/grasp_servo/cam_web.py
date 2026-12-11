# -*- coding: utf-8 -*-
"""Grasp pipeline web view: RGB + FastSAM + depth + HGGD result.

订阅抓取管线的 ROS 话题，在网页上同时显示四路画面：

  /s/rgb    RGB + TCP 投影 + 笔帽检测 + HGGD 抓取点
  /s/seg    FastSAM 实例分割
  /s/depth  融合深度图（JET 伪彩色）
  /s/hggd   HGGD 检测结果文本

http://<host>:8080/
"""
import argparse
import json
import threading
import time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rclpy
from rclpy.duration import Duration as RosDuration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from geometry_msgs.msg import PoseArray, PoseStamped
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener
from rs_jaw_axis import (
    axis_point_at_depth, jaw_axis_optical, jaw_axis_pixels, project_axis_point, stereo_target_view,
)

W, H = 640, 360
PANELS = ("rgb", "right", "seg", "depth", "sdepth", "hggd")

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>grasp view</title>
<style>
 body{margin:0;background:#0c0c0c;color:#ddd;font-family:monospace}
 h1{font-size:15px;margin:8px 10px;font-weight:normal;color:#9fe}
 .grid{display:grid;grid-template-columns:1fr 1fr;gap:6px;padding:0 6px 6px}
 .cell{position:relative;background:#000}
 .cell img{width:100%;display:block}
 .cap{position:absolute;left:6px;top:4px;font-size:12px;color:#7f7;
      background:rgba(0,0,0,.45);padding:1px 5px;border-radius:3px}
 button{background:#1d3b2a;color:#9fe;border:1px solid #2e6b4a;
        padding:5px 10px;margin-left:8px;cursor:pointer;font-family:monospace}
</style></head>
<body>
<h1>grasp pipeline &mdash; RGB / FastSAM / depth / HGGD
<button onclick="fetch('/detect')">run HGGD detect</button></h1>
<div class="grid">
 <div class="cell"><span class="cap">left + TCP</span><img src="/s/rgb"></div>
 <div class="cell"><span class="cap">right</span><img src="/s/right"></div>
 <div class="cell"><span class="cap">FastSAM (left)</span><img src="/s/seg"></div>
 <div class="cell"><span class="cap">depth (fused)</span><img src="/s/depth"></div>
 <div class="cell"><span class="cap">depth (stereo-only)</span><img src="/s/sdepth"></div>
 <div class="cell"><span class="cap">HGGD</span><img src="/s/hggd"></div>
</div>
<script>
document.querySelectorAll('img').forEach(function(v){
  v.onerror=function(){setTimeout(function(){v.src=v.src.split('?')[0]+'?'+Date.now();},1000);};
});
</script>
</body></html>
"""


def draw_base_grid(img, R, tv, K, baseline=0.0, step=0.05):
    if R is None or tv is None or K is None:
        return
    tc = np.asarray(tv, float) + (R @ np.array([baseline, 0.0, 0.0]) if baseline else 0.0)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    def proj(p):
        pc = R.T @ (p - tc)
        if pc[2] <= 0.03:
            return None
        return (int(fx * pc[0] / pc[2] + cx), int(fy * pc[1] / pc[2] + cy))

    def line(pts, col, th=1):
        prev = None
        for p in pts:
            if p is None:
                prev = None
                continue
            if prev is not None:
                cv2.line(img, prev, p, col, th, cv2.LINE_AA)
            prev = p

    xs = np.arange(0.0, 0.75, step)
    ys = np.arange(-0.40, 0.50, step)
    yy = np.linspace(-0.45, 0.55, 120)
    xx = np.linspace(-0.05, 0.80, 120)
    for x in xs:
        line([proj(np.array([x, y, 0.0])) for y in yy], (95, 95, 95))
    for y in ys:
        line([proj(np.array([x, y, 0.0])) for x in xx], (95, 95, 95))
    o = proj(np.array([0.0, 0.0, 0.0]))
    if o:
        for vec, col, lab in ((np.array([0.15, 0, 0]), (0, 0, 255), "+X"),
                              (np.array([0, 0.15, 0]), (0, 255, 0), "+Y")):
            p = proj(vec)
            if p:
                cv2.arrowedLine(img, o, p, col, 2, tipLength=0.08)
                cv2.putText(img, lab, (p[0] + 4, p[1] + 4), 0, 0.6, col, 2)
        cv2.circle(img, o, 4, (255, 255, 255), -1)
        cv2.putText(img, "O", (o[0] + 6, o[1] - 6), 0, 0.6, (255, 255, 255), 2)
    for x in xs:
        if int(round(x * 1000)) % 100 == 0:
            p = proj(np.array([x, 0.30, 0.0]))
            if p and 0 <= p[0] < img.shape[1] and 0 <= p[1] < img.shape[0]:
                cv2.putText(img, "%d" % int(round(x * 1000)), (p[0] - 10, p[1] - 4),
                            0, 0.45, (255, 255, 0), 1)
    for y in ys:
        if int(round(y * 1000)) % 100 == 0:
            p = proj(np.array([0.55, y, 0.0]))
            if p and 0 <= p[0] < img.shape[1] and 0 <= p[1] < img.shape[0]:
                cv2.putText(img, "%d" % int(round(y * 1000)), (p[0] + 2, p[1] - 3),
                            0, 0.45, (255, 255, 0), 1)


class Server:
    def __init__(self, port=8080, hardware=False):
        self.port = port
        self.hardware = hardware
        self.status = "等待真机执行脚本"
        self.frame_size = None
        self.page = PAGE
        if hardware:
            self.page = (PAGE.replace("grasp pipeline &mdash; RGB / FastSAM / depth / HGGD",
                                      "B601-DM hardware &mdash; approach direction / FastSAM / depth / HGGD")
                         .replace("""<button onclick="fetch('/detect')">run HGGD detect</button>""",
                                  '<span id="status"></span><button id="select">框选左目目标</button> '
                                  '<code id="bbox"></code>')
                         .replace("left + TCP", "left + NanoTrack + approach")
                         .replace('<img src="/s/rgb">', '<img id="left-camera" src="/s/rgb">' )
                         .replace('class="cap">right<', 'class="cap">right + NanoTrack + approach<')
                         .replace("</script>", """setInterval(async function() {
  try { document.getElementById('status').textContent = (await (await fetch('/status')).text()); } catch(e) {}
}, 500);
const camera = document.getElementById('left-camera');
const overlay = document.createElement('div');
overlay.style.cssText = 'position:absolute;border:2px solid #ffd54a;pointer-events:none;display:none';
camera.parentElement.append(overlay);
let selecting = false, origin = null;
document.getElementById('select').onclick = () => {
  selecting = true;
  camera.style.cursor = 'crosshair';
  document.getElementById('bbox').textContent = '在左目画面拖动鼠标';
};
function position(e) {
  const r = camera.getBoundingClientRect();
  return [Math.min(1, Math.max(0, (e.clientX-r.left)/r.width)),
          Math.min(1, Math.max(0, (e.clientY-r.top)/r.height))];
}
camera.onpointerdown = e => {
  if (!selecting) return;
  e.preventDefault();
  origin = position(e);
  camera.setPointerCapture(e.pointerId);
};
camera.onpointermove = e => {
  if (!origin) return;
  const p = position(e);
  overlay.style.display = 'block';
  overlay.style.left = 100 * Math.min(p[0], origin[0]) + '%';
  overlay.style.top = 100 * Math.min(p[1], origin[1]) + '%';
  overlay.style.width = 100 * Math.abs(p[0]-origin[0]) + '%';
  overlay.style.height = 100 * Math.abs(p[1]-origin[1]) + '%';
};
camera.onpointerup = async e => {
  if (!origin) return;
  const a = origin, b = position(e);
  origin = null;
  selecting = false;
  camera.style.cursor = '';
  try {
    const [w,h] = await (await fetch('/image-size')).json();
    const x = Math.min(w-1, Math.floor(w*Math.min(a[0],b[0])));
    const y = Math.min(h-1, Math.floor(h*Math.min(a[1],b[1])));
    const bw = Math.min(w, Math.ceil(w*Math.max(a[0],b[0]))) - x;
    const bh = Math.min(h, Math.ceil(h*Math.max(a[1],b[1]))) - y;
    document.getElementById('bbox').textContent = bw > 1 && bh > 1 ?
      `--bbox ${x} ${y} ${bw} ${bh}` : '请拖出有效目标框';
  } catch(e) { document.getElementById('bbox').textContent = '等待左目画面'; }
};
</script>"""))
        self.lock = threading.Lock()
        self.jpeg = dict.fromkeys(PANELS)
        self.seq = dict.fromkeys(PANELS, 0)
        self.detect = threading.Event()
        self.running = True

    def set(self, name, bgr):
        ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if ok:
            with self.lock:
                self.jpeg[name] = enc.tobytes()
                self.seq[name] += 1

    def start(self):
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path == "/image-size" and outer.hardware:
                    if outer.frame_size is None:
                        self.send_error(503)
                        return
                    body = json.dumps(outer.frame_size).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/status":
                    body = outer.status.encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/detect":
                    if outer.hardware:
                        self.send_error(404)
                        return
                    outer.detect.set()
                    body = b"triggered"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/" or self.path.startswith("/?"):
                    body = outer.page.encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path in ("/stream", "/s/rgb"):
                    name = "rgb"
                elif self.path.startswith("/s/"):
                    name = self.path[3:].split("?")[0]
                    if name not in outer.jpeg:
                        self.send_error(404)
                        return
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type",
                                 "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                last = -1
                try:
                    while outer.running:
                        with outer.lock:
                            data, seq = outer.jpeg[name], outer.seq[name]
                        if data is None or seq == last:
                            time.sleep(0.02)
                            continue
                        last = seq
                        self.wfile.write(b"--frame\r\n")
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass

        srv = ThreadingHTTPServer(("0.0.0.0", self.port), H)
        srv.daemon_threads = True
        self.httpd = srv
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print("web on %d" % self.port, flush=True)


SERVER = None


def draw_motion_line(img, p0, p1, R, tv, K, baseline=0.0):
    """Predicted motion line: gripper centre-axis origin -> target, in this eye."""
    if p0 is None or p1 is None or R is None or tv is None or K is None:
        return
    tc = np.asarray(tv, float) + (R @ np.array([baseline, 0.0, 0.0]) if baseline else 0.0)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    def proj(p):
        pc = R.T @ (np.asarray(p, float) - tc)
        if pc[2] <= 0.03:
            return None
        return (int(round(fx * pc[0] / pc[2] + cx)),
                int(round(fy * pc[1] / pc[2] + cy)))

    a = proj(p0)
    b = proj(p1)
    visible = False
    if a is not None and b is not None:
        height, width = img.shape[:2]
        visible, start, finish = cv2.clipLine((0, 0, width, height), a, b)
        if visible and start != finish:
            cv2.arrowedLine(img, start, finish, (255, 0, 0), 3, cv2.LINE_AA, tipLength=0.15)
    if a is not None:
        cv2.circle(img, a, 6, (255, 0, 0), 2)
        cv2.putText(img, "MOVE", (a[0] + 8, a[1] + 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 0, 0), 1, cv2.LINE_AA)

    return visible and start != finish


def draw_hardware_direction(img, start, target, rotation, camera, intrinsics, baseline=0.):
    if start is None or target is None or rotation is None:
        return
    if draw_motion_line(img, start, target, rotation, camera, intrinsics, baseline):
        return
    # The tool origin may sit outside the wrist image. In that case show the
    # same command vector in the camera axes instead of an invented projection.
    vector = rotation.T @ (target - start)
    height, width = img.shape[:2]
    origin = np.array([width - 99, height - 73])
    lateral = vector[:2]
    if np.linalg.norm(lateral) > 0.001:
        direction = np.rint(39 * lateral / np.linalg.norm(lateral)).astype(int)
        cv2.arrowedLine(img, tuple(origin), tuple(origin + direction), (255, 170, 15),
                        2, cv2.LINE_AA, tipLength=0.25)
    cv2.putText(img, f"camera XY / Z {vector[2] * 1000:+.0f} mm",
                (max(8, width - 235), height - 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 170, 15), 2, cv2.LINE_AA)


def draw_tool_axis(img, Re, te, R, tv, K, baseline=0.0, length=0.20):
    """Gripper centre-axis origin + predicted motion line (tool +x)."""
    if Re is None or te is None or R is None or tv is None or K is None:
        return
    tc = np.asarray(tv, float) + (R @ np.array([baseline, 0.0, 0.0]) if baseline else 0.0)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    def proj(p):
        pc = R.T @ (p - tc)
        if pc[2] <= 0.03:
            return None
        return (int(round(fx * pc[0] / pc[2] + cx)),
                int(round(fy * pc[1] / pc[2] + cy)))

    axis = Re[:, 0]
    axis = axis / max(1e-9, np.linalg.norm(axis))
    p0 = np.asarray(te, float)
    pts = [proj(p0 + axis * (length * i / 10.0)) for i in range(11)]
    for a, b in zip(pts, pts[1:]):
        if a is not None and b is not None:
            cv2.line(img, a, b, (0, 255, 0), 3, cv2.LINE_AA)
    o = proj(p0)
    tp = proj(p0 + axis * 0.0356)
    if tp is not None:
        cv2.circle(img, tp, 4, (255, 0, 255), -1)
        cv2.putText(img, "grip", (tp[0] + 6, tp[1] - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 0, 255), 1, cv2.LINE_AA)
    if o is not None:
        cv2.circle(img, o, 6, (0, 255, 0), 2)
        cv2.putText(img, "AXIS", (o[0] + 8, o[1] + 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 0), 1, cv2.LINE_AA)


def draw_rs_jaw_centerline(img, *, right=False):
    rear, tip = jaw_axis_pixels(img.shape, right=right)
    origin = tuple(np.rint(tip).astype(int))
    finish = tuple(np.rint(tip + tip - rear).astype(int))
    green = (0, 255, 0)
    cv2.arrowedLine(img, origin, finish, green, 3, cv2.LINE_AA, tipLength=0.12)
    cv2.circle(img, origin, 6, green, -1, cv2.LINE_AA)
    cv2.putText(img, "JAW CENTER / OPEN REF", (origin[0] + 8, origin[1] + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, green, 1, cv2.LINE_AA)


def draw_rs_motion(img, tip, delta, intrinsics, *, baseline=0., right=False, preview=False):
    if tip is None or delta is None or intrinsics is None:
        return
    points = np.array([tip, tip + delta]) - [baseline, 0., 0.]
    if np.any(points[:, 2] <= 0.03):
        return
    pixels = points @ intrinsics.T
    pixels = pixels[:, :2] / pixels[:, 2, None]
    _, origin = jaw_axis_pixels(img.shape, right=right)
    end = origin + pixels[1] - pixels[0]
    start, finish = (tuple(np.rint(point).astype(int)) for point in (origin, end))
    color = (0, 180, 255) if preview else (255, 230, 40)
    image_delta = end - origin
    pixel_length = np.linalg.norm(image_delta)
    if 0.5 <= pixel_length < 75:
        direction = image_delta / pixel_length
        for distance in np.arange(pixel_length + 5, 75, 10):
            dash_start = tuple(np.rint(origin + direction * distance).astype(int))
            dash_end = tuple(np.rint(origin + direction * min(distance + 5, 75)).astype(int))
            cv2.line(img, dash_start, dash_end, color, 2, cv2.LINE_AA)
    visible, a, b = cv2.clipLine((0, 0, img.shape[1], img.shape[0]), start, finish)
    if visible and a != b:
        cv2.arrowedLine(img, a, b, color, 2, cv2.LINE_AA, tipLength=0.25)
    cv2.circle(img, start, 6, (0, 255, 0), -1, cv2.LINE_AA)
    label = "ALIGN PREVIEW" if preview else "STEP"
    cv2.putText(img, f"{label} {np.linalg.norm(delta)*1000:.1f} mm / Z {delta[2]*1000:+.1f} mm",
                (12, img.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    cv2.putText(img, "Solid: step   Dashed: direction", (12, img.shape[0] - 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def pick_red_cap(img):
    """Return (u, v, bbox) of the pen's red cap (apple is more orange)."""
    b, g, r = (img[:, :, 0].astype(int), img[:, :, 1].astype(int),
               img[:, :, 2].astype(int))
    red = ((r > 140) & (g < 95) & (b < 95)).astype(np.uint8)
    red[:img.shape[0] // 4] = 0
    num, lab, st, ce = cv2.connectedComponentsWithStats(red, 8)
    best = None
    for i in range(1, num):
        a = int(st[i, cv2.CC_STAT_AREA])
        if a < 60:
            continue
        m = lab == i
        ratio = float(g[m].mean()) / max(1.0, float(r[m].mean()))
        if ratio > 0.20:          # orange (apple) rather than pure red
            continue
        if best is None or a > best[0]:
            best = (a, i, ratio)
    if best is None:
        return None
    i = best[1]
    return (float(ce[i][0]), float(ce[i][1]),
            tuple(int(v) for v in st[i, :4]))


class View(Node):
    def __init__(self, hardware=False, rs_overlay=False):
        super().__init__("hardware_grasp_monitor" if hardware else "grasp_web_view")
        self.hardware = hardware
        self.rs_handeye = None
        if rs_overlay:
            calibration = Path(__file__).parent / "strategies/rs_orange_pick/handeye.json"
            self.rs_handeye = np.asarray(json.loads(calibration.read_text())["T"])
        self.right_info = None
        self.hardware_seg = self.hardware_hggd = None
        self.direction = None
        self.direction_stamp = 0.0
        self.camera_frame = "rebot_hardware_camera_optical" if hardware else "camera_optical"
        stereo = "/rebot_hardware/stereo" if hardware else "/stereo"
        servo = "/rebot_hardware/servo" if hardware else "/servo"
        self.rgb = None
        self.right = None
        self.depth = None
        self.sdepth = None
        self.info = None
        self.rgb_seq = 0
        self.fps = 0.0
        self.t_last = 0.0
        self.lock = threading.Lock()

        self.seg = None            # (masks, boxes, labels) latest FastSAM
        self.seg_rgb_seq = -1
        self.seg_ms = 0.0

        self.hggd = {}
        self.hggd_msg = ""
        self.grasp_base = None     # PoseStamped position in base_link

        self.buf = Buffer()
        TransformListener(self.buf, self)

        self.create_subscription(Image, stereo + "/left/image_raw", self._a,
                                 qos_profile_sensor_data)
        self.create_subscription(Image, stereo + "/depth", self._d,
                                 qos_profile_sensor_data)
        self.create_subscription(Image, stereo + "/depth_stereo", self._sd,
                                 qos_profile_sensor_data)
        self.create_subscription(Image, stereo + "/right/image_raw", self._r,
                                 qos_profile_sensor_data)
        self.create_subscription(CameraInfo, stereo + "/left/camera_info", self._i,
                                 qos_profile_sensor_data)
        if rs_overlay:
            self.create_subscription(CameraInfo, stereo + "/right/camera_info",
                                     lambda msg: setattr(self, "right_info", msg),
                                     qos_profile_sensor_data)
        self.create_subscription(String, "/rebot_stereo_grasp/debug", self._dbg, 10)
        self.create_subscription(PoseStamped, "/rebot_stereo_grasp/grasp_pose",
                                 self._gp, 10)
        self.track = None
        self.track_r = None
        self.track_ts = 0.0
        self.track_r_ts = 0.0
        self.create_subscription(String, servo + "/track", self._tr, 10)
        self.create_subscription(String, servo + "/track_r", self._trr, 10)

        self.detect_cli = self.create_client(Trigger, "/rebot_stereo_grasp/detect")
        self.detect_fut = None
        self.detect_t = 0.0

        if hardware:
            self.create_subscription(Image, "/rebot_hardware/servo/fastsam", self._hardware_seg,
                                     qos_profile_sensor_data)
            self.create_subscription(Image, "/rebot_hardware/servo/hggd", self._hardware_hggd,
                                     qos_profile_sensor_data)
            self.create_subscription(PoseArray, "/rebot_hardware/servo/direction", self._direction, 10)
            self.create_subscription(String, "/rebot_hardware/servo/status", self._status, 10)
            self.create_subscription(String, "/rebot_stereo_grasp/executor_status", self._status, 10)
        else:
            threading.Thread(target=self._seg_loop, daemon=True).start()
        self.create_timer(0.2, self._tick)

    def _hardware_seg(self, msg):
        self.hardware_seg = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)

    def _hardware_hggd(self, msg):
        self.hardware_hggd = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)

    def _status(self, msg):
        SERVER.status = msg.data
        if msg.data.startswith(("STOP:", "DONE:", "[EXEC][FAIL]", "[EXEC][DONE]")):
            self.direction = None

    def _direction(self, msg):
        if msg.header.frame_id == "base_link" and len(msg.poses) == 2:
            self.direction = tuple(np.array([p.position.x, p.position.y, p.position.z]) for p in msg.poses)
            self.direction_stamp = time.monotonic()

    # ---------------- subscriptions ----------------
    def _a(self, m):
        if self.hardware:
            SERVER.frame_size = (m.width, m.height)
        with self.lock:
            self.rgb = np.frombuffer(m.data, np.uint8).reshape(
                m.height, m.width, -1)[:, :, :3].copy()
            self.rgb_seq += 1

    def _sd(self, m):
        self.sdepth = np.frombuffer(m.data, np.float32).reshape(
            m.height, m.width).copy()

    def _r(self, m):
        self.right = np.frombuffer(m.data, np.uint8).reshape(
            m.height, m.width, -1)[:, :, :3].copy()

    def _d(self, m):
        self.depth = np.frombuffer(m.data, np.float32).reshape(
            m.height, m.width).copy()

    def _i(self, m):
        self.info = m

    def _tr(self, m):
        try:
            v = [float(a) for a in m.data.split(",")]
            if len(v) == 5:
                if v[0] > 0:
                    self.track = v[1:]
                    self.track_ts = time.time()
                else:                      # tracker stopped -> clear the box
                    self.track = None
        except Exception:
            pass

    def _trr(self, m):
        try:
            v = [float(a) for a in m.data.split(",")]
            if len(v) == 5:
                if v[0] > 0:
                    self.track_r = v[1:]
                    self.track_r_ts = time.time()
                else:
                    self.track_r = None
        except Exception:
            pass

    def _dbg(self, m):
        try:
            self.hggd = json.loads(m.data)
            self.hggd_msg = ""
        except Exception:
            self.hggd_msg = m.data

    def _gp(self, m):
        p = m.pose.position
        self.grasp_base = np.array([p.x, p.y, p.z])

    # ---------------- FastSAM background thread ----------------
    def _seg_loop(self):
        from ultralytics import FastSAM
        model = FastSAM("/workspace/yolo/FastSAM-s.pt")
        while True:
            with self.lock:
                rgb = None if self.rgb is None else self.rgb.copy()
                seq = self.rgb_seq
            if rgb is None or seq == self.seg_rgb_seq:
                time.sleep(0.3)
                continue
            t0 = time.time()
            try:
                res = model(rgb, device="cpu", retina_masks=True, imgsz=640,
                            conf=0.4, iou=0.9, verbose=False)[0]
                masks = (res.masks.data.cpu().numpy() > 0.5) \
                    if res.masks is not None else np.zeros((0, 0, 0))
                boxes = res.boxes.xyxy.cpu().numpy() \
                    if res.boxes is not None else np.zeros((0, 4))
            except Exception as exc:
                print("FastSAM error", exc, flush=True)
                time.sleep(2.0)
                continue
            self.seg = (masks, boxes)
            self.seg_rgb_seq = seq
            self.seg_ms = (time.time() - t0) * 1000.0

    # ---------------- TF helpers ----------------
    def _tf(self, parent, child):
        try:
            tr = self.buf.lookup_transform(parent, child, Time(),
                                           timeout=RosDuration(seconds=0.05))
            q, t = tr.transform.rotation, tr.transform.translation
            x, y, z, w = q.x, q.y, q.z, q.w
            R = np.array([
                [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
            return R, np.array([t.x, t.y, t.z])
        except Exception:
            return None, None

    def _project(self, P, R, tv, K):
        pc = R.T @ (P - tv)
        if pc[2] <= 0:
            return None
        return (int(round(K[0, 0] * pc[0] / pc[2] + K[0, 2])),
                int(round(K[1, 1] * pc[1] / pc[2] + K[1, 2])))

    # ---------------- render ----------------
    def _poll_detect(self):
        if self.detect_fut is not None:
            if self.detect_fut.done():
                try:
                    r = self.detect_fut.result()
                    self.hggd_msg = r.message
                    print("detect:", r.success, r.message, flush=True)
                except Exception as exc:
                    print("detect failed", exc, flush=True)
                self.detect_fut = None
            return
        if SERVER.detect.is_set():
            SERVER.detect.clear()
            if not self.detect_cli.service_is_ready():
                print("detect service not ready", flush=True)
                return
            self.detect_fut = self.detect_cli.call_async(Trigger.Request())
            print("detect requested", flush=True)

    def _tick(self):
        try:
            return self._tick_inner()
        except Exception:
            import traceback
            traceback.print_exc()
            return None

    def _tick_inner(self):
        if not self.hardware:
            self._poll_detect()
        with self.lock:
            if self.rgb is None:
                return
            rgb = self.rgb.copy()
        h, w = rgb.shape[:2]
        R, tv = self._tf("base_link", self.camera_frame)
        Re, te = self._tf("base_link", "gripper_end" if self.rs_handeye is not None else "end_link")
        if self.rs_handeye is not None and Re is not None:
            R = Re @ self.rs_handeye[:3, :3]
            tv = te + Re @ self.rs_handeye[:3, 3]
        K = None
        if self.info is not None:
            K = np.asarray(self.info.k, float).reshape(3, 3)

        # drop stale boxes: tracker publishes ~20 Hz, so >2 s means it stopped
        if self.track is not None and time.time() - self.track_ts > 2.0:
            self.track = None
        if self.track_r is not None and time.time() - self.track_r_ts > 2.0:
            self.track_r = None

        # predicted-motion target: tracked object in base frame (stereo disparity)
        self.target_base = None
        if K is not None and R is not None and self.track is not None:
            tx, ty, tw, th = [float(v) for v in self.track]
            u = tx + tw / 2.0
            v = ty + th / 2.0
            z = None
            if self.track_r is not None:
                rx, ry, rw, rh = [float(v2) for v2 in self.track_r]
                dx = u - (rx + rw / 2.0)
                if dx > 2.0:
                    z = K[0, 0] * 0.05996 / dx
            if z is not None and 0.05 < z < 1.5:
                Pc = np.array([(u - K[0, 2]) / K[0, 0] * z,
                               (v - K[1, 2]) / K[1, 1] * z, z])
                self.target_base = R @ Pc + np.asarray(tv, float)

        now = time.time()
        if self.t_last:
            self.fps = 0.9 * self.fps + 0.1 / max(1e-3, now - self.t_last)
        self.t_last = now

        cap = pick_red_cap(rgb)
        tcp = None
        depth_tcp = -1.0
        if K is not None and R is not None and Re is not None:
            tcp = self._project(te, R, tv, K)
            if tcp is not None and self.depth is not None:
                win = self.depth[max(0, tcp[1]-15):tcp[1]+15,
                                 max(0, tcp[0]-15):tcp[0]+15]
                good = win[(win > 0.03) & (win < 2.0)]
                if good.size > 10:
                    depth_tcp = float(np.median(good))

        # ---- RGB panel ----
        img = rgb.copy()
        draw_base_grid(img, R, tv, K)
        active = self.direction if time.monotonic() - self.direction_stamp < 2. else None
        p0, p1 = (active or (None, None)) if self.hardware else (te, self.target_base)
        draw = draw_hardware_direction if self.hardware else draw_motion_line
        if self.rs_handeye is None:
            draw_tool_axis(img, Re, te, R, tv, K)
            draw(img, p0, p1, R, tv, K)
        else:
            draw_rs_jaw_centerline(img)
        motion_tip, motion_delta = None, None
        axis_target = None
        preview = False
        if self.rs_handeye is not None and K is not None and self.right_info is not None:
            projection = np.asarray(self.right_info.p).reshape(3, 4)
            stereo_baseline = -projection[0, 3] / projection[0, 0]
            motion_tip, axis = jaw_axis_optical(K, stereo_baseline, img.shape)
            if active is not None and Re is not None:
                motion_delta = R.T @ (p1 - p0)
            if self.track is not None and self.track_r is not None and abs(self.track_ts - self.track_r_ts) < 0.2:
                x, y, w_box, h_box = self.track
                rx, ry, rw, rh = self.track_r
                u, v = x + w_box / 2, y + h_box / 2
                disparity = u - (rx + rw / 2)
                if disparity > 2 and abs(v - (ry + rh / 2)) < 0.35 * min(h_box, rh):
                    depth = K[0, 0] * stereo_baseline / disparity
                    if 0.177 <= depth <= 0.65:
                        axis_target = axis_point_at_depth(motion_tip, axis, depth)
                        aim_px = project_axis_point(axis_target, K)
                        try:
                            view_px = stereo_target_view(aim_px, disparity, depth, img.shape, img.shape,
                                                        self.track, self.track_r)
                        except RuntimeError:
                            view_px = aim_px
                        steering_to_view = not np.allclose(aim_px, view_px)
                        if steering_to_view:
                            axis_target = np.linalg.solve(K, [*view_px, 1.]) * depth
                        aim = tuple(np.rint(project_axis_point(axis_target, K)).astype(int))
                        cv2.drawMarker(img, aim, (255, 255, 255), cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
                        if active is None:
                            offset = np.linalg.solve(K, [u, v, 1.]) * depth - motion_tip
                            lateral = offset - (offset @ axis) * axis
                            if steering_to_view:
                                lateral = np.linalg.solve(K, [u - view_px[0], v - view_px[1], 0.]) * depth
                            motion_delta = lateral * min(0.70, 0.010 / max(np.linalg.norm(lateral), 1e-9))
                            preview = True
            draw_rs_motion(img, motion_tip, motion_delta, K, preview=preview)
        if self.track is not None:
            tx, ty, tw, th = [int(v) for v in self.track]
            cv2.rectangle(img, (tx, ty), (tx+tw, ty+th), (0, 255, 255), 2)
            cv2.circle(img, (tx+tw//2, ty+th//2), 5, (0, 0, 255), -1)
            cv2.putText(img, "TRACK", (tx+2, max(12, ty-4)), 0, 0.55, (0, 255, 255), 2)
        lines = ["%.1f fps" % self.fps]
        if te is not None:
            lines.append("end  x%.3f y%.3f z%.3f" % (te[0], te[1], te[2]))
        if depth_tcp > 0:
            lines.append("depth@TCP %.3f m" % depth_tcp)
        if cap is not None:
            lines.append("pen cap px (%.0f,%.0f)" % (cap[0], cap[1]))
        if tcp is not None:
            cv2.drawMarker(img, tcp, (255, 0, 255), cv2.MARKER_CROSS, 30, 2)
            cv2.putText(img, "TCP", (tcp[0] + 10, tcp[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 1, cv2.LINE_AA)
        if cap is not None:
            cv2.circle(img, (int(cap[0]), int(cap[1])), 9, (0, 255, 0), 2)
        if not self.hardware and self.grasp_base is not None and K is not None and R is not None:
            gp = self._project(self.grasp_base, R, tv, K)
            if gp is not None:
                cv2.drawMarker(img, gp, (0, 200, 255), cv2.MARKER_DIAMOND, 22, 2)
                cv2.putText(img, "HGGD", (gp[0] + 10, gp[1] + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1,
                            cv2.LINE_AA)
        for i, s in enumerate(lines):
            cv2.putText(img, s, (10, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.58, (0, 255, 0), 1, cv2.LINE_AA)
        SERVER.set("rgb", cv2.resize(img, (W, H)))

        # ---- FastSAM panel ----
        seg_img = rgb.copy()
        masks, boxes = (self.seg if self.seg is not None else (np.zeros((0, 0, 0)), np.zeros((0, 4))))
        if masks.shape[0]:
            palette = np.random.RandomState(7).randint(40, 255, (masks.shape[0], 3))
            overlay = seg_img.copy()
            for i in range(masks.shape[0]):
                overlay[masks[i]] = palette[i]
            seg_img = cv2.addWeighted(overlay, 0.45, seg_img, 0.55, 0)
            for i in range(min(masks.shape[0], len(boxes))):
                x1, y1, x2, y2 = [int(v) for v in boxes[i][:4]]
                cv2.rectangle(seg_img, (x1, y1), (x2, y2), (255, 255, 255), 1)
                cv2.putText(seg_img, str(i), (x1 + 2, max(12, y1 - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                            cv2.LINE_AA)
        cv2.putText(seg_img, "%d inst  %.0f ms" % (masks.shape[0], self.seg_ms),
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 0), 1,
                    cv2.LINE_AA)
        if cap is not None:
            cv2.circle(seg_img, (int(cap[0]), int(cap[1])), 9, (0, 255, 0), 2)
        if self.hardware:
            seg_img = self.hardware_seg if self.hardware_seg is not None else np.zeros_like(rgb)
        SERVER.set("seg", cv2.resize(seg_img, (W, H)))

        # ---- depth panel ----
        if self.depth is not None:
            d = self.depth
            valid = (d > 0.03) & (d < 2.0)
            d8 = np.zeros_like(d, dtype=np.uint8)
            lo = hi = 0.0
            if valid.any():
                lo = float(np.percentile(d[valid], 5))
                hi = float(np.percentile(d[valid], 95))
                hi = max(hi, lo + 0.02)
                norm = np.clip((d - lo) / (hi - lo), 0, 1)
                d8 = (norm * 255).astype(np.uint8)
            dimg = cv2.applyColorMap(d8, cv2.COLORMAP_JET)
            dimg[~valid] = (20, 20, 20)
            cv2.putText(dimg, "range %.2f-%.2f m  valid %.0f%%" % (
                lo, hi, 100.0 * valid.mean()),
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                cv2.LINE_AA)
            if tcp is not None:
                cv2.drawMarker(dimg, tcp, (255, 255, 255), cv2.MARKER_CROSS, 24, 2)
        else:
            dimg = np.zeros((h, w, 3), np.uint8)
        SERVER.set("depth", cv2.resize(dimg, (W, H)))

        # ---- right panel ----
        if self.right is not None:
            rimg = self.right.copy()
            draw_base_grid(rimg, R, tv, K, baseline=0.05996)
            right_k, baseline = K, 0.05996
            if self.right_info is not None:
                projection = np.asarray(self.right_info.p).reshape(3, 4)
                right_k = projection[:, :3]
                baseline = -projection[0, 3] / projection[0, 0]
            if self.rs_handeye is None:
                draw_tool_axis(rimg, Re, te, R, tv, right_k, baseline=baseline)
                draw(rimg, p0, p1, R, tv, right_k, baseline=baseline)
            else:
                draw_rs_jaw_centerline(rimg, right=True)
                if axis_target is not None and right_k is not None:
                    aim = tuple(np.rint(project_axis_point(axis_target, right_k, baseline)).astype(int))
                    cv2.drawMarker(rimg, aim, (255, 255, 255), cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
                draw_rs_motion(rimg, motion_tip, motion_delta, right_k,
                               baseline=baseline, right=True, preview=preview)
            if self.track_r is not None:
                tx, ty, tw, th = [int(v) for v in self.track_r]
                cv2.rectangle(rimg, (tx, ty), (tx+tw, ty+th), (0, 255, 255), 2)
            cv2.putText(rimg, "right eye", (10, 22), 0, 0.58, (0, 255, 0), 1, cv2.LINE_AA)
        else:
            rimg = np.zeros((h, w, 3), np.uint8)
        SERVER.set("right", cv2.resize(rimg, (W, H)))

        # ---- stereo-only depth panel ----
        if self.sdepth is not None:
            ds = self.sdepth
            okm = (ds > 0.03) & (ds < 2.0)
            d8 = np.zeros_like(ds, dtype=np.uint8)
            lo2 = hi2 = 0.0
            if okm.any():
                lo2 = float(np.percentile(ds[okm], 5))
                hi2 = float(np.percentile(ds[okm], 95))
                hi2 = max(hi2, lo2 + 0.02)
                d8 = (np.clip((ds - lo2) / (hi2 - lo2), 0, 1) * 255).astype(np.uint8)
            simg = cv2.applyColorMap(d8, cv2.COLORMAP_JET)
            simg[~okm] = (20, 20, 20)
            cv2.putText(simg, "stereo %.0f%% valid  %.2f-%.2f m"
                        % (100.0 * okm.mean(), lo2, hi2), (10, 22), 0, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)
        else:
            simg = np.zeros((h, w, 3), np.uint8)
        SERVER.set("sdepth", cv2.resize(simg, (W, H)))

        if self.hardware:
            hggd = self.hardware_hggd if self.hardware_hggd is not None else np.zeros_like(rgb)
            SERVER.set("hggd", cv2.resize(hggd, (W, H)))
            return

        # ---- HGGD panel: latest detection image if available ----
        canvas = np.zeros((H, W, 3), np.uint8)
        import glob as _glob
        import os as _os
        _files = sorted(_glob.glob("/tmp/rebot_grasp_*/out/04_grasps3d.jpg"),
                        key=_os.path.getmtime)
        _shown = False
        if _files:
            _im = cv2.imread(_files[-1])
            if _im is not None:
                canvas = cv2.resize(_im, (W, H))
                _shown = True
        y = 30
        cv2.putText(canvas, "HGGD / grasp result", (12, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 255, 160), 1, cv2.LINE_AA)
        y += 34
        d = self.hggd
        rows = []
        if _shown:
            rows = []
        if d:
            rows.append("score   %.3f" % float(d.get("score", 0)))
            rows.append("width   %.1f mm" % (1000.0 * float(d.get("width_m", 0))))
            rows.append("source  %s" % d.get("source"))
            bp = d.get("base_position")
            if bp:
                rows.append("base    [%.3f %.3f %.3f]" % (bp[0], bp[1], bp[2]))
            cp = d.get("camera_translation")
            if cp:
                rows.append("camera  [%.3f %.3f %.3f]" % (cp[0], cp[1], cp[2]))
            segs = d.get("segments") or []
            rej = d.get("rejected") or {}
            if isinstance(rej, dict):
                rows.append("rejected " + " ".join(
                    "%s:%s" % (k, v) for k, v in list(rej.items())[:5]))
            else:
                rows.append("rejected %s" % (rej,))
            for s in (segs[:4] if isinstance(segs, list) else []):
                rows.append("  seg %s area %.2f" % (s.get("label"), s.get("area", 0))
                            if isinstance(s, dict) else "  %s" % s)
        elif self.hggd_msg:
            rows.append(self.hggd_msg[:120])
        else:
            rows.append("no HGGD result yet")
            rows.append("click 'run HGGD detect'")
        for s in rows:
            cv2.putText(canvas, s[:60], (14, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (200, 220, 200), 1, cv2.LINE_AA)
            y += 26
        SERVER.set("hggd", canvas)


def main():
    global SERVER
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware", action="store_true", help="Read-only real-arm monitor")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--rs-overlay", action="store_true", help="Show RS gripper axis in both eyes")
    args, ros_args = parser.parse_known_args()
    cv2.setNumThreads(2)
    rclpy.init(args=ros_args)
    SERVER = Server(args.port, hardware=args.hardware)
    SERVER.start()
    n = View(hardware=args.hardware, rs_overlay=args.rs_overlay)
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        SERVER.running = False
        SERVER.httpd.shutdown()
        SERVER.httpd.server_close()
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
