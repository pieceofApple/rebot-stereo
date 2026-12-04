# -*- coding: utf-8 -*-
"""Hand-eye calibration helper: phone checkerboard page + camera capture + solve.

Run on the host (needs /dev/video0 and the repo's OpenCV):

    python3 calibration/handeye_server.py --port 8090

Then:
  * phone: open http://<host-ip>:8090/  (full-screen checkerboard)
  * this API (used by the agent / curl):
      /api/status                 detection state of the latest frame
      /api/config?cols=9&rows=6&square_mm=7.2
      /api/snapshot.jpg           latest left frame (raw 640x480)
      /api/capture?tag=pose01     save frame + corners + EE pose
      /api/samples                list saved samples
      /api/solve                  run cv2.calibrateHandEye, write results
      /api/reset                  delete all samples

Camera model: raw left eye of /dev/video0 at 1280x480 (left half = 640x480),
using the intrinsics from calibration/calibration_params.md.
"""
import argparse
import json
import math
import os
import shutil
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(HERE, "handeye")
SAMPLE_DIR = os.path.join(OUT_DIR, "samples")
STATE_PATH = os.path.join(ROOT, ".handeye", "state.json")
RESULT_JSON = os.path.join(HERE, "results", "hand_eye_calib.json")

K = np.array([[341.696735236588, 0.0, 307.392145409382],
              [0.0, 342.593161692877, 262.576567568547],
              [0.0, 0.0, 1.0]])
D = np.array([0.075650993005, -0.102345182951, 0.000649340390,
              0.000122624476, 0.036982287808])
DEVICE = "/dev/video0"
EYE_W, EYE_H = 640, 480
FRAME_W, FRAME_H = 1280, 480


# ----------------------------------------------------------------------------
# camera
# ----------------------------------------------------------------------------
class Camera:
    def __init__(self):
        self.cap = None
        self.frame = None
        self.stamp = 0.0
        self.lock = threading.Lock()
        self.fps = 0.0
        self._stop = False
        self._thread = None

    def open(self):
        cap = cv2.VideoCapture(DEVICE, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise SystemExit("cannot open /dev/video0 (is the vision web still running?)")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap = cap
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        t0 = time.time()
        while self.frame is None and time.time() - t0 < 5.0:
            time.sleep(0.05)
        if self.frame is None:
            raise SystemExit("camera opened but no frames arrived")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[camera] negotiated {w}x{h}")

    def _loop(self):
        n = 0
        t_last = time.time()
        while not self._stop:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue
            left = frame[:, :EYE_W]
            if left.shape[1] != EYE_W or left.shape[0] != EYE_H:
                left = cv2.resize(left, (EYE_W, EYE_H))
            with self.lock:
                self.frame = left
                self.stamp = time.time()
            n += 1
            now = time.time()
            if now - t_last >= 1.0:
                self.fps = n / (now - t_last)
                n = 0
                t_last = now

    def grab(self):
        with self.lock:
            if self.frame is None:
                return None, 0.0
            return self.frame.copy(), self.stamp

    def close(self):
        self._stop = True
        if self.cap is not None:
            self.cap.release()


# ----------------------------------------------------------------------------
# checkerboard
# ----------------------------------------------------------------------------
class Board:
    def __init__(self):
        self.cols = 9          # inner corners
        self.rows = 6
        self.square_mm = 7.0

    def object_points(self):
        objp = np.zeros((self.cols * self.rows, 3), np.float32)
        objp[:, :2] = np.mgrid[0:self.cols, 0:self.rows].T.reshape(-1, 2) * self.square_mm
        return objp

    def detect(self, gray):
        pattern = (self.cols, self.rows)
        flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE
        ok, corners = cv2.findChessboardCornersSB(gray, pattern, flags=flags)
        if not ok:
            th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 31, 5)
            up = cv2.resize(th, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            ok, corners = cv2.findChessboardCornersSB(up, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
            if ok:
                corners = corners.reshape(-1, 2).astype(np.float32) / 2.0
        if not ok:
            return None
        corners = corners.reshape(-1, 1, 2).astype(np.float32)
        cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001))
        corners = corners.reshape(-1, 2)

        objp = self.object_points()
        ok, rvec, tvec = cv2.solvePnP(objp, corners, K, D, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None
        rvec, tvec = cv2.solvePnPRefineLM(objp, corners, K, D, rvec, tvec)
        proj, _ = cv2.projectPoints(objp, rvec, tvec, K, D)
        err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - corners, axis=1)))
        return {
            "corners": corners.tolist(),
            "rvec": rvec.reshape(3).tolist(),
            "tvec": tvec.reshape(3).tolist(),
            "reproj_px": err,
        }


CAM = Camera()
BOARD = Board()


def read_state():
    try:
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            st = json.load(f)
        st["age"] = time.time() - float(st.get("stamp", 0.0))
        return st
    except Exception:
        return None


def status_payload():
    frame, stamp = CAM.grab()
    out = {
        "ok": frame is not None,
        "camera_fps": round(CAM.fps, 1),
        "frame_age": round(time.time() - stamp, 3) if stamp else None,
        "cols": BOARD.cols, "rows": BOARD.rows, "square_mm": BOARD.square_mm,
    }
    st = read_state()
    if st:
        out["ee_pose_age"] = round(st["age"], 2)
        out["ee_T"] = st.get("T")
        out["joints"] = st.get("joints")
    if frame is not None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        det = BOARD.detect(gray)
        if det:
            out.update({
                "detected": True,
                "reproj_px": round(det["reproj_px"], 3),
                "board_center_mm": [round(v, 1) for v in det["tvec"]],
                "board_distance_mm": round(float(np.linalg.norm(det["tvec"])), 1),
            })
        else:
            out["detected"] = False
    return out


# ----------------------------------------------------------------------------
# solve
# ----------------------------------------------------------------------------
def rotmat(rvec):
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    return R


def pose_spread(T_list):
    T = np.asarray(T_list)
    t = T[:, :3, 3]
    tc = t.mean(axis=0)
    dt = np.linalg.norm(t - tc, axis=1) * 1000.0
    angles = []
    for Ti in T:
        dR = Ti[:3, :3].T @ T[0][:3, :3]
        c = (np.trace(dR) - 1.0) / 2.0
        angles.append(math.degrees(math.acos(max(-1.0, min(1.0, c)))))
    return {
        "trans_std_mm": float(np.sqrt((dt ** 2).mean())),
        "trans_max_mm": float(dt.max()),
        "rot_max_deg": float(max(angles)),
    }


def solve_samples():
    names = sorted(os.listdir(SAMPLE_DIR)) if os.path.isdir(SAMPLE_DIR) else []
    names = [n for n in names if n.endswith(".json")]
    samples = []
    for n in names:
        with open(os.path.join(SAMPLE_DIR, n), "r", encoding="utf-8") as f:
            samples.append(json.load(f))
    if len(samples) < 5:
        return {"ok": False, "error": f"need >=5 samples, have {len(samples)}"}

    Rg = [np.array(s["T"], dtype=np.float64).reshape(4, 4)[:3, :3] for s in samples]
    tg = [np.array(s["T"], dtype=np.float64).reshape(4, 4)[:3, 3] for s in samples]
    Rt = [rotmat(s["rvec"]) for s in samples]
    # calibrateHandEye needs gripper2base and target2cam in the SAME unit.
    # Robot FK is metres, solvePnP is millimetres -> convert board to metres.
    tt = [np.asarray(s["tvec"], dtype=np.float64).reshape(3) / 1000.0 for s in samples]

    methods = {
        "TSAI": cv2.CALIB_HAND_EYE_TSAI,
        "PARK": cv2.CALIB_HAND_EYE_PARK,
        "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
        "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
        "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
    }
    results = {}
    errors = {}
    for name, mid in methods.items():
        try:
            Rc, tc = cv2.calibrateHandEye(Rg, tg, Rt, tt, method=mid)
        except cv2.error as exc:
            errors[name] = str(exc).strip().splitlines()[-1][:200]
            continue
        X = np.eye(4)
        X[:3, :3] = Rc
        X[:3, 3] = np.asarray(tc).reshape(3)

        boards = []
        for s in samples:
            Tbe = np.array(s["T"], dtype=np.float64).reshape(4, 4)
            Tcb = np.eye(4)
            Tcb[:3, :3] = rotmat(s["rvec"])
            Tcb[:3, 3] = np.asarray(s["tvec"], dtype=np.float64).reshape(3) / 1000.0
            boards.append(Tbe @ X @ Tcb)
        spread = pose_spread(boards)
        results[name] = {"X": X, "spread": spread}

    best = min(results.items(), key=lambda kv: kv[1]["spread"]["trans_std_mm"]) if results \
        else None
    if best is None:
        return {"ok": False, "error": "all calibrateHandEye methods failed",
                "method_errors": errors}
    X = best[1]["X"]

    # consistency residual of the calibration equations
    resid = []
    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            A = np.linalg.inv(np.array(samples[j]["T"]).reshape(4, 4)) @ np.array(samples[i]["T"]).reshape(4, 4)
            Bi = np.eye(4); Bi[:3, :3] = rotmat(samples[i]["rvec"]); Bi[:3, 3] = np.asarray(samples[i]["tvec"]) / 1000.0
            Bj = np.eye(4); Bj[:3, :3] = rotmat(samples[j]["rvec"]); Bj[:3, 3] = np.asarray(samples[j]["tvec"]) / 1000.0
            B = Bj @ np.linalg.inv(Bi)
            AX = A @ X
            XB = X @ B
            resid.append((np.linalg.norm(AX[:3, 3] - XB[:3, 3]) * 1000.0,
                          math.degrees(math.acos(max(-1.0, min(1.0,
                              (np.trace(AX[:3, :3].T @ XB[:3, :3]) - 1) / 2))))))
    resid_t = float(np.median([r[0] for r in resid])) if resid else 0.0
    resid_r = float(np.median([r[1] for r in resid])) if resid else 0.0

    out = {
        "ok": True,
        "samples": len(samples),
        "best_method": best[0],
        "methods": {k: {"trans_std_mm": round(v["spread"]["trans_std_mm"], 2),
                        "rot_max_deg": round(v["spread"]["rot_max_deg"], 2)}
                    for k, v in results.items()},
        "board_spread": {k: round(v, 3) for k, v in best[1]["spread"].items()},
        "equation_residual_mm": round(resid_t, 2),
        "equation_residual_deg": round(resid_r, 2),
        "method_errors": errors,
        "T_end_cam_m": [[round(float(v), 6) for v in row] for row in X.tolist()],
        "T_end_cam_mm": [[round(float(v), 4) for v in row[:3]] +
                         [round(float(row[3] * 1000.0), 2) if i < 3 else 1.0]
                         for i, row in enumerate(X.tolist())],
        "square_mm": BOARD.square_mm,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    os.makedirs(os.path.dirname(RESULT_JSON), exist_ok=True)
    with open(RESULT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    return out


# ----------------------------------------------------------------------------
# board page
# ----------------------------------------------------------------------------
def board_html(cols, rows):
    return f"""<!doctype html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<title>Checkerboard {cols}x{rows}</title>
<style>
  html,body{{margin:0;padding:0;height:100%;background:#202020;overflow:hidden;
    display:flex;align-items:center;justify-content:center;}}
  #wrap{{display:flex;flex-direction:column;align-items:center;justify-content:center;}}
  canvas{{display:block;image-rendering:pixelated;box-shadow:0 0 0 1px #666;}}
  #hint{{position:fixed;left:8px;top:6px;color:#888;font:12px monospace;}}
  #go{{position:fixed;left:0;right:0;bottom:0;padding:14px;text-align:center;
    background:rgba(0,0,0,.75);color:#fff;font:16px sans-serif;}}
</style></head>
<body>
<div id="hint">{cols}x{rows} inner corners ({cols+1}x{rows+1} squares)</div>
<div id="wrap"><canvas id="c"></canvas></div>
<div id="go">tap here (or anywhere) for full screen</div>
<script>
const COLS={cols}, ROWS={rows}, NC=COLS+1, NR=ROWS+1;
const cv=document.getElementById('c');
function draw(){{
  const dpr=window.devicePixelRatio||1;
  const W=window.innerWidth, H=window.innerHeight;
  const m=0.04;
  const sq=Math.min(W*(1-2*m)/NC, H*(1-2*m)/NR);
  const bw=sq*NC, bh=sq*NR;
  cv.style.width=bw+'px'; cv.style.height=bh+'px';
  cv.width=Math.round(bw*dpr); cv.height=Math.round(bh*dpr);
  const g=cv.getContext('2d');
  const s=sq*dpr;
  for(let r=0;r<NR;r++)for(let c=0;c<NC;c++){{
    g.fillStyle=((r+c)%2===0)?'#000':'#fff';
    g.fillRect(Math.round(c*s),Math.round(r*s),Math.ceil(s),Math.ceil(s));
  }}
}}
function goFull(){{
  const el=document.documentElement;
  if(el.requestFullscreen) el.requestFullscreen().catch(()=>{{}});
  document.getElementById('go').style.display='none';
  if(navigator.wakeLock) navigator.wakeLock.request('screen').catch(()=>{{}});
}}
document.getElementById('go').addEventListener('click',goFull);
document.addEventListener('click',goFull,{{once:true}});
window.addEventListener('resize',draw);
window.addEventListener('orientationchange',()=>setTimeout(draw,300));
if(screen.orientation && screen.orientation.lock) screen.orientation.lock('landscape').catch(()=>{{}});
draw();
</script></body></html>"""


# ----------------------------------------------------------------------------
# http
# ----------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        path = u.path

        def g(name, default=None):
            return q.get(name, [default])[0]

        if path in ("/", "/index.html"):
            return self._send(200, board_html(BOARD.cols, BOARD.rows), "text/html; charset=utf-8")

        if path == "/api/config":
            try:
                if g("cols"):
                    BOARD.cols = int(g("cols"))
                if g("rows"):
                    BOARD.rows = int(g("rows"))
                if g("square_mm"):
                    BOARD.square_mm = float(g("square_mm"))
            except ValueError as exc:
                return self._send(400, {"ok": False, "error": str(exc)})
            return self._send(200, {"ok": True, "cols": BOARD.cols, "rows": BOARD.rows,
                                    "square_mm": BOARD.square_mm})

        if path == "/api/status":
            return self._send(200, status_payload())

        if path in ("/api/snapshot.jpg", "/api/snapshot"):
            frame, _ = CAM.grab()
            if frame is None:
                return self._send(503, {"ok": False, "error": "no frame"})
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            return self._send(200, buf.tobytes(), "image/jpeg")

        if path == "/api/capture":
            frame, stamp = CAM.grab()
            if frame is None:
                return self._send(503, {"ok": False, "error": "no frame"})
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            det = BOARD.detect(gray)
            if det is None:
                return self._send(409, {"ok": False, "error": "chessboard not detected"})
            st = read_state()
            if st is None or st.get("age", 99) > 1.0:
                return self._send(409, {"ok": False, "error": "stale robot pose",
                                        "pose_age": None if st is None else st.get("age")})
            tag = g("tag") or time.strftime("pose_%H%M%S")
            os.makedirs(SAMPLE_DIR, exist_ok=True)
            cv2.imwrite(os.path.join(SAMPLE_DIR, tag + ".png"), frame)
            data = {
                "tag": tag,
                "stamp": stamp,
                "cols": BOARD.cols, "rows": BOARD.rows, "square_mm": BOARD.square_mm,
                "K": K.tolist(), "D": D.tolist(),
                "corners": det["corners"],
                "rvec": det["rvec"],
                "tvec": det["tvec"],
                "reproj_px": det["reproj_px"],
                "T": st["T"],
                "joints": st.get("joints"),
                "ee_pose_age": st.get("age"),
            }
            with open(os.path.join(SAMPLE_DIR, tag + ".json"), "w", encoding="utf-8") as f:
                json.dump(data, f)
            return self._send(200, {"ok": True, "tag": tag,
                                    "reproj_px": round(det["reproj_px"], 3),
                                    "board_distance_mm": round(float(np.linalg.norm(det["tvec"])), 1)})

        if path == "/api/samples":
            names = sorted(n[:-5] for n in os.listdir(SAMPLE_DIR)
                           if n.endswith(".json")) if os.path.isdir(SAMPLE_DIR) else []
            return self._send(200, {"ok": True, "count": len(names), "samples": names})

        if path == "/api/reset":
            if os.path.isdir(SAMPLE_DIR):
                shutil.rmtree(SAMPLE_DIR)
            return self._send(200, {"ok": True})

        if path == "/api/solve":
            return self._send(200, solve_samples())

        return self._send(404, {"ok": False, "error": "not found"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--cols", type=int, default=9)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--square-mm", type=float, default=7.0)
    ap.add_argument("--device", default="/dev/video0")
    ap.add_argument("--no-camera", action="store_true")
    args = ap.parse_args()
    global DEVICE
    DEVICE = args.device

    BOARD.cols, BOARD.rows, BOARD.square_mm = args.cols, args.rows, args.square_mm
    if not args.no_camera:
        CAM.open()
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"[handeye] serving on http://0.0.0.0:{args.port}  pattern={BOARD.cols}x{BOARD.rows} square={BOARD.square_mm}mm")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        CAM.close()


if __name__ == "__main__":
    main()