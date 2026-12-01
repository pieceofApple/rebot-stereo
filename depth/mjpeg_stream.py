# -*- coding: utf-8 -*-
"""极简 MJPEG HTTP 推流。

浏览器打开 http://<ip>:<port>/ 就能看到实时画面，
不需要 OpenCV 窗口，也不需要装 ffmpeg / gstreamer。

用法（在 mono_fusion.py 里）：
    stream = MjpegStream(port=8080)
    stream.start()
    stream.publish(canvas_bgr)   # 每帧调用一次
    ...
    stream.stop()
"""
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>mono fusion live</title>
<style>
 body{margin:0;background:#111;color:#ddd;font-family:sans-serif;text-align:center}
 img{width:100%;max-width:1920px;height:auto}
 p{margin:8px;font-size:13px}
</style></head>
<body>
<p>mono fusion live &mdash; <span id="s">connecting...</span></p>
<img id="v" src="/stream" alt="stream">
<script>
var v=document.getElementById('v'), s=document.getElementById('s');
v.onload=function(){s.textContent='streaming';};
v.onerror=function(){s.textContent='reconnecting...';setTimeout(function(){v.src='/stream?'+Date.now();},1000);};
</script>
</body></html>
"""


class MjpegStream:
    def __init__(self, port=8080, quality=80):
        self.port = int(port)
        self.quality = int(quality)
        self._jpeg = None
        self._seq = 0
        self._cond = threading.Condition()
        self._httpd = None
        self._thread = None

    # ---------- 生产者 ----------
    def publish(self, bgr):
        ok, buf = cv2.imencode(".jpg", bgr,
                               [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            return
        with self._cond:
            self._jpeg = buf.tobytes()
            self._seq += 1
            self._cond.notify_all()

    def snapshot(self):
        with self._cond:
            return self._jpeg

    # ---------- 消费者 ----------
    def wait(self, last_seq, timeout=2.0):
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout)
            return self._jpeg, self._seq

    # ---------- 服务 ----------
    def start(self):
        handler = type("_Handler", (_Handler,), {"stream": self})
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
    stream = None

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send_bytes(_PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/snapshot":
            data = self.stream.snapshot() if self.stream else None
            if data is None:
                self.send_error(503, "no frame yet")
            else:
                self._send_bytes(data, "image/jpeg")
        elif path == "/stream":
            self._stream()
        else:
            self.send_error(404)

    def _send_bytes(self, data, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _stream(self):
        self.send_response(200)
        self.send_header(
            "Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Pragma", "no-cache")
        self.end_headers()
        last = -1
        try:
            while True:
                data, seq = self.stream.wait(last)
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