# -*- coding: utf-8 -*-
"""双目采集 + 标定（带实时预览窗口）
棋盘格：R-C.jpg，14x12 方格 -> 13x11 内角点
相机：/dev/video0，1280x480（左右各 640x480）
按 Q / ESC 结束采集，自动标定；输出到 stereo_capture_01/
"""
import os, cv2, json, glob, math, time
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "stereo_capture_01")
LDIR, RDIR, DDIR = OUT + "/left", OUT + "/right", OUT + "/debug"
for d in (LDIR, RDIR, DDIR):
    os.makedirs(d, exist_ok=True)

PAT_COLS, PAT_ROWS = 13, 11          # 内角点 13 列 x 11 行
PATTERN = (PAT_COLS, PAT_ROWS)
SQUARE = 22.0                        # 棋盘格边长 mm
MAX_PAIRS, DURATION = 24, 180
WIN = "Stereo Calibration | move camera | Q = finish"
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)


def canonical(c):
    """规范成：第 0 个为棋盘左上角，按行优先。"""
    g = c.reshape(PAT_ROWS, PAT_COLS, 2).copy()
    if g[0, -1, 0] < g[0, 0, 0]:
        g = g[:, ::-1]
    if g[-1, 0, 1] < g[0, 0, 1]:
        g = g[::-1, :]
    return g.reshape(-1, 2)


def detect(gray):
    """多尺度 + 自适应阈值，返回原图坐标下的 143 个角点。"""
    for kind, sc, bs in (("thr", 2.0, 31), ("thr", 2.0, 51), ("thr", 1.5, 31),
                         ("thr", 1.5, 51), ("raw", 2.0, 0)):
        p = (cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, bs, 5)
             if kind == "thr" else gray)
        q = cv2.resize(p, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        ok, c = cv2.findChessboardCornersSB(q, PATTERN,
                                            flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            c = c.reshape(-1, 2).astype(np.float32) / sc
            c = cv2.cornerSubPix(gray, c.reshape(-1, 1, 2), (5, 5), (-1, -1), crit)
            return canonical(c.reshape(-1, 2))
    return None


def sig(c):
    cen = c.mean(0)
    area = cv2.contourArea(cv2.convexHull(c.astype(np.float32)))
    v = c[PAT_COLS - 1] - c[0]
    ang = math.degrees(math.atan2(v[1], v[0]))
    return cen, area, ang


def overlay(frame, cL, cR, n, remain, flash, armed=False):
    canvas = frame.copy()
    if cL is not None:
        tmp = canvas[:, :640].copy()
        cv2.drawChessboardCorners(tmp, PATTERN, cL.reshape(-1, 1, 2), True)
        canvas[:, :640] = tmp
    if cR is not None:
        tmp = canvas[:, 640:].copy()
        cv2.drawChessboardCorners(tmp, PATTERN, cR.reshape(-1, 1, 2), True)
        canvas[:, 640:] = tmp
    cv2.line(canvas, (640, 0), (640, 479), (0, 255, 255), 1)
    cv2.rectangle(canvas, (0, 0), (1279, 30), (0, 0, 0), -1)
    msg = ("Saved %d/%d | L %s | R %s | %3.0fs | QQ finish"
           % (n, MAX_PAIRS, "OK" if cL is not None else "--",
              "OK" if cR is not None else "--", remain))
    cv2.putText(canvas, msg, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    if cL is not None:
        cen, area, ang = sig(cL)
        cv2.putText(canvas, "angle %+.1f deg  center (%.0f,%.0f)" % (ang, cen[0], cen[1]),
                    (8, 471), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
    if armed:
        cv2.rectangle(canvas, (380, 200), (900, 260), (0, 0, 180), -1)
        cv2.putText(canvas, "Press Q again to finish", (400, 242),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    if flash:
        cv2.rectangle(canvas, (2, 2), (1277, 477), (0, 255, 0), 4)
        cv2.putText(canvas, "SAVED #%d" % n, (520, 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3, cv2.LINE_AA)
    return canvas


def capture():
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        print("ERROR: cannot open camera", flush=True)
        return 0
    for _ in range(20):
        cap.read()

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1280, 480)
    try:
        cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass

    # ---------- 准备阶段 ----------
    t0 = time.time()
    while time.time() - t0 < 15:
        ok, fr = cap.read()
        if not ok:
            continue
        cL = detect(cv2.cvtColor(fr[:, :640], cv2.COLOR_BGR2GRAY))
        cR = detect(cv2.cvtColor(fr[:, 640:], cv2.COLOR_BGR2GRAY))
        left = 15 - (time.time() - t0)
        canvas = overlay(fr, cL, cR, 0, left, False)
        cv2.putText(canvas, "GET READY  %.0f" % max(left, 0), (500, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 255), 3, cv2.LINE_AA)
        cv2.imshow(WIN, canvas)
        if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
            cap.release(); cv2.destroyAllWindows(); return 0

    print("START capturing for up to %ds" % DURATION, flush=True)
    start = time.time()
    n = 0
    last_cen = last_area = last_ang = None
    last_save = 0.0
    flash_until = 0.0
    quit_at = 0.0

    while True:
        ok, fr = cap.read()
        if not ok:
            continue
        left_img, right_img = fr[:, :640].copy(), fr[:, 640:].copy()
        cL = detect(cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY))
        cR = detect(cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY))
        remain = DURATION - (time.time() - start)

        if cL is not None and cR is not None:
            cen, area, ang = sig(cL)
            new_pose = (last_cen is None
                        or np.linalg.norm(cen - last_cen) > 18
                        or abs(math.log(area / last_area)) > 0.12
                        or abs(((ang - last_ang + 90) % 180) - 90) > 5)
            if new_pose and time.time() - last_save > 0.6:
                n += 1
                cv2.imwrite("%s/calib_%02d.png" % (LDIR, n), left_img)
                cv2.imwrite("%s/calib_%02d.png" % (RDIR, n), right_img)
                with open("%s/calib_%02d.json" % (LDIR, n), "w") as f:
                    json.dump({"L": cL.tolist(), "R": cR.tolist(),
                               "angle": ang, "center": cen.tolist()}, f)
                cv2.imwrite("%s/calib_%02d.jpg" % (DDIR, n),
                            overlay(fr, cL, cR, n, remain, True))
                last_cen, last_area, last_ang = cen, area, ang
                last_save = time.time()
                flash_until = time.time() + 0.3
                print(time.strftime("%H:%M:%S"),
                      "saved pair %02d  angle=%+.1f  center=(%.0f,%.0f)"
                      % (n, ang, cen[0], cen[1]), flush=True)

        canvas = overlay(fr, cL, cR, n, remain, time.time() < flash_until,
                         armed=quit_at > 0)
        cv2.imshow(WIN, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            if quit_at and time.time() - quit_at < 2.5:
                break
            quit_at = time.time()
            print("press Q again within 2.5s to finish", flush=True)
        elif key != 255 and quit_at:
            quit_at = 0.0
        if remain <= 0 or n >= MAX_PAIRS:
            break

    cap.release()
    cv2.destroyAllWindows()
    print("capture finished: %d pairs" % n, flush=True)
    return n


def load_pairs():
    pairs = []
    for lf in sorted(glob.glob(LDIR + "/calib_*.png")):
        base = os.path.basename(lf)[:-4]
        rf = "%s/%s.png" % (RDIR, base)
        if not os.path.exists(rf):
            continue
        jf = "%s/%s.json" % (LDIR, base)
        if os.path.exists(jf):
            d = json.load(open(jf))
            cL = np.array(d["L"], np.float32)
            cR = np.array(d["R"], np.float32)
        else:
            cL = detect(cv2.imread(lf, 0))
            cR = detect(cv2.imread(rf, 0))
            if cL is None or cR is None:
                continue
        if cL.shape[0] != PAT_COLS * PAT_ROWS or cR.shape[0] != PAT_COLS * PAT_ROWS:
            continue
        pairs.append((lf, rf, cL, cR))
    return pairs


def fmt(a):
    return np.array2string(np.asarray(a), separator=", ", precision=12,
                           suppress_small=False, max_line_width=200)


def calibrate(n):
    pairs = load_pairs()
    print("=" * 60, flush=True)
    print("valid stereo pairs: %d" % len(pairs), flush=True)
    if len(pairs) < 6:
        print("NOT ENOUGH PAIRS (need >=6, ideally 15+). Re-run capture.", flush=True)
        return

    objp = np.zeros((PAT_ROWS * PAT_COLS, 3), np.float32)
    objp[:, :2] = np.mgrid[0:PAT_COLS, 0:PAT_ROWS].T.reshape(-1, 2) * SQUARE
    obj_list = [objp.copy() for _ in pairs]
    imgL = [cL.reshape(-1, 1, 2) for _, _, cL, _ in pairs]
    imgR = [cR.reshape(-1, 1, 2) for _, _, _, cR in pairs]

    rmsL, K1, D1, _, _ = cv2.calibrateCamera(obj_list, imgL, (640, 480), None, None)
    rmsR, K2, D2, _, _ = cv2.calibrateCamera(obj_list, imgR, (640, 480), None, None)
    crit2 = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    rms, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        obj_list, imgL, imgR, K1, D1, K2, D2, (640, 480),
        criteria=crit2, flags=cv2.CALIB_FIX_INTRINSIC)
    print("initial RMS: L=%.3f R=%.3f stereo=%.3f" % (rmsL, rmsR, rms), flush=True)
    if rms > 1.0:
        try:
            r2 = cv2.stereoCalibrate(
                obj_list, imgL, imgR, K1, D1, K2, D2, (640, 480),
                criteria=crit2, flags=cv2.CALIB_USE_INTRINSIC_GUESS)
            if r2[0] < rms:
                rms, K1, D1, K2, D2, R, T, E, F = r2
                print("joint refinement used, stereo RMS=%.3f" % rms, flush=True)
        except Exception as e:
            print("joint refine failed:", e, flush=True)

    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, (640, 480), R, T, alpha=0)
    left_map1, left_map2 = cv2.initUndistortRectifyMap(
        K1, D1, R1, P1, (640, 480), cv2.CV_16SC2)
    right_map1, right_map2 = cv2.initUndistortRectifyMap(
        K2, D2, R2, P2, (640, 480), cv2.CV_16SC2)

    dys, disps = [], []
    for _, _, cL, cR in pairs:
        a = cv2.undistortPoints(cL.reshape(-1, 1, 2), K1, D1, R=R1, P=P1).reshape(-1, 2)
        b = cv2.undistortPoints(cR.reshape(-1, 1, 2), K2, D2, R=R2, P=P2).reshape(-1, 2)
        dys.append(float(np.abs(a[:, 1] - b[:, 1]).mean()))
        disps.append(float(np.median(a[:, 0] - b[:, 0])))
    baseline = float(np.linalg.norm(T))
    f = float(P1[0, 0])
    med_disp = float(np.median(disps))
    depth_units = f * baseline / med_disp if med_disp > 0 else float("nan")

    # 保存标定参数
    code = '''# -*- coding: utf-8 -*-
# 由 capture_and_calibrate.py 自动生成 %s
# 注意：T / 基线单位是“棋盘格边长”，尚未乘实际毫米数。
import cv2
import numpy as np

left_camera_matrix = np.array(%s)
left_distortion = np.array(%s)
right_camera_matrix = np.array(%s)
right_distortion = np.array(%s)
R = np.array(%s)
T = np.array(%s)

size = (640, 480)
R1, R2, P1, P2, Q, validPixROI1, validPixROI2 = cv2.stereoRectify(
    left_camera_matrix, left_distortion, right_camera_matrix, right_distortion,
    size, R, T)
left_map1, left_map2 = cv2.initUndistortRectifyMap(
    left_camera_matrix, left_distortion, R1, P1, size, cv2.CV_16SC2)
right_map1, right_map2 = cv2.initUndistortRectifyMap(
    right_camera_matrix, right_distortion, R2, P2, size, cv2.CV_16SC2)
''' % (time.strftime("%Y-%m-%d %H:%M:%S"), fmt(K1), fmt(D1), fmt(K2), fmt(D2),
       fmt(R), fmt(T))
    cfg = os.path.join(BASE, "camera_config.py")
    with open(cfg, "w") as fh:
        fh.write(code)

    # 校正效果验证图
    lf, rf, _, _ = pairs[-1]
    L = cv2.imread(lf)
    Rimg = cv2.imread(rf)
    Lr = cv2.remap(L, left_map1, left_map2, cv2.INTER_LINEAR)
    Rr = cv2.remap(Rimg, right_map1, right_map2, cv2.INTER_LINEAR)
    vis = np.hstack([Lr, Rr])
    for y in range(0, 480, 30):
        cv2.line(vis, (0, y), (1279, y), (0, 255, 0), 1)
    cv2.imwrite(os.path.join(OUT, "verify_rectified.jpg"), vis)

    summary = []
    summary.append("pairs=%d" % len(pairs))
    summary.append("RMS_L=%.3f px" % rmsL)
    summary.append("RMS_R=%.3f px" % rmsR)
    summary.append("RMS_stereo=%.3f px" % rms)
    summary.append("baseline=%.4f squares" % baseline)
    summary.append("mean_rect_dy=%.3f px" % float(np.mean(dys)))
    summary.append("max_rect_dy=%.3f px" % float(np.max(dys)))
    summary.append("median_disparity=%.2f px" % med_disp)
    summary.append("depth_at_median=%.3f squares" % depth_units)
    summary.append("T=%s" % fmt(T).replace("\n", " "))
    txt = "\n".join(summary) + "\n"
    with open(os.path.join(OUT, "calibration_result.txt"), "w") as fh:
        fh.write(txt)
    with open(os.path.join(OUT, "calibration_result.json"), "w") as fh:
        json.dump({"pairs": len(pairs), "rms_L": rmsL, "rms_R": rmsR,
                   "rms_stereo": rms, "baseline_squares": baseline,
                   "mean_rect_dy": float(np.mean(dys)),
                   "K1": K1.tolist(), "D1": D1.tolist(),
                   "K2": K2.tolist(), "D2": D2.tolist(),
                   "R": R.tolist(), "T": T.tolist()}, fh, indent=2)
    print(txt, flush=True)
    print("saved: %s" % cfg, flush=True)


if __name__ == "__main__":
    n = capture()
    calibrate(n)