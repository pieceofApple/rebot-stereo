# -*- coding: utf-8 -*-
"""双目标定参数：640x480 标定，用于 3840x1080 双目画面（左右各 1920x1080）。

关于分辨率换算（实测）：
  用 SIFT 单应对齐 1920x1080 与 640x480 的左目画面，得到
      u_640 ≈ u_1920 / 3 ,  v_640 ≈ v_1920 / 3 + 72.7
  即两种模式的**水平视场相同**，像素比例为 3:1；1920x1080 只是在
  4:3 画面上裁掉了上下边缘。因此内参必须按统一比例 3.0 缩放，
  不能按 (1920/640, 1080/480) = (3, 2.25) 分别缩放（旧代码的错误）。
  验证：左侧显示器实测 ~460 mm，与卷尺一致。
"""
import os

import cv2
import numpy as np

SQUARE_MM = 22.0
# 1920x1080 相对 640x480 的纵向裁切偏移（文档实测 72.7）。
# 默认 0 保持旧行为；需要验证/修正主点时设 CALIB_V_OFFSET_640=72.7。
V_OFFSET_640 = float(os.environ.get("CALIB_V_OFFSET_640", "0.0"))

# ---- 640x480 下标定得到的内参（不要直接用于 1920x1080）----
_LEFT_K = np.array([[341.696735236588, 0.0, 307.392145409382],
                    [0.0, 342.593161692877, 262.576567568547],
                    [0.0, 0.0, 1.0]])
_RIGHT_K = np.array([[342.533657079575, 0.0, 303.978112686730],
                     [0.0, 343.109234996347, 259.771167236146],
                     [0.0, 0.0, 1.0]])
left_distortion = np.array([[0.075650993005, -0.102345182951, 0.000649340390,
                             0.000122624476, 0.036982287808]])
right_distortion = np.array([[0.077178320223, -0.136264982060, 0.000223129495,
                              0.000530749397, 0.100317937105]])
R = np.array([[9.999965671064e-01, 4.595873899313e-05, 2.619859369680e-03],
              [-4.951341838794e-05, 9.999990783587e-01, 1.356771977565e-03],
              [-2.619794599580e-03, -1.356897038104e-03, 9.999956477439e-01]])
T = np.array([[-59.960241250602],
              [0.174912327986],
              [0.589561344966]])          # mm

CALIBRATION_SIZE = (640, 480)
EYE_WIDTH, EYE_HEIGHT = size = (1920, 1080)
FRAME_WIDTH = EYE_WIDTH * 2
CAPTURE_FPS = 30

# 640x480 -> 1920x1080 的统一像素比例（水平/垂直都是 3.0）
SCALE = EYE_WIDTH / CALIBRATION_SIZE[0]
BASELINE_MM = float(np.linalg.norm(T))
# 融合相机中心：左右目光心的中点（左目坐标系下 X = +B/2）
CENTER_OFFSET_MM = BASELINE_MM * 0.5


def _scale_k(k, scale, v_offset=0.0):
    out = k.copy()
    out[:2, :] *= scale
    if v_offset:
        out[1, 2] -= float(v_offset) * scale
    return out


def _intersect_roi(roi1, roi2, width, height):
    """两个有效 ROI 的交集；无有效区域时退回全图。"""
    x0 = max(0, int(roi1[0]), int(roi2[0]))
    y0 = max(0, int(roi1[1]), int(roi2[1]))
    x1 = min(int(width), int(roi1[0] + roi1[2]), int(roi2[0] + roi2[2]))
    y1 = min(int(height), int(roi1[1] + roi1[3]), int(roi2[1] + roi2[3]))
    if x1 <= x0 or y1 <= y0:
        return (0, 0, int(width), int(height))
    return (x0, y0, x1 - x0, y1 - y0)


def center_q(q, baseline_mm=BASELINE_MM):
    """把左目坐标系的 Q 平移到左右目中点的融合相机坐标系。

    左目坐标 X_left 与融合中心 X_center 的关系：
        X_center = X_left - B/2
    Q 的齐次形式为 [Xh, Yh, Zh, Wh]^T = Q [u, v, d, 1]^T，
    因此只需把 Xh 减去 (B/2)·Wh。
    """
    qc = np.array(q, dtype=np.float64, copy=True)
    half = float(baseline_mm) * 0.5
    qc[0, 2] -= half * qc[3, 2]
    qc[0, 3] -= half * qc[3, 3]
    return qc


def to_center(points_mm):
    """把左目坐标系点云平移到融合相机中心。"""
    out = np.array(points_mm, dtype=np.float32, copy=True)
    out[..., 0] -= CENTER_OFFSET_MM
    return out


def build_rectification(width, height=None, alpha=0):
    """按工作分辨率生成校正映射。

    参数
    ----
    width : 单目工作宽度（像素），如 960
    height : 单目工作高度，默认按 16:9 推算
    alpha : 0 = 只保留有效像素（无黑边），-1 = 保留全部像素

    返回 dict，包含 P1/P2/Q、remap 表、焦距与基线。
    """
    if height is None:
        height = int(round(width * EYE_HEIGHT / float(EYE_WIDTH)))
    s = width / float(CALIBRATION_SIZE[0])
    aspect = width / float(height)
    v_off = V_OFFSET_640 if abs(aspect - EYE_WIDTH / EYE_HEIGHT) < 0.02 else 0.0
    k1 = _scale_k(_LEFT_K, s, v_off)
    k2 = _scale_k(_RIGHT_K, s, v_off)
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        k1, left_distortion, k2, right_distortion,
        (width, height), R, T,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=alpha)
    m1 = cv2.initUndistortRectifyMap(k1, left_distortion, R1, P1,
                                     (width, height), cv2.CV_16SC2)
    m2 = cv2.initUndistortRectifyMap(k2, right_distortion, R2, P2,
                                     (width, height), cv2.CV_16SC2)
    overlap = _intersect_roi(roi1, roi2, width, height)
    return {
        "size": (width, height),
        "P1": P1, "P2": P2, "Q": Q,
        "R1": R1, "R2": R2,
        "left_map1": m1[0], "left_map2": m1[1],
        "right_map1": m2[0], "right_map2": m2[1],
        "focal_px": float(P1[0, 0]),
        "baseline_mm": BASELINE_MM,
        # 立体校正后左右目各自的有效区域，以及两者的公共视场
        "valid_roi1": tuple(int(v) for v in roi1),
        "valid_roi2": tuple(int(v) for v in roi2),
        "overlap_roi": overlap,
        # 融合相机（左右目中点）的投影矩阵与反投影矩阵
        "center_offset_mm": CENTER_OFFSET_MM,
        "P_center": _center_p(P1, BASELINE_MM),
        "Q_center": center_q(Q, BASELINE_MM),
    }


def _center_p(p, baseline_mm=BASELINE_MM):
    """左目投影矩阵 P1 -> 融合中心相机投影矩阵（X 平移 -B/2）。"""
    pc = np.array(p, dtype=np.float64, copy=True)
    pc[0, 3] -= float(p[0, 0]) * float(baseline_mm) * 0.5
    return pc


def disparities_for_min_depth(focal_px, min_depth_mm=180.0):
    """返回能覆盖 min_depth_mm 的 numDisparities（16 的倍数）。"""
    need = focal_px * BASELINE_MM / float(min_depth_mm)
    return int(16 * np.ceil(need / 16.0))


# ---- 全分辨率（1920x1080）默认校正表，兼容旧脚本 ----
_full = build_rectification(EYE_WIDTH, EYE_HEIGHT)
left_camera_matrix = _scale_k(_LEFT_K, SCALE, V_OFFSET_640)
right_camera_matrix = _scale_k(_RIGHT_K, SCALE, V_OFFSET_640)
R1, R2, P1, P2 = _full["R1"], _full["R2"], _full["P1"], _full["P2"]
Q = _full["Q"]
left_map1, left_map2 = _full["left_map1"], _full["left_map2"]
right_map1, right_map2 = _full["right_map1"], _full["right_map2"]
FOCAL_PX = _full["focal_px"]
NUM_DISPARITIES = disparities_for_min_depth(FOCAL_PX, 180.0)   # 全分辨率 ~384


def open_capture():
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise SystemExit("Error: Could not open /dev/video0")

    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    cap.set(cv2.CAP_PROP_FOURCC, fourcc)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, EYE_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAPTURE_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if (width, height) != (FRAME_WIDTH, EYE_HEIGHT):
        cap.release()
        raise SystemExit(
            f"Error: Expected {FRAME_WIDTH}x{EYE_HEIGHT}; camera reported "
            f"{width}x{height} @ {fps:g} FPS. Supported modes: "
            "3840x1080, 2160x1080, 2560x720, 1920x1080, 1280x480 ...")
    return cap


def split_frame(frame):
    if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != EYE_HEIGHT:
        raise SystemExit(
            f"Error: Unexpected stereo frame size: {frame.shape[1]}x{frame.shape[0]}")
    return frame[:, :EYE_WIDTH], frame[:, EYE_WIDTH:]