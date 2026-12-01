# -*- coding: utf-8 -*-
"""深度图（SGBM）：MJPG 3840x1080 / 30 FPS，左右目各 1920x1080。"""
import cv2
import numpy as np

import camera_config as cc

WIN_NAME = "Deep disp"

capture = cc.open_capture()

for window in (WIN_NAME, "depth", "disparity", "left", "right"):
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 640, 360)

blockSize = 5
stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=cc.NUM_DISPARITIES,
    blockSize=blockSize,
    P1=8 * 3 * blockSize * blockSize,
    P2=32 * 3 * blockSize * blockSize,
    disp12MaxDiff=1,
    preFilterCap=63,
    uniquenessRatio=10,
    speckleWindowSize=200,
    speckleRange=2,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
)

while True:
    ret, frame = capture.read()
    if not ret or frame is None:
        print("Captured no image")
        continue

    frame1, frame2 = cc.split_frame(frame)
    imgL = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    imgR = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    img1_rectified = cv2.remap(imgL, cc.left_map1, cc.left_map2, cv2.INTER_LINEAR)
    img2_rectified = cv2.remap(imgR, cc.right_map1, cc.right_map2, cv2.INTER_LINEAR)
    imageL = cv2.cvtColor(img1_rectified, cv2.COLOR_GRAY2BGR)
    imageR = cv2.cvtColor(img2_rectified, cv2.COLOR_GRAY2BGR)

    disparity = stereo.compute(img1_rectified, img2_rectified)
    valid = disparity > 0

    # 视差伪彩色（按 99 分位归一化，避免个别极值把画面压暗）
    dmax = np.percentile(disparity[valid], 99) if valid.any() else 1
    disp_vis = np.zeros(disparity.shape, np.uint8)
    disp_vis[valid] = np.clip(disparity[valid].astype(np.float32) / max(dmax, 1) * 255,
                              0, 255).astype(np.uint8)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)

    # 真实深度（mm）：SGBM 的视差是 16 倍定点，乘 16 还原
    threeD = cv2.reprojectImageTo3D(disparity.astype(np.float32), cc.Q,
                                    handleMissingValues=True) * 16.0
    Z = np.nan_to_num(threeD[..., 2], nan=0.0, posinf=0.0, neginf=0.0)
    Zv = np.clip(Z, 200.0, 3000.0)          # 只显示 0.2~3m
    Zn = ((Zv - 200.0) / (3000.0 - 200.0) * 255).astype(np.uint8)
    Zn[~valid] = 0
    depth_color = cv2.applyColorMap(Zn, cv2.COLORMAP_JET)

    cv2.imshow("depth", depth_color)
    cv2.imshow("disparity", disp_color)
    cv2.imshow("left", imageL)
    cv2.imshow("right", imageR)
    cv2.imshow(WIN_NAME, disp_vis)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

capture.release()
cv2.destroyAllWindows()