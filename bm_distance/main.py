# -*- coding: utf-8 -*-
"""测距（BM）—— 使用 2026-11-27 新标定参数（方格 22mm，基线 59.96mm）

相对原版的改动：
1. VideoCapture(1) -> VideoCapture(0)
2. cap.set(2, 480) -> cap.set(CAP_PROP_FRAME_HEIGHT, 480)
3. numberOfDisparities 80 -> 128
4. 增加读帧保护、点击越界保护
5. 视差可视化改为按 99 分位归一化
6. 三维点使用左目相机坐标系（右目仅用于视差匹配）
"""
import numpy as np
import cv2
import camera_config
import math

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)


def onmouse_pick_points(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        threeD = param
        if 0 <= y < threeD.shape[0] and 0 <= x < threeD.shape[1]:
            X, Y, Z = threeD[y][x]
            if np.isfinite(Z) and Z > 0:
                distance = math.sqrt(X ** 2 + Y ** 2 + Z ** 2) / 1000.0  # mm -> m
                print("距离是：%.3f m  (X=%.1f Y=%.1f Z=%.1f mm)" % (distance, X, Y, Z))


WIN_NAME = "Deep disp"
cv2.namedWindow(WIN_NAME, cv2.WINDOW_AUTOSIZE)

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        print("Captured no image")
        continue

    frame1 = frame[0:480, 0:640]
    frame2 = frame[0:480, 640:1280]
    imgL = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    imgR = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    img1_rectified = cv2.remap(imgL, camera_config.left_map1,
                               camera_config.left_map2, cv2.INTER_LINEAR)
    img2_rectified = cv2.remap(imgR, camera_config.right_map1,
                               camera_config.right_map2, cv2.INTER_LINEAR)

    numberOfDisparities = 128
    stereo = cv2.StereoBM_create(numDisparities=numberOfDisparities, blockSize=15)
    stereo.setROI1(camera_config.validPixROI1)
    stereo.setROI2(camera_config.validPixROI2)
    stereo.setPreFilterCap(31)
    stereo.setMinDisparity(0)
    stereo.setTextureThreshold(10)
    stereo.setUniquenessRatio(10)
    stereo.setSpeckleWindowSize(200)
    stereo.setSpeckleRange(2)
    stereo.setDisp12MaxDiff(1)

    disparity = stereo.compute(img1_rectified, img2_rectified)
    valid = disparity > 0

    dmax = np.percentile(disparity[valid], 99) if valid.any() else 1
    disp = np.zeros(disparity.shape, np.uint8)
    disp[valid] = np.clip(disparity[valid].astype(np.float32) / max(dmax, 1) * 255,
                          0, 255).astype(np.uint8)

    threeD = cv2.reprojectImageTo3D(disparity.astype(np.float32),
                                    camera_config.Q,
                                    handleMissingValues=True) * 16.0

    cv2.setMouseCallback(WIN_NAME, onmouse_pick_points, threeD)

    cv2.imshow("left", frame1)
    cv2.imshow("right", frame2)
    cv2.imshow(WIN_NAME, disp)

    if cv2.waitKey(1) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()