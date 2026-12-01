# -*- coding: utf-8 -*-
# 2026-11-27 双目标定（方格边长 SQUARE_MM = 22.0 mm）
# T 已换算为毫米；基线 = 59.9634 mm
import cv2
import numpy as np

SQUARE_MM = 22.0
left_camera_matrix = np.array([[341.696735236588,   0.            , 307.392145409382],
 [  0.            , 342.593161692877, 262.576567568547],
 [  0.            ,   0.            ,   1.            ]])
left_distortion = np.array([[ 0.075650993005, -0.102345182951,  0.00064934039 ,  0.000122624476,  0.036982287808]])
right_camera_matrix = np.array([[342.533657079575,   0.            , 303.97811268673 ],
 [  0.            , 343.109234996347, 259.771167236146],
 [  0.            ,   0.            ,   1.            ]])
right_distortion = np.array([[ 0.077178320223, -0.13626498206 ,  0.000223129495,  0.000530749397,  0.100317937105]])
R = np.array([[ 9.999965671064e-01,  4.595873899313e-05,  2.619859369680e-03],
 [-4.951341838794e-05,  9.999990783587e-01,  1.356771977565e-03],
 [-2.619794599580e-03, -1.356897038104e-03,  9.999956477439e-01]])
T = np.array([[-59.960241250602],
 [  0.174912327986],
 [  0.589561344966]])   # mm

size = (640, 480)
R1, R2, P1, P2, Q, validPixROI1, validPixROI2 = cv2.stereoRectify(
    left_camera_matrix, left_distortion, right_camera_matrix, right_distortion,
    size, R, T)
left_map1, left_map2 = cv2.initUndistortRectifyMap(
    left_camera_matrix, left_distortion, R1, P1, size, cv2.CV_16SC2)
right_map1, right_map2 = cv2.initUndistortRectifyMap(
    right_camera_matrix, right_distortion, R2, P2, size, cv2.CV_16SC2)
