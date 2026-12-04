# 手眼标定（eye-in-hand）— 2026-12-03

## 结论

| 项目 | 值 |
|---|---|
| 标定类型 | eye-in-hand（相机装在腕部，随臂运动） |
| 父子坐标系 | `end_link` → `camera_optical`（`gripper_tcp` 与 `end_link` 重合） |
| 平移 (m) | `x=-0.083473  y=+0.048226  z=+0.100405`，`|t| = 139.2 mm` |
| 固定轴 RPY (rad) | `roll=-2.212275  pitch=-0.073753  yaw=-1.580923` |
| 固定轴 RPY (deg) | `roll=-126.75  pitch=-4.23  yaw=-90.58` |
| 解算方法 | `cv2.calibrateHandEye` — HORAUD（PARK 一致） |
| 标定集 | 15 个姿态，平移散布 5.38 mm（max 10.34），旋转散布 1.80° |
| 方程残差 | 7.10 mm / 1.21° |
| 留出验证 | 新姿态重投影 2.46 px，平移差 2.9 mm，旋转差 0.37° |

完整矩阵（米）见 `calibration/results/t_end_cam.yaml` 与
`calibration/results/hand_eye_calib.json`。

> `camera_optical` 采用 OpenCV 光学坐标系：x 向右、y 向下、z 沿光轴向前，
> 与 `tf2` 的 `camera_optical` 约定一致。

## 用途

抓取管线里直接作为 `end_link -> camera_optical` 的静态 TF：

```bash
ros2 launch rebot_stereo_grasp grasp_bridge.launch.py \
  camera_frame:=camera_optical \
  publish_camera_tf:=true \
  camera_parent:=end_link \
  camera_x:=-0.083473  camera_y:=0.048226  camera_z:=0.100405 \
  camera_roll:=-2.212275 camera_pitch:=-0.073753 camera_yaw:=-1.580923
```

`static_transform_publisher` 的 `--roll/--pitch/--yaw` 就是固定轴 RPY
（`R = Rz(yaw)·Ry(pitch)·Rx(roll)`），可直接使用上面的数。

## 采集/解算方法

1. 手机全屏显示黑白棋盘格：**9×6 内角点（10×7 方格）**，单格实测 **9.15 mm**；
   固定平放在桌面上，标定全程不动。
2. 相机：`/dev/video0` 1280×480，左目 640×480，内参取
   `calibration/calibration_params.md`（2026-11-27 双目标定）。
3. `calibration/handeye_server.py` 负责：
   - 手机端棋盘格页面（`http://<host>:8090/`，点一下全屏）
   - 左目采集 + `findChessboardCornersSB` + `solvePnP`
   - 与 `base_link -> gripper_tcp`（MoveIt `/compute_fk`）同步采样
4. 机械臂用 MoveIt 2 在棋盘格上方走 15 个不同姿态（偏航 / 腕部俯仰 / 翻转），
   每个姿态检测成功才采样。
5. `cv2.calibrateHandEye` 解 `AX = XB`，取 `X = T_end_cam`；
   用棋盘格在 `base_link` 下的散布和方程残差评估。

## 复现

```bash
# 1) 让出相机（停掉 8080 视觉网页）
# 2) 启动标定服务（手机打开 http://<host>:8090/）
python3 calibration/handeye_server.py --port 8090 --cols 9 --rows 6 --square-mm 9.15

# 3) 机械臂姿态（MoveIt，见 /tmp/opencode/move_joints.py）
#    每个姿态后：
curl -s "http://127.0.0.1:8090/api/capture?tag=pNN"

# 4) 解算
curl -s "http://127.0.0.1:8090/api/solve" | python3 -m json.tool
```

## 注意

- 标定精度受机械臂 URDF/零位一致性影响：静止时 joint2/joint3 读数约
  `+0.008 rad`（略超 URDF 上限 0），说明存在约 0.5° 的零位偏差，
  这也是旋转散布 ~1.8° 的主要来源。若后续要做更精的抓取，可先做
  关节零位/URDF 标定，再重跑本流程。
- 棋盘格必须完全固定；手机被移动过则整组数据作废。
- 相机支架一旦松动/拆装，需要重新标定。