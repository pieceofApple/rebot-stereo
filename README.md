# rebot-stereo

真实双目相机的测距 / 深度 / 点云 / 交互测量工具集。

核心链路：

```text
左目 SGBM  ->  米制视差
单目先验   ->  连续深度（Depth Anything V2）
fused      ->  双目有效处取 SGBM + mono 低残差补洞（默认）
左目 Q     ->  点云 / XYZ / 两点距离
```

右目只用于视差匹配和左右一致性检查，所有测量以**左目相机坐标系**为基准。

## 功能

- 实时深度图、点云、四视图
- 单目先验 + 双目融合，深度连续、轮廓清晰
- 网页交互测量：点击测深度、两点测直线距离、直尺校验
- YOLO 实例分割，点实例直接测中心深度
- 深度图伪彩色：**近红远蓝**
- 飞点剔除、体素下采样、统计/半径离群点清理

## 目录

```text
rebot-stereo/
├── depth/                  # 深度主链路：SGBM + 单目融合 + 点云 + 网页测量
├── bm_distance/            # StereoBM 最小测距示例（验证相机/标定）
├── calibration/            # 双目采集、内参/外参、手眼标定与结果
├── yolo/                   # FastSAM / YOLO11n-seg / NanoTrack 模型与脚本
├── tools/
│   ├── hggd/               # HGGD 6-DoF 抓取检测（CPU / RK3588）
│   └── grasp_servo/        # 真机抓取链路：FastSAM → 双 TRACK → MoveIt2 → HGGD
├── ros2_ws/                # ROS 2 Jazzy 工作空间（相机 / 桥接 / 执行器）
├── patches/                # 两个 third_party 子模块的本地修复补丁
├── scripts/                # 模型下载、网页、机械臂启动与只读姿态
├── samples/                # 离线测试用双目图
├── docs/                   # 当前文档 + docs/归档/ 历史文档
├── .handeye/               # 运行时 FK 状态（state.json，已忽略）
└── out/                    # 运行时输出图（servo_pick.png，已忽略）
```

### 各目录说明

| 目录 | 功能 | 关键内容 |
|---|---|---|
| `depth/` | 深度与测量主链路 | `mono_fusion.py` 主程序（SGBM + DepthAnythingV2 + fused/refined）；`camera_config.py` 内参/校正；`web_measure.py` + `web_ui.html` 网页测量；`pointcloud_3d.py`、`depth_4views.py`、`cloud_utils.py`、`mjpeg_stream.py`。`models/` 放单目 ONNX（不提交），`output/` 是输出。 |
| `bm_distance/` | 最小 BM 测距 | `main.py`、`camera_config.py`、`README.md`，用来快速确认相机和标定能出深度。 |
| `calibration/` | 标定与结果 | `capture_and_calibrate.py` 采集+标定；`calibration_code/` 标定板与采集脚本；`results/` 双目内参/外参、手眼 `t_end_cam.yaml`、`T_end_cam*.npy`、`gripper_width.yaml`、`hand_eye_*.json`；`handeye_server.py` 手眼采集服务；`HAND_EYE.md` 流程说明。`handeye/` 是本地采集图（已忽略）。 |
| `yolo/` | 分割与跟踪模型 | 本地模型 `FastSAM-s.pt`（类无关分割）、`yolo11n-seg.pt`（实例分割），`main.py` 示例；`nanotrack/` 放 `bb.onnx` + `head.onnx`，供 `servo_node.py` 左右目跟踪。模型文件不提交。 |
| `tools/hggd/` | 6-DoF 抓取检测 | `stereo_hggd.py` CLI（`--stereo-min-depth`、`--z-min`、`--fallback-2d`、`--width-bias`）；`hggd_core.py`；`export_onnx.py` / `convert_rknn.py`；`out*/` 是检测输出，`vendor/` 是上游代码。 |
| `tools/grasp_servo/` | 真机抓取脚本 | `servo_node.py` 主脚本（`pick` / `trackobj` / `approach_obj` / `align_obj` / `grasp_now` / `status`）；`cam_web.py` 8080 六面板；`moveit_joint.py`、`joint_move.py`、`recover.py`、`state_writer.py`；`run.sh`、`ros2.sh`、`start_session.sh`、`stop_session.sh`、`scan_motors.sh`；`diagnostics/` 只规划探针与 `uv+深度` 换算。详见 `docs/grasp_servo_pipeline.md`。 |
| `ros2_ws/` | ROS 2 真机集成 | `src/rebot_stereo_grasp/`：`camera_node.py`（相机+深度）、`bridge_node.py`（HGGD→base 位姿）、`executor_node.py`（抓取状态机）、`moveit_backend.py`、`geometry.py`、`launch/`；`third_party/`：官方驱动与 SDK 两个 submodule；`arm_bootstrap/sitecustomize.py`：让 SDK 走 `mcu-serial`；`test/`：dry-run / smoke / 全链路测试。`build/ install/ log/` 是构建产物。 |
| `patches/` | 子模块修复 | `reBotArmController_ROS2.patch`、`reBotArm_control_py.patch`：`joint_states` QoS `RELIABLE`、URDF 限位、SRDF `disable_collisions` 等；`apply.sh` 在新克隆后应用，`README.md` 说明原因。 |
| `scripts/` | 启动与下载 | `download_models.sh` 下载单目 ONNX；`run_web.sh` 起测量网页；`start_arm.sh` 扫描电机→只读姿态→使能→启动驱动；`read_arm_pose.py` 只读打印当前关节/末端。 |
| `samples/` | 离线数据 | `stereo_capture_test.jpg`，用于 `mono_fusion.py --image` 离线验证。 |
| `docs/` | 文档 | `grasp_servo_pipeline.md`：抓取链路、启动顺序、脚本用法、限位/保护、故障排查；`归档/`：早期选型、HGGD/RK3588、pipeline 等历史文档。 |
| `.handeye/` | 运行时状态 | `state.json`（`state_writer.py` 写的关节+FK），已忽略。 |
| `out/` | 运行时输出 | `servo_pick.png` 等，已忽略。 |

> 以下内容不进 Git：`depth/models/*.onnx`、`yolo/FastSAM-s.pt`、
> `yolo/nanotrack/*.onnx`、`calibration/handeye/`、`ros2_ws/{build,install,log}`、
> `.handeye/`、`out/`。

## 环境

- Linux（Fedora/Ubuntu 均可），Python 3.10+
- 双目相机：`/dev/video0`，左右拼接 `3840×1080`（单目 `1920×1080`）
- 标定：`640×480`，方格 `22 mm`，基线 `59.9634 mm`
- 有 `cv2.ximgproc` 时做左右一致性检查；没有时自动用
  `minDisparity=-nd` 的第二个 SGBM 代替，结果等价

### 安装

```bash
cd rebot-stereo
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 可选：YOLO 分割
pip install -r requirements-yolo.txt
```

> `ultralytics` 会带 torch。没有 GPU 时用 `--device cpu`。

### 下载单目模型

`depth/models/*.onnx` 不提交到 Git（约 95 MB）：

```bash
bash scripts/download_models.sh
```

或者手动：

```bash
mkdir -p depth/models
curl -L --fail -o depth/models/depth_anything_v2_small.onnx \
  https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx
```

## 快速开始

### 网页交互测量（推荐）

```bash
bash scripts/run_web.sh
# 或
python3 depth/mono_fusion.py --live --web --port 8080
```

浏览器打开：

```text
http://<本机IP>:8080/
```

页面：

- 上面：YOLO 分割图（RGB + 掩码）
- 下面：深度图（红=近，蓝=远，黑=无有效视差）
- 顶部切换：`全部 / 分割 / 深度`
- 点击画面：第 1 次 = A，第 2 次 = B，自动算三维直线距离
- 直尺校验：冻结画面 -> 点两个刻度 -> 输入实际 mm -> 看误差
- 深度源：`fused`（默认，双目 + 单目补洞）/ `refined`（连续）/ `stereo`（仅 SGBM 有效，米制最可信）
- YOLO 实例列表：点实例把 A 放到分割中心

### 性能预设

| profile | 工作分辨率 | 单目输入 | 1px@1m 误差 | 实测帧率* |
|---|---|---:|---:|---:|
| `fast` | 640×360 | 308 | ≈44.4 mm | ~13 fps |
| `balanced`（默认） | 800×450 | 378 | ≈35.5 mm | ~10 fps |
| `quality` | 960×540 | 518 | ≈29.6 mm | ~4 fps |

\* 桌面同时开 VS Code/飞书时测得；空载更高。

```bash
python3 depth/mono_fusion.py --live --web --profile fast
python3 depth/mono_fusion.py --live --web --profile quality
```

### 单帧 / 离线

```bash
python3 depth/mono_fusion.py \
  --image samples/stereo_capture_test.jpg --show
```

### 点云

```bash
python3 depth/pointcloud_3d.py
```

输出 `depth/output/cloud_*.ply`、`cloud_*.png`。

### 四视图

```bash
python3 depth/depth_4views.py
```

### BM 测距

```bash
python3 bm_distance/main.py
```

### YOLO 分割 + XYZ

```bash
python3 yolo/main.py --device cpu --width 960
```

### 抓取检测（HGGD）

真实双目帧 → 6-DoF 抓取位姿（左目坐标系）：

```bash
python3 tools/hggd/stereo_hggd.py --camera 0 --work 960 --segment-all
```

默认使用 `refined` 连续深度（mono 骨架 + 双目残差校正），
视差范围按 0.15 m 最近工作距离计算，近距离不再饱和；
检测限制在 `--roi 0.15,0.20,0.75,1.00` 桌面工作区。
`--segment-all` 用 FastSAM 做**类无关全分割**，每个物体单独跑 HGGD，
不依赖 COCO 类别，因此能处理从未见过的收纳袋、饼干袋、黑盒等；
YOLO 只负责剔除 `person`。也可用 `--mask target_mask.png` 提供自定义
二值掩码。输出热力图、2D 矩形、3D 坐标轴、分割图和 `grasps.json`。
工作距离 **0.15–1.0 m**，夹爪宽度上限 90 mm。
全画幅或裸 SGBM 的对比结果、以及“看起来偏移”的原因见
[`tools/hggd/README.md`](tools/hggd/README.md)；从双目到抓取位姿的完整
链路、已做优化和执行段缺口见
[`docs/pipeline.md`](docs/pipeline.md)；RK3588 细节见
[`docs/hggd_rk3588_feasibility.md`](docs/hggd_rk3588_feasibility.md)。

### ROS 2 真机集成

`ros2_ws/` 把本仓库的 HGGD 位姿接到官方 `reBotArmController_ROS2` 驱动上：

```bash
cd ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --base-paths src third_party/reBotArmController_ROS2/src --symlink-install
source install/setup.bash
ros2 launch rebot_stereo_grasp grasp_bridge.launch.py
ros2 service call /rebot_stereo_grasp/detect std_srvs/srv/Trigger

# 感知 + 执行（默认 dry-run，只打印位姿）
ros2 launch rebot_stereo_grasp pick_and_place.launch.py dry_run:=true
ros2 service call /rebot_stereo_grasp/execute std_srvs/srv/Trigger
```

输出 `base_link` 下的 `/rebot_stereo_grasp/target_pose` 和 `/rebot_stereo_grasp/width`；
`grasp_executor` 负责 `OPEN → PRE_GRASP → APPROACH → CLOSE → LIFT`，调用
`/rebotarm/move_to_pose` 和 `/rebotarm/gripper/command`。
`motion_backend:=moveit` 时改用 MoveIt `compute_ik → plan → execute`，
复用 `rebot-mujoco` 的运动策略（PlanningScene、attach/detach、预抓取视觉复测），
见 [`docs/rebot_mujoco_motion_reuse.md`](docs/rebot_mujoco_motion_reuse.md)。
手眼标定、夹爪宽度标定和 place/stack 仍待接入，详见
[`ros2_ws/README.md`](ros2_ws/README.md)。

## 精度与限制

深度误差由立体几何决定：

```text
δZ = Z² / (f·B) · δd
```

| 分辨率 | f·B (mm·px) | 1 px @ 1 m | 1 px @ 2 m |
|---|---:|---:|---:|
| 640×360 | 22 507 | 44.4 mm | 177.7 mm |
| 800×450 | 28 139 | 35.5 mm | 142.2 mm |
| 960×540 | 33 771 | 29.6 mm | 118.4 mm |

- 直尺校验建议在 **0.3–1.0 m** 内做；
- 1.5 m 以上，单击点的几像素偏差会被放大到几十毫米；
- 单点精确测量优先用 `stereo` 源（真实视差）；`refined` 适合连续显示和抓取；
- `refined` 的单目补洞区域没有真实视差，不应当作高精度单点值。

## 标定

```bash
python3 calibration/capture_and_calibrate.py
```

- 棋盘格：`calibration/calibration_code/R-C.jpg`
- 内角点：13×11，方格 22 mm
- 按 `Q`/`ESC` 结束采集，自动标定
- 结果写到 `calibration/stereo_capture_01/`

标定参数同时用于：

```text
depth/camera_config.py
bm_distance/camera_config.py
calibration/camera_config.py
```

重新标定后把新参数同步到这三个文件。

> 640×480 标定切到 1080p 时，内参按统一比例 3.0 缩放，纵向主点有
> `v_640 ≈ v_1920/3 + 72.7` 的裁切偏移。细节见
> `calibration/calibration_params.md`。

## HTTP 接口

```text
GET /api/status                       状态、FPS、depth_range
GET /api/measure?u=&v=&source=        单点深度/XYZ
GET /api/distance?u1=&v1=&u2=&v2=     两点距离
GET /api/seg                          YOLO 实例列表
GET /api/freeze?on=1                  冻结/恢复
GET /api/overlay?on=0                 掩码开关
GET /stream                           RGB MJPEG
GET /depth?source=refined             深度图 MJPEG
GET /snapshot                         当前 RGB JPEG
GET /depth_snapshot?source=stereo     当前深度 JPEG
```

## 常见问题

**相机打不开**

```bash
fuser -v /dev/video0
```

关闭占用摄像头的程序（OBS、浏览器、另一个本程序）。

**网页能开但没画面**：检查 `firewall-cmd` 是否放行端口：

```bash
sudo firewall-cmd --add-port=8080/tcp --permanent && sudo firewall-cmd --reload
```

**YOLO 未启用**：需要 `pip install ultralytics`，并确认
`yolo/yolo11n-seg.pt` 存在；也可用 `--yolo` 指定其他分割权重。

**帧率低**：用 `--profile fast`，或把 `--yolo-every` 调大（例如 10），
或降低 `--width`。

**深度图范围不对**：

```bash
python3 depth/mono_fusion.py --live --web --depth-min 200 --depth-max 5000
```

## 模型说明

- `depth/models/depth_anything_v2_small.onnx`：Depth Anything V2 Small，
  Apache-2.0，未提交，需下载。
- `yolo/yolo11n-seg.pt`：Ultralytics YOLO11n-seg，AGPL-3.0；
  如用于闭源分发请替换为自己的模型。

## License

代码用于 Seeed reBot 双目调试；YOLO 权重遵循其原始许可证。