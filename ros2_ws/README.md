# ROS 2 真机抓取集成分支

这个分支把两套现有代码放进同一个 ROS 2 Jazzy 工作空间：

```text
rebot-stereo/                         # 本仓库：双目 + refined 深度 + FastSAM + HGGD
└── ros2_ws/
    ├── src/
    │   └── rebot_stereo_grasp/       # 新增：HGGD -> base_link 抓取位姿桥
    └── third_party/
        ├── reBotArmController_ROS2/  # 官方真机驱动（submodule）
        └── reBotArm_control_py/      # 官方底层 SDK（submodule）
```

参考实现是 `/home/serin/rebot_ref` 里的 Gazebo 仿真策略
（`rebot_pick_place/docs/stereo_grasp_implementation.md`、`technical_route.md`）。
本分支只复用它的**思路**，不把 Gazebo 依赖带进真机链路。

## 1. 两条链路的关系

```text
仿真（rebot_ref）：
  Gazebo 双目 → stereo_image_proc 点云 → FastSAM → 桌面平面/顶面量测
              → MoveIt 规划 → Gazebo 夹爪控制器

真机（本分支）：
  rebot-stereo 双目 → refined 深度 → FastSAM + HGGD → 左相机系 6-DoF 抓取
              → TF(base_link ← camera) → /rebot_stereo_grasp/target_pose
              → 【下一步】MoveIt / /rebotarm/move_to_pose → 真机夹爪
```

可以复用的仿真经验：

| 仿真策略 | 真机对应 |
|---|---|
| 多帧中位数 + 稳定判定 | 冻结帧 / 多帧取中值 |
| 桌面 ROI、排除夹爪/边缘 | `--roi` + 人/夹爪抑制 |
| FastSAM 类无关分割 | HGGD 前的 `--segment-all` |
| `detect → IK → plan → execute → dry_run` | 同一个状态机，换成 `/rebotarm/*` |
| 碰撞物体 + attach/detach | MoveIt PlanningScene |
| 逐层重测/重试 | 抬升后复检 + 重抓 |

不能直接复用的部分：

- 仿真是无畸变理想相机，真机必须用标定后的校正图像；
- 仿真点云来自 Gazebo，真机是 SGBM + 单目先验的 refined 深度；
- 仿真夹爪是 `finger_left/right` 轨迹控制器，真机是 `gripper` 电机位置；
- 仿真有 `use_sim_time`，真机是墙上时间；
- 仿真桌子高度/物体尺寸是配置常量，真机要实测。

## 2. 当前实现

新增 `rebot_stereo_grasp` 节点：

- 订阅：
  - `/stereo/left/image_raw`（`bgr8` / `rgb8`）
  - `/stereo/depth`（`16UC1` 毫米，或 `32FC1` 米）
  - `/stereo/left/camera_info`
- 服务：
  - `/rebot_stereo_grasp/detect`（`std_srvs/Trigger`）
- 发布：
  - `/rebot_stereo_grasp/target_pose`（`geometry_msgs/PoseStamped`，`base_link`）
  - `/rebot_stereo_grasp/width`（`std_msgs/Float32`，米）
  - `/rebot_stereo_grasp/status`（`std_msgs/String`）
  - `/rebot_stereo_grasp/debug`（`std_msgs/String`，JSON）

检测流程：

```text
缓存 RGB/深度/CameraInfo
  → 冻结当前帧
  → 写 left.npy / depth.npy（不要求 rclpy 进程装 OpenCV）
  → 调用 tools/hggd/stereo_hggd.py --rgb ... --depth ... --segment-all
  → 读 grasps.json 的 top-1
  → T_base_grasp = T_base_cam · T_cam_grasp
  → 发布 PoseStamped + width
```

`T_base_cam` 通过 TF 查询：

- `base_link` ← 相机光学系，来自 `robot_state_publisher` + 手眼标定；
- 优先用图像时间戳，失败可回退到最新 TF（`tf_fallback_latest`）。

## 3. 构建

在 ROS 2 Jazzy 环境（本机用 `rebotarm-ros2:jazzy` 容器）中：

```bash
cd ~/project/rebot-stereo/ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --base-paths src third_party/reBotArmController_ROS2/src --symlink-install
source install/setup.bash
```

期望包含：

```text
rebot_stereo_grasp
rebotarmcontroller
rebotarm_bringup
rebotarm_moveit_config
...
```

## 4. 运行

先启动相机驱动或播放 rosbag，让上面三个话题有数据；再启动桥：

```bash
ros2 launch rebot_stereo_grasp grasp_bridge.launch.py \
  rgb_topic:=/stereo/left/image_raw \
  depth_topic:=/stereo/depth \
  camera_info_topic:=/stereo/left/camera_info \
  base_frame:=base_link \
  camera_frame:=camera_optical \
  roi:=0.10,0.10,0.90,1.00
```

触发：

```bash
ros2 service call /rebot_stereo_grasp/detect std_srvs/srv/Trigger
ros2 topic echo /rebot_stereo_grasp/target_pose --once
ros2 topic echo /rebot_stereo_grasp/width --once
ros2 topic echo /rebot_stereo_grasp/debug --once
```

### HGGD 解释器

`tools/hggd/stereo_hggd.py` 需要 `torch` + `ultralytics`。  
ROS 2 核心镜像默认没有这些包，因此节点提供：

```bash
hggd_python:=/path/to/python-with-torch
```

两种用法：

1. 在同一个镜像里安装 torch/ultralytics（推荐做专用 `rebotarm-ros2-grasp` 镜像）；
2. 或把装了这些依赖的 Python 环境挂进容器，并把 `hggd_python` 指过去。

节点本身只依赖 `rclpy`、`numpy`、`tf2_ros`，不需要 OpenCV。

## 5. 测试

不接相机、不装 torch 也能验证桥接和 TF：

```bash
# 终端 A
ros2 run rebot_stereo_grasp grasp_bridge --ros-args \
  -p hggd_script:=$PWD/test/fake_hggd.py \
  -p hggd_python:=/usr/bin/python3 \
  -p camera_frame:=camera_optical \
  -p base_frame:=base_link

# 终端 B
python3 test/smoke_test.py
```

预期：

```text
service: True score 0.900 width 50.0 mm source fake frame camera_optical
base pose: 0.300 0.000 0.900 (err 0.000 m)
PASS
```

这验证了：服务、图像缓存、临时文件、`.npy` 读取、TF 变换、位姿发布。

## 6. 还没接的部分

按优先级：

1. **手眼标定**：`T_base_cam` 目前依赖外部 TF；真机需要 `T_end_cam` 和当前 FK。
2. **执行节点**：把 `target_pose` + `width` 接到 MoveIt 或 `/rebotarm/move_to_pose`，先 `dry_run`。
3. **夹爪映射**：`width` 米 → `gripper` 电机位置；闭合电流/限位。
4. **碰撞检测**：桌面、物体、接近走廊、两指扫掠体。
5. **状态机**：DETECT → PLAN → APPROACH → CLOSE → LIFT → VERIFY → RETRY。
6. **安全**：看门狗、超时、`/rebotarm/disable`、硬件急停。

## 7. 与仿真策略的差异

仿真的核心是“点云 + 桌面平面 + 顶面量测”，它假设：

- 相机已校正；
- 桌面平面已知/可测；
- 物体在桌面上，顶面可见；
- 夹爪是仿真关节。

真机 HGGD 直接输出 6-DoF，不依赖桌面平面，但需要：

- 手眼外参；
- 真实夹爪宽度映射；
- 碰撞场景；
- 对黑色/透明/弱纹理的鲁棒性。

因此本分支的定位是：**用仿真的执行/验证思路，保留真机的 HGGD 感知**。

## 8. 子模块版本

```bash
git submodule status
```

- `third_party/reBotArmController_ROS2`：官方 ROS 2 驱动
- `third_party/reBotArm_control_py`：官方底层 SDK（Pinocchio + motorbridge）

更新：

```bash
git submodule update --remote --merge
git add ros2_ws/third_party
git commit -m "chore: bump arm submodules"
```

## 9. 安全

- 上电前确认工作空间无人、无障碍物；
- 先 `safe_home`，再小幅运动；
- 首次执行必须 `dry_run`，确认 RViz 轨迹；
- 急停/断电优先，不要只依赖软件停止。