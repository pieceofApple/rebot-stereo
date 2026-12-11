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

### 2.1 执行节点 `grasp_executor`

`executor_node.py` 把 `target_pose + width` 变成真机动作，默认 `dry_run`：

```text
DETECT → CHECK → COMPUTE → OPEN → PRE_GRASP → APPROACH → CLOSE → LIFT → VERIFY
```

调用驱动已有接口：

| 动作 | 接口 |
|---|---|
| 位姿 | `/rebotarm/move_to_pose`（`rebotarm_msgs/action/MoveToPose`） |
| 夹爪 | `/rebotarm/gripper/command`（`control_msgs/action/GripperCommand`） |
| 使能 | `/rebotarm/enable`（`std_srvs/srv/Trigger`，可选） |
| 检测 | `/rebot_stereo_grasp/detect`（`std_srvs/srv/Trigger`） |

发布：

- `/rebot_stereo_grasp/executor_status`：当前步骤文本；
- `/rebot_stereo_grasp/executor_events`：完整步骤日志；
- `/rebot_stereo_grasp/pre_pose|grasp_pose|lift_pose`：RViz 预览位姿。

触发一次完整抓取：

```bash
ros2 service call /rebot_stereo_grasp/execute std_srvs/srv/Trigger
```

#### 坐标与接近方向

HGGD 的 `rotation` 列约定：

```text
col 0 = approach（从手到物体）
col 1 = closing（两指闭合方向）
col 2 = 第三轴
```

URDF 里 `end_link` 的：

```text
+X = 手指伸出方向（= approach）
+Y = 两指闭合方向（= closing）
+Z = 第三轴
```

所以默认 `approach_column=0, closing_column=1, rotation_signs=[1,1,1]`，即
`R_base_end` 直接取 HGGD 的三列。`end_link` 原点是**指尖平面**，不是物体
中心，因此：

```text
p_end  = p_grasp + approach * finger_offset      # 让物体进入两指之间
p_pre  = p_end   - approach * pre_grasp_clearance
p_lift = p_end   + lift_axis  * lift_clearance
```

`finger_offset`、`pre_grasp_clearance`、`lift_clearance` 都需要按实际夹爪
几何和桌面高度微调，先看 `[EXEC][POSE]` 日志和 RViz。

执行前还会做一次粗略工作空间检查（`workspace_min` / `workspace_max`，默认
`[-1,-1,-0.05]..[1,1,1.5]`）；`pre/end/lift` 任一点越界会直接失败并打印
`[EXEC][PRECHECK]`。这不是碰撞检测，只是拦住明显不合理的位姿。

#### 夹爪宽度映射

HGGD 给的是米制指间距，驱动要的是电机位置。节点用线性映射：

```text
motor = close_position
      + (width - width_at_close) / (width_at_open - width_at_close)
      * (open_position - close_position)
```

默认 DM 参数：

```text
open_position = -5.0, close_position = 0.0
width_at_open = 0.090, width_at_close = 0.0
open_margin   = 0.020
```

这是**未标定**的近似值。接真机后至少要测：

```text
电机 -5.0 → 实际指间距 ? mm
电机 -2.5 → 实际指间距 ? mm
电机  0.0 → 实际指间距 ? mm（含手指厚度）
```

闭合策略：

- `gripper_close_mode:=force`（默认）：走到 `close_position`，靠 `max_effort`
  和 `stalled` 判断夹住；适合未知物体；
- `gripper_close_mode:=position`：按 `width - 2*squeeze - extra` 算目标位置；
  适合刚性已知物体，需要标定。`gripper_close_squeeze` 是每侧过盈，默认
  0.002 m；`gripper_width_extra` 可补偿 HGGD 宽度偏大（仿真用 0.003）。

`stalled=true` 视为接触物体；`reached_goal=true` 且没有 stall 会打印警告，
表示两指可能空闭。把 `fail_on_empty_close:=true` 可以让它直接失败。

> 注意：驱动的 `GripperCommand.max_effort` 目前只用于 `stalled` 判定，
> **不是真正的力矩上限**。实际夹持力由电机的 MIT `kp` 和位置目标决定。
> 首次接真机请先用小 `max_effort`、空载、低速确认，再抓物体。

#### 抬升后验证

`grasp_executor` 订阅驱动发布的 `/rebotarm/gripper/state`
（`rebotarm_msgs/msg/JointMotorState`，best-effort）。抬升后等待
`verify_delay`（默认 0.6 s），读一次实际位置和力矩：

- 如果位置回到闭合目标附近，判定为“可能掉了”，打印
  `[EXEC][VERIFY] ... object likely lost`；
- 否则打印 “still holds an object”；
- 默认只警告，不失败；`fail_on_verify:=true` 可让它直接失败。

没有状态话题（例如假臂测试）时只警告并跳过。

### 2.2 MoveIt 运动后端（复用 `rebot-mujoco`）

`grasp_executor` 支持两种运动后端：

```text
motion_backend:=driver   # 原来的 /rebotarm/move_to_pose
motion_backend:=moveit   # MoveIt IK + OMPL 规划 + /rebotarm/follow_joint_trajectory
```

`moveit` 后端移植了 `rebot-mujoco` 的 `stereo_pick_node` 策略：

- `/compute_ik`（`GetPositionIK`，用当前关节做 seed）
- `/plan_kinematic_path`（`GetMotionPlan`，OMPL `RRTConnect`）
- `/execute_trajectory`（`ExecuteTrajectory`）
- 可选 PlanningScene：桌面 box + 目标 box，允许夹爪/目标接触
- 闭合后 attach，抬升后 detach
- 预抓取位视觉复测（`refine_at_pregrasp`，默认关闭）
- 过盈 2.5 mm/侧、闭合停 0.4 s、抬升停 0.5 s

运行 MoveIt 硬件模式：

```bash
ros2 launch rebotarm_bringup driver.launch.py model:=dm
ros2 launch rebotarm_moveit_config hardware.launch.py model:=dm use_rviz:=false

ros2 launch rebot_stereo_grasp pick_and_place.launch.py \
  dry_run:=true \
  motion_backend:=moveit \
  camera_frame:=camera_optical \
  use_planning_scene:=true
```

完整对比、参数和已验证结果见
[`../docs/rebot_mujoco_motion_reuse.md`](../docs/rebot_mujoco_motion_reuse.md)。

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

如果没有 `robot_state_publisher` 或手眼标定 TF，可以先用静态外参跑通（仅用于
调试，不能替代标定）：

```bash
# 固定相机（eye-to-hand）：base_link -> camera_optical
ros2 launch rebot_stereo_grasp grasp_bridge.launch.py \
  camera_frame:=camera_optical \
  publish_camera_tf:=true \
  camera_parent:=base_link \
  camera_x:=0.30 camera_y:=0.0 camera_z:=0.40 \
  camera_roll:=0.0 camera_pitch:=0.0 camera_yaw:=0.0

# 腕部相机（eye-in-hand）：end_link -> camera_optical
# 这里的 xyz/rpy 是手眼标定的 T_end_cam，不是固定相机外参
ros2 launch rebot_stereo_grasp grasp_bridge.launch.py \
  camera_frame:=camera_optical \
  publish_camera_tf:=true \
  camera_parent:=end_link \
  camera_x:=0.012 camera_y:=-0.004 camera_z:=0.085 \
  camera_roll:=0.0 camera_pitch:=-0.349 camera_yaw:=3.1416
```

`camera_x/y/z` 是父坐标系到相机光学原点的平移，`camera_roll/pitch/yaw`
是固定轴 RPY（弧度）。腕部相机必须用 `camera_parent:=end_link`，否则相机
不会跟着机械臂动。真实手眼标定建议用 `AX=XB`，并把结果写成
`end_link -> camera_optical` 的静态 TF 或 URDF fixed joint。

触发：

```bash
ros2 service call /rebot_stereo_grasp/detect std_srvs/srv/Trigger
ros2 topic echo /rebot_stereo_grasp/target_pose --once
ros2 topic echo /rebot_stereo_grasp/width --once
ros2 topic echo /rebot_stereo_grasp/debug --once
```

### 只跑感知（dry-run 预览）

```bash
ros2 launch rebot_stereo_grasp pick_and_place.launch.py \
  dry_run:=true \
  camera_frame:=camera_optical \
  roi:=0.10,0.10,0.90,1.00
```

然后触发一次：

```bash
ros2 service call /rebot_stereo_grasp/execute std_srvs/srv/Trigger
ros2 topic echo /rebot_stereo_grasp/executor_events
```

`dry_run:=true` 只打印 `[EXEC][POSE]` 和 `[EXEC][...] DRY-RUN`，不会给驱动发动作。
在 RViz 里看 `/rebot_stereo_grasp/pre_pose|grasp_pose|lift_pose` 三个
`PoseStamped`，确认接近方向、指尖偏移和抬升高度。

### 接真机

仓库的真机脚本默认使用 B601-DM。B601-RS 通过 SocketCAN 的 `can0` 连接，可用
`MODEL=rs bash tools/grasp_servo/start_session.sh` 同时启动 RS MoveIt，或用
`MODEL=rs bash scripts/start_arm.sh` 单独启动驱动。

#### B601-DM 串口启动

本机的 B601-DM 通过 ESP32 USB-JTAG CDC（`/dev/ttyACM0`）走 `mcu-serial`
协议；上游 SDK 默认按 `dm-serial` 打开，会一直超时。用仓库脚本预检并启动：

```bash
# 交互式：先只读扫描电机 + 打印当前关节角，确认后才 enable
MODEL=dm bash scripts/start_arm.sh

# 后台启动（例如给 agent / 远程使用）
ASSUME_YES=1 DETACH=1 MODEL=dm bash scripts/start_arm.sh
docker logs -f rebot-arm-driver
```

脚本做三件事：

1. `motorbridge scan --transport mcu-serial` 只读扫描 1–7 号电机，0 个电机就退出；
2. 只读打印当前姿态（不 enable，不产生运动）；
3. 确认后才启动驱动并 **保持当前位姿**。驱动启动不会自动回零，只有
   Ctrl+C / `safe_home` 才会回零；第一次运行请清空工作空间，手放在急停上。

驱动起来后确认：

```bash
ros2 topic echo /rebotarm/arm_status --once   # enabled: true, error_codes: []
ros2 topic echo /rebotarm/joint_states --once
```

再把 `dry_run` 关掉：

```bash
ros2 launch rebot_stereo_grasp pick_and_place.launch.py \
  dry_run:=false \
  auto_enable:=true \
  camera_frame:=camera_optical \
  pre_grasp_clearance:=0.08 \
  finger_offset:=0.02 \
  lift_clearance:=0.06 \
  gripper_close_mode:=force \
  gripper_max_effort:=1.0 \
  move_duration:=8.0 \
  approach_duration:=6.0 \
  lift_duration:=6.0 \
  moveit_velocity_scaling:=0.1 \
  moveit_acceleration_scaling:=0.1
```

第一次务必先小幅运动、低速、空载，确认 `[EXEC][APPROACH]` 的目标位姿和
RViz 一致，再抓真实物体。急停优先，不要只依赖软件停止。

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

### 执行器（无硬件）

Dry-run，验证位姿编排和夹爪映射：

```bash
# 终端 A
ros2 run rebot_stereo_grasp grasp_executor --ros-args \
  -p dry_run:=true -p auto_detect:=false

# 终端 B
python3 test/executor_dry_run_test.py
```

接假机械臂 action server，验证真实动作顺序：

```bash
# 终端 A
ros2 run rebot_stereo_grasp grasp_executor --ros-args \
  -p dry_run:=false -p auto_detect:=false

# 终端 B
python3 test/executor_smoke_test.py
```

预期：

```text
move 1: (0.3000, 0.0000, 0.2600) 4.00s   # PRE_GRASP
move 2: (0.3000, 0.0000, 0.1800) 3.00s   # APPROACH
move 3: (0.3000, 0.0000, 0.2400) 3.00s   # LIFT
gripper 1: pos=-3.8889 effort=1.000
gripper 2: pos=0.0000 effort=1.000
PASS
```

全链路（假相机 → bridge → executor，dry-run）：

```bash
ros2 launch rebot_stereo_grasp pick_and_place.launch.py \
  dry_run:=true camera_frame:=camera_optical \
  hggd_script:=$PWD/test/fake_hggd.py hggd_python:=/usr/bin/python3

python3 test/full_chain_test.py
```

真实相机（容器内，手眼 TF 已内置）：

```bash
# A. 只用 ROS 相机节点
ros2 launch rebot_stereo_grasp pick_and_place.launch.py dry_run:=true

# B. 网页 + ROS 共用同一路相机（视觉网页保持可用）
python3 depth/mono_fusion.py --live --web --ros --port 8080 \
  --segmenter fastsam --depth-min 177 --depth-max 500 --profile quality
ros2 launch rebot_stereo_grasp pick_and_place.launch.py \
  dry_run:=true camera_start:=false

# 触发一次抓取（dry-run 不动机械臂）
ros2 service call /rebot_stereo_grasp/execute std_srvs/srv/Trigger
```

`pick_and_place.launch.py` 默认发布 `end_link -> camera_optical`
（见 `calibration/results/t_end_cam.yaml`），并启动 `stereo_camera`、
`grasp_bridge` 和 `grasp_executor`。用 `--ros` 跑网页时把
`camera_start:=false`，避免两个进程同时占用 `/dev/video0`。

MoveIt 后端（假 MoveIt 服务/动作，无 move_group）：

```bash
# 终端 A
ros2 run rebot_stereo_grasp grasp_executor --ros-args \
  -p dry_run:=false -p auto_detect:=false \
  -p motion_backend:=moveit -p use_planning_scene:=true

# 终端 B
python3 test/moveit_smoke_test.py
```

预期：

```text
counts: {'ik': 3, 'plan': 3, 'execute': 3, 'apply': 6, 'get_scene': 2,
         'gripper': 2}
PASS
```

## 6. 还没接的部分

按优先级：

1. **手眼标定**：`T_base_cam` 目前依赖外部 TF；真机需要 `T_end_cam` 和当前 FK。
2. **夹爪标定**：`width` 米 → `gripper` 电机位置目前是线性近似，需要用实测表替换。
3. **真机场景参数**：MoveIt 的桌面/物体 box 默认取仿真值，必须按现场改；`object_height` 还没有实测。
4. **place/stack**：已复用 pick + lift，还没有仿真里的 place_pre/place/retreat、两段张开和逐层垛顶重测。
5. **视觉复测阈值**：`refine_at_pregrasp` 已实现但默认关闭，需要真机数据调 `refine_*`。
6. **复检与重试**：抬升后已有夹爪状态判断，失败自动重抓还没有。
7. **安全**：看门狗、超时、`/rebotarm/disable`、硬件急停；当前已有单步超时和 `dry_run`。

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
