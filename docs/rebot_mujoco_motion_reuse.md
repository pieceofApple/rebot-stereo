# 复用 `rebot-mujoco` 运动策略

分支来源：`git@gitea.nstar.ltd:Antonio/rebot.git`，`rebot-mujoco`（`0b44439`）。

## 1. `rebot-mujoco` 是什么

它是一个 ROS 2 Jazzy + MuJoCo 的仿真栈：

```text
MuJoCo 物理/相机/关节轨迹
  → 双目 SGBM + mono prior
  → FastSAM / YOLO / HGGD
  → MoveIt 2（OMPL RRTConnect）
  → stereo_pick_node 抓取/码垛状态机
```

和当前 `rebot-stereo` + `reBotArmController_ROS2` 真机栈相比：

| 环节 | `rebot-mujoco` | 当前真机方案 |
|---|---|---|
| 机械臂 | MuJoCo 模型 + `FollowJointTrajectory` | B601-DM 真机 + `reBotArmController_ROS2` |
| 相机 | MuJoCo 渲染双目 | USB 双目 `/dev/video0` + refined 深度 |
| 感知 | FastSAM/分割 + 点云顶面量测 + HGGD | FastSAM + HGGD（左相机 6-DoF） |
| 运动 | MoveIt `compute_ik` → `plan_kinematic_path` → `execute_trajectory` | 之前只有 `/rebotarm/move_to_pose` 点到点 |
| 碰撞 | MoveIt PlanningScene：桌面、物体、attach/detach | 之前只有工作空间边界检查 |
| 夹爪 | 手指关节 `FollowJointTrajectory`，过盈 2.5 mm | 电机位置 `GripperCommand` + 线性映射 |
| 接近 | 预抓取 → 预抓取位视觉复测 → 下降 | 预抓取 → 直接下降 |
| 释放 | 两段张开 + 停 0.5 s + 回撤 | 暂无放置段 |

## 2. 复用了什么

### 2.1 MoveIt 运动后端

新增 `moveit_backend.py`，把 `stereo_pick_node` 的：

```text
/compute_ik                GetPositionIK
/plan_kinematic_path       GetMotionPlan (OMPL RRTConnect)
/execute_trajectory        ExecuteTrajectory
```

搬到真机执行器。`grasp_executor` 现在有：

```text
motion_backend:=driver     # 原来的 /rebotarm/move_to_pose
motion_backend:=moveit     # MoveIt 规划 + /rebotarm/follow_joint_trajectory
```

MoveIt 硬件模式使用官方已有的：

```text
ros2 launch rebotarm_moveit_config hardware.launch.py
```

它的 `moveit_hardware_controllers.yaml` 把控制器动作映射到
`/rebotarm/follow_joint_trajectory`，正好是驱动的动作名。

### 2.2 规划参数

从 `grasp_demo.yaml` 取的安全值：

```text
planner                  RRTConnect
pipeline                 ompl
allowed_planning_time    8.0 s
planning_attempts        5
velocity_scaling         0.5     # 仿真用 0.8，真机先保守
acceleration_scaling     0.3     # 仿真用 0.5
joint_tolerance          0.02 rad
```

### 2.3 规划场景

新增可选的 PlanningScene：

- 桌面 box：`table_center`、`table_dimensions`（默认取仿真的
  `[0.28, 0, 0.01]`、`[0.70, 0.70, 0.02]`）；
- 目标 box：用 HGGD 的 `width` 作为 XY，`object_height` 作为 Z；
- 允许夹爪/目标、桌面/base 的接触；
- 闭合后 `attach_object`，抬升后 `detach_object`（可配置）。

真机桌面尺寸和高度必须按现场改，默认值只是仿真的桌子。

### 2.4 预抓取位视觉复测

仿真在预抓取位停住后重新分割目标，纠正测量偏差。真机版：

```text
motion_backend=moveit/driver
refine_at_pregrasp:=true
```

流程：

```text
移动到 pre_grasp
  → 停 refine_settle
  → 再调用 /rebot_stereo_grasp/detect（新的 HGGD 帧）
  → 比较新旧 translation
  → 超过 reject 阈值就放弃，保留原抓取
  → 否则按 max_xy/max_z 限幅修正
  → 用原姿态、修正后的位置重新规划 APPROACH
```

默认关闭，因为近距离 HGGD 的表现要先在真机上验证。日志：

```text
[EXEC][REFINE] old=... new=... applied=...
```

### 2.5 夹爪过盈与停稳

仿真的 `grasp_squeeze=2.5 mm`（每侧）和 `release_settle_s=0.5` 被移植为：

```text
gripper_close_mode=position
gripper_close_squeeze=0.0025   # 每侧，总过盈 5 mm
gripper_width_extra=0.003      # 可选：补偿 HGGD/立体宽度偏大
close_settle=0.4
lift_settle=0.5
```

`force` 模式仍然保留；真实夹持力仍由电机 MIT 参数决定。

## 3. 没有直接搬的部分

| 仿真 | 真机 | 原因 |
|---|---|---|
| 固定 `tcp_rpy=[0,0.7854,0]` | HGGD 的 6-DoF 旋转 | 真机抓取方向由 HGGD 决定 |
| `finger_left/right` 关节轨迹 | `GripperCommand` 电机位置 | 驱动接口不同 |
| 点云顶面/桌面平面量测 | HGGD + refined 深度 | 真机已有感知链路 |
| attach/detach + 码垛 | 只做到 pick + lift | 还没有放置目标/垛顶测量 |
| MuJoCo 理想相机 | USB 双目 + 手眼标定 | 真机需要外参 |
| 仿真 `use_sim_time` | 墙上时间 | 驱动是实时系统 |

## 4. 运行

```bash
# 1. 驱动（不要用 bringup，避免和 hardware.launch 重复 robot_state_publisher）
ros2 launch rebotarm_bringup driver.launch.py

# 2. MoveIt 硬件模式
ros2 launch rebotarm_moveit_config hardware.launch.py use_rviz:=false

# 3. 感知 + MoveIt 执行器（先 dry-run）
ros2 launch rebot_stereo_grasp pick_and_place.launch.py \
  dry_run:=true \
  motion_backend:=moveit \
  camera_frame:=camera_optical \
  use_planning_scene:=true

ros2 service call /rebot_stereo_grasp/execute std_srvs/srv/Trigger
```

确认 RViz/日志后：

```bash
ros2 launch rebot_stereo_grasp pick_and_place.launch.py \
  dry_run:=false \
  motion_backend:=moveit \
  camera_frame:=camera_optical \
  use_planning_scene:=true \
  table_center:="[0.28, 0.0, 0.01]" \
  table_dimensions:="[0.70, 0.70, 0.02]" \
  object_height:=0.05 \
  moveit_velocity_scaling:=0.5 \
  moveit_acceleration_scaling:=0.3 \
  refine_at_pregrasp:=false
```

数组参数在 launch 里没有直接暴露，可用 `--ros-args -p` 或直接改
`moveit_backend` 的默认参数。

## 5. 已验证

在 `rebotarm-ros2:jazzy` 容器里用假的 MoveIt 服务/动作跑通：

```text
/compute_ik                3 次（pre / approach / lift）
/plan_kinematic_path       3 次
/execute_trajectory        3 次
/apply_planning_scene      6 次（清场、桌面+物体、两次 ACM、attach）
/rebotarm/gripper/command  2 次（open / close）
refine detect              1 次
```

结果：

```text
execute: True grasp sequence complete
PASS
```

## 6. 下一步

1. 真机确认桌面/物体 box 尺寸，否则 MoveIt 会把桌面当成障碍或忽略；
2. 打开 `refine_at_pregrasp`，用真机数据调 `refine_*` 阈值；
3. 增加 place/stack：复用 `_pick_and_place` 的 place_pre/place/retreat 和
   两段张开；
4. 把 `object_height` 从 HGGD/点云实测，而不是固定 0.05；
5. 对黑色/透明物体，MoveIt 的 object box 可能过保守，允许抓取时临时关闭
   目标碰撞。