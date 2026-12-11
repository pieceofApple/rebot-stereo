# B601-RS 真机控制命令

适用于当前 B601-RS、SocketCAN `can0`、ROS 2 Jazzy。驱动命名空间为 `/rebotarm_rs`，MoveIt 规划组为 `arm`，末端帧为 `gripper_end`。加长指爪的实际夹持面与扫掠范围需要单独测量。RS 过载可能直接失能并下坠，执行失能、模式切换或驱动停机前应先确认机械臂有可靠物理支撑。

## 连接和只读检查

在宿主机进入运行驱动的容器，然后加载 ROS 环境。

```bash
docker exec -it rebot-arm-driver bash
source /opt/ros/jazzy/setup.bash
source /build/install/setup.bash
NS=/rebotarm_rs

ros2 topic echo "$NS/arm_status" --once
ros2 topic echo "$NS/joint_states" --once --qos-reliability best_effort
ros2 topic echo "$NS/gripper/state" --once --qos-reliability best_effort
ros2 run tf2_ros tf2_echo base_link gripper_end
```

当前 RS 正常保持状态曾实测为 `enabled: true`、`control_loop_active: true`、`state_machine: IDLE`、六轴状态码均为 `2` 且 `error_codes: []`。动作前检查反馈时间戳，动作后核对实际位置和驱动状态。

## 夹爪开合

| 项目 | 当前 RS 配置 |
|---|---|
| 电机角度最小值 | **0.000 rad**，闭合目标 |
| 电机角度最大值 | **+4.712 rad**，当前驱动配置上限 |
| 张开方向 | 电机角度增加 |
| 驱动到位误差 | 小于 **0.12 rad**，精确到位需独立读反馈 |
| 普通开合指令力矩上限 | 运动 **0.45 N·m**，低速 **0.40 N·m** |
| 专用夹取指令力矩上限 | 显式请求 `max_effort: 0.55` 时，闭合运动 **0.55 N·m**，低速 **0.50 N·m** |
| URDF 指爪关节范围 | 每侧 **0–0.050 m**，实际开口还受加长指爪安装几何影响 |

用 `gripper/set` 设明确角度。以下命令是独立示例，按需选择一条执行。

```bash
# 部分张开
ros2 service call "$NS/gripper/set" rebotarm_msgs/srv/SetGripper '{position: 1.5}'
# 部分张开至 4 rad
ros2 service call "$NS/gripper/set" rebotarm_msgs/srv/SetGripper '{position: 4.0}'
# 闭合目标
ros2 service call "$NS/gripper/set" rebotarm_msgs/srv/SetGripper '{position: 0.0}'
```

`gripper/open` 和 `gripper/close` 也可用，类型均为 `rebotarm_msgs/srv/GripperCommand`。传 `{position: 0.0, timeout: 3.0}` 会选择该服务的默认目标，分别为 **4.712** 和 **0.0 rad**。正数 `timeout` 的单位为秒，非正值使用默认 **3 s**。

RS 的 `gripper/set` 可为单次闭合请求设置 `max_effort`。该字段的单位是电机侧 N·m，省略或填 0 时使用普通开合上限。夹取时用实际开口、力矩反馈和现场观察确认接触。

## 六轴位置和规划限位

| 轴 | RS URDF 位置下限（rad） | 上限（rad） |
|---|---:|---:|
| joint1 | −2.80 | 2.80 |
| joint2 | 0.00 | 3.14 |
| joint3 | 0.00 | 3.14 |
| joint4 | −1.57 | 1.57 |
| joint5 | −1.57 | 1.57 |
| joint6 | −3.14 | 3.14 |

RS MoveIt 配置对六轴分别设置 **1.0 rad/s** 速度上限和 **1.0 rad/s²** 加速度上限，默认缩放均为 **0.2**。此前手眼采集请求的缩放均为 **0.04**。指爪的 MoveIt 平移速度和加速度上限分别为 **0.2 m/s** 和 **0.5 m/s²**。这些值是规划参数，带负载时的可用余量取决于姿态和实际机构。

| 控制接口 | 参数和作用 |
|---|---|
| `/compute_cartesian_path` | MoveIt 直线规划。指定 `base_link`、`arm`、`gripper_end`，位置单位为米，姿态用四元数。设 `avoid_collisions: true`，检查轨迹完成比例和六轴限位后再执行。 |
| `$NS/follow_joint_trajectory` | `control_msgs/action/FollowJointTrajectory`。提交规划后的六轴轨迹，关节位置单位为 rad，时间用 `time_from_start`。核对动作结果和实时关节反馈。 |
| `$NS/move_to_pose` | `rebotarm_msgs/action/MoveToPose`。输入 `target_pose` 和秒为单位的 `duration`，会发起真机运动。 |
| `$NS/move_to_pose_ik` | `rebotarm_msgs/srv/MoveToPoseIK`。输入 `target_pose`，会启动末端控制并提交 IK 目标。离线求解使用 MoveIt 的 `/compute_ik`。 |
| `$NS/gripper/command` | `control_msgs/action/GripperCommand`。可用 `ros2 interface show control_msgs/action/GripperCommand` 检查接口字段，位置和到位状态仍需与实际夹爪反馈核对。 |

旧 DM 观察位的第 2、3 轴为负值，会超出 RS 限位。RS 手眼外参和加长指爪碰撞几何仍待验证，涉及相机坐标的抓取目标和扫掠范围需按实物核对。

## 使能、回零和维护

以下服务均为 `std_srvs/srv/Trigger`，通过 `ros2 service call "$NS/服务名" std_srvs/srv/Trigger '{}'` 单独调用。

| 服务名 | 作用 |
|---|---|
| `enable` | 使能电机，建立保持力矩。 |
| `safe_home` | 发起驱动回零流程，会闭爪并执行六轴回零。确认指爪和回零路径有净空后再调用。 |
| `disable` | 解除保持力矩，有下坠风险。 |
| `gravity_compensation/start` | 切入重力补偿控制。 |
| `gravity_compensation/stop` | 退出重力补偿控制。 |

`$NS/set_zero` 使用 `rebotarm_msgs/srv/SetZero`，字段为 `joint_name`。这是修改编码器零点的维护接口。日常回到零位使用 `safe_home`。

## 配置与实现

- [RS 驱动配置](../ros2_ws/third_party/reBotArmController_ROS2/src/rebotarm_bringup/config/rebotarm_hardware.yaml)
- [RS URDF](../ros2_ws/third_party/reBotArmController_ROS2/src/rebotarm_bringup/description/RS/urdf/ReBot_Arm_RS.urdf)
- [RS MoveIt 限位](../ros2_ws/third_party/reBotArmController_ROS2/src/rebotarm_moveit_config/config/joint_limits_rs.yaml)
- [驱动服务实现](../ros2_ws/third_party/reBotArmController_ROS2/src/rebotarmcontroller/rebotarmcontroller/ros_services.py)
