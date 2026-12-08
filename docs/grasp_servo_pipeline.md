# 机械臂视觉抓取链路（FastSAM → 双 TRACK → MoveIt2 逼近 → HGGD → 执行）

> 平台：Seeed reBot Arm B601-DM + 腕部被动双目（eye-in-hand）
> 更新：2026-12-04
> 相关脚本目录：`tools/grasp_servo/`
> 相关 ROS 包：`ros2_ws/src/rebot_stereo_grasp`（camera / bridge / executor）

本文描述**当前实际可运行**的抓取链路、启动顺序、每一步命令、脚本用法和安全机制。
所有命令默认在宿主机执行，通过 `docker exec` 进入容器 `rebot-arm-driver`。

> 这些 Python 脚本依赖 ROS 2（`rclpy`），**不能在宿主机直接 `python3` 运行**。
> 宿主机上请用 `bash tools/grasp_servo/run.sh <脚本> [参数]`，它会自动进入容器并 source ROS。

---

## 0. 总览

```text
                 ┌─────────────────────────────┐
  左/右目图像 ──► │ FastSAM 分割（类无关）       │──► 人/LLM 选定目标 OBJ 编号
                 └─────────────────────────────┘
                              │ OBJ_ID
                              ▼
                 ┌─────────────────────────────┐
                 │ NanoTrack 左目 + 右目独立跟踪 │──► /servo/track, /servo/track_r
                 └─────────────────────────────┘
                              │ 左/右框 + 视差/深度
                              ▼
                 ┌─────────────────────────────┐
                 │ 相对视觉伺服（偏移量 → 目标点）│
                 │ MoveIt2 /move_action          │
                 └─────────────────────────────┘
                              │ 距指尖 10 cm → 5 cm、且在工具轴上
                              ▼
                 ┌─────────────────────────────┐
                 │ HGGD 6-DoF 位姿 + 宽度       │（fused 深度）
                 └─────────────────────────────┘
                              │ PoseStamped + width
                              ▼
                 ┌─────────────────────────────┐
                 │ grasp_executor（MoveIt backend）│
                 │ open → pre-grasp → refine →   │
                 │ approach → close → lift → verify │
                 └─────────────────────────────┘
                              │
                              ▼
                    力矩 / 堵转 / 宽度判定是否夹住
```

关键原则：

1. **不用“视觉坐标 → IK”**。视觉只给出相对当前位姿的偏移量，目标点 = 当前位姿 + 偏移，再交给 MoveIt2。
2. **左右目都做 TRACK**，用视差测深并用左右一致性判断是否跟丢。
3. 逼近分两段：先到 **10 cm**，再对中并到 **5 cm**（物体落在夹爪中轴线上）。
4. HGGD 用 **fused 深度**（双目 + 单目 DepthAnythingV2）；纯双目在光滑橙球上大量空洞。
5. 所有运动经过 MoveIt2，带关节限位、力矩/过温、堵转、不可达保护。

---

## 1. 环境与启动

### 1.1 容器与设备映射

机械臂串口在主机上是 `/dev/ttyACM0` 或 `/dev/ttyACM1`（**每次断电/USB 重插会变**），
相机是 `/dev/video1`。先确认：

```bash
ls -l /dev/ttyACM* /dev/video1
```

用当前设备重建容器（示例假设主机为 `/dev/ttyACM1`）：

```bash
docker stop -t 20 rebot-arm-driver 2>/dev/null

docker run -d --rm --name rebot-arm-driver --network host \
  -v /home/serin/project/rebot-stereo:/workspace -w /workspace/ros2_ws \
  -e PYTHONPATH=/workspace/ros2_ws/arm_bootstrap \
  -e REBOT_ARM_MCU_SERIAL=1 \
  -e REBOT_ARM_CHANNEL=/dev/ttyACM0 \
  -e REBOT_STEREO_ROOT=/workspace \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
  --device=/dev/ttyACM1:/dev/ttyACM0 \
  --device=/dev/video1:/dev/video0 \
  rebotarm-ros2:jazzy-vision \
  bash -lc 'source /opt/ros/jazzy/setup.bash; source install/setup.bash; \
            exec ros2 launch rebotarm_bringup driver.launch.py \
            model:=dm channel:=/dev/ttyACM0 cmd_arbitration:=reject joint_state_rate:=30.0'
```

> 容器内统一把串口叫 `/dev/ttyACM0`、相机叫 `/dev/video0`。

### 1.2 motor_bridge：扫描与使能

`motorbridge` 是底层串口桥，驱动通过它与 DM 电机通信。

**扫描电机 ID（注意：必须先停驱动）**

`motorbridge scan` 需要**独占串口**，而驱动进程（`reBotArmController`）已经占着
`/dev/ttyACM0`。驱动在跑时直接扫描会失败：

```text
[motorbridge-cli] controller_close_bus failed: controller has no motor;
                  add a motor before calling this operation
```

真正的错误被 SDK 的 `finally: close_bus()` 覆盖了，其实是：

```text
add_damiao_motor failed: open mcu-serial port /dev/ttyACM0 failed:
Device or resource busy
```

所以要么先停驱动，要么直接用封装脚本（会依次 safe_home → disable → 停容器 → 扫描 → 重启）：

```bash
bash tools/grasp_servo/scan_motors.sh
# 无人值守
ASSUME_YES=1 bash tools/grasp_servo/scan_motors.sh
# 扫完不重启
RESTART=0 bash tools/grasp_servo/scan_motors.sh
```

手动流程：

```bash
# 1) 安全收尾并停容器
bash tools/grasp_servo/stop_session.sh
docker stop -t 20 rebot-arm-driver

# 2) 一次性容器扫描（不启动驱动）
docker run --rm --network host --device=/dev/ttyACM0:/dev/ttyACM0 \
  rebotarm-ros2:jazzy-vision \
  python3 -m motorbridge scan --vendor damiao --transport mcu-serial \
    --serial-port /dev/ttyACM0 --serial-baud 921600 --model 4340P \
    --start-id 1 --end-id 7 --timeout-ms 300

# 3) 重新启动
MODEL=dm bash tools/grasp_servo/start_session.sh
```

> 正常抓取不需要扫描；驱动启动时已经使能并通过 `/rebotarm/joints/jointN/state`
> 报告 `status_code`/力矩。扫描只用于确认 ID、排查总线问题。

或者用原来的启动脚本（带确认流程）：

```bash
MODEL=dm bash scripts/start_arm.sh          # 交互确认后启动驱动
# ASSUME_YES=1 DETACH=1 MODEL=dm bash scripts/start_arm.sh   # 无人值守
```

**使能 / 失能 / 回零 / 安全回位（ROS 服务）**

```bash
# 使能（保持当前姿态）
bash tools/grasp_servo/ros2.sh service call /rebotarm/enable \
  std_srvs/srv/Trigger '{}'

# 其他服务
bash tools/grasp_servo/ros2.sh service call /rebotarm/disable \
  std_srvs/srv/Trigger '{}'
bash tools/grasp_servo/ros2.sh service call /rebotarm/safe_home \
  std_srvs/srv/Trigger '{}'
bash tools/grasp_servo/ros2.sh service call /rebotarm/gravity_compensation/start \
  std_srvs/srv/Trigger '{}'
bash tools/grasp_servo/ros2.sh service call /rebotarm/gravity_compensation/stop \
  std_srvs/srv/Trigger '{}'

# 把当前位姿设为零点（谨慎；通常在机械零位执行）
bash tools/grasp_servo/ros2.sh service call /rebotarm/set_zero \
  rebotarm_msgs/srv/SetZero '{joint_name: ""}'
```

**检查电机状态（重要）**

```bash
bash tools/grasp_servo/run.sh servo_node.py status
```

或逐个看原始消息：

```bash
for j in 1 2 3 4 5 6; do
  bash tools/grasp_servo/ros2.sh topic echo /rebotarm/joints/joint$j/state --once \
    | grep -E "torque|status_code"
done
```

`status_code` 含义（DM）：

| code | 含义 |
|---|---|
| 0 | 失能 |
| 1 | 正常使能 |
| 8 / 9 | 过压 / 欠压 |
| 10 / 11 | 过流 / MOS 过温 |
| 12 | **线圈过温保护（锁存，需断电冷却）** |
| 13 / 14 | 通信丢失 / 过载 |

出现 `12` 时脚本会拒绝运动，必须**断电冷却后重新上电**。

### 1.3 MoveIt2（提供 TF 与规划）

```bash
docker exec -d rebot-arm-driver bash -lc 'source /opt/ros/jazzy/setup.bash; \
  source /workspace/ros2_ws/install/setup.bash; \
  exec ros2 launch rebotarm_moveit_config hardware.launch.py \
    model:=dm use_rviz:=false > /tmp/moveit.log 2>&1'
```

验证 `base_link → end_link` 与当前关节 FK 一致：

```bash
docker exec rebot-arm-driver bash -lc 'source /opt/ros/jazzy/setup.bash; \
  source /workspace/ros2_ws/install/setup.bash; \
  ros2 run tf2_ros tf2_echo base_link end_link'
```

> 驱动 `joint_states` 已改为 **RELIABLE** QoS；否则 `robot_state_publisher` 收不到、
> TF 会冻结在启动姿态（这是早期“坐标/IK 全错”的根因）。

### 1.4 相机 + 抓取管线（fused 深度）

```bash
docker exec -d rebot-arm-driver bash -lc 'source /opt/ros/jazzy/setup.bash; \
  source /workspace/ros2_ws/install/setup.bash; \
  export CALIB_V_OFFSET_640=72.7; \
  exec ros2 launch rebot_stereo_grasp pick_and_place.launch.py \
    dry_run:=false auto_enable:=true \
    camera_frame:=camera_optical \
    depth_topic:=/stereo/depth \
    camera_use_mono:=true camera_rate:=5.0 \
    motion_backend:=moveit \
    moveit_velocity_scaling:=0.12 moveit_acceleration_scaling:=0.1 \
    camera_x:=-0.098817 camera_y:=0.036413 camera_z:=0.099021 \
    camera_roll:=-2.196666 camera_pitch:=-0.030227 camera_yaw:=-1.560548 \
    gripper_close_mode:=force gripper_max_effort:=1.0 \
    refine_at_pregrasp:=true pre_grasp_clearance:=0.08 finger_offset:=0.02 \
    lift_clearance:=0.06 move_duration:=8.0 approach_duration:=6.0 \
    lift_duration:=6.0 approach_tilt_deg:=80.0 > /tmp/pipeline.log 2>&1'
```

确认融合深度：

```bash
docker exec rebot-arm-driver bash -lc 'grep "pub " /tmp/pipeline.log | tail -3'
# 期望：pub 2.5 Hz  valid=100%
```

### 1.5 Web 面板与状态写入

```bash
docker exec -d rebot-arm-driver bash -lc 'source /opt/ros/jazzy/setup.bash; \
  source /workspace/ros2_ws/install/setup.bash; \
  exec python3 /workspace/tools/grasp_servo/cam_web.py > /tmp/cam_web.log 2>&1'

docker exec -d rebot-arm-driver bash -lc 'source /opt/ros/jazzy/setup.bash; \
  source /workspace/ros2_ws/install/setup.bash; \
  exec python3 /workspace/tools/grasp_servo/state_writer.py > /tmp/state_writer.log 2>&1'
```

浏览器打开 `http://<主机IP>:8080/`，六个面板：`rgb / right / seg / depth / sdepth / hggd`。
左/右目叠加：base 网格、TRACK 框、绿轴（夹爪中轴线）、蓝箭头（伺服运动方向）。

---

## 2. 抓取流程（逐步）

本节所有命令都在宿主机 `~/project/rebot-stereo` 目录下、原样复制即可执行。
不需要先定义 `RUN` 变量，也不会出现 `ros2: command not found`：

| 想执行 | 用这个 |
|---|---|
| Python 脚本 | `bash tools/grasp_servo/run.sh <脚本> [参数]` |
| `ros2` 命令 | `bash tools/grasp_servo/ros2.sh <ros2 子命令> [参数]` |

`ros2.sh` 例子：

```bash
bash tools/grasp_servo/ros2.sh topic list
bash tools/grasp_servo/ros2.sh service call /rebotarm/enable std_srvs/srv/Trigger '{}'
```

### Step 0：状态检查

```bash
bash tools/grasp_servo/run.sh servo_node.py status
```

输出每个关节的 `status_code` 与力矩，并给出 `safe: True/False`。
`False` 时禁止运动。

### Step 0b：抬到观察位（必须，否则相机看不到桌面）

```bash
bash tools/grasp_servo/run.sh moveit_joint.py \
  0.849 -0.872 -1.097 1.175 0.718 0.947
```

这是腕部俯视桌面的观察位，末端约在 `(0.22, 0.07, 0.27) m`。
执行成功会打印 `exec code 1` 和最终关节角。

确认相机画面：

```bash
# 浏览器打开 http://<主机IP>:8080/ ，应能看到桌面和物体
```

> 如果 MoveIt 报 `CheckStartStateCollision`，先用
> `moveit_joint.py 0 0 0 0 0 0` 回零点，再回观察位。

### Step 1：FastSAM 分割，选定目标

```bash
bash tools/grasp_servo/run.sh servo_node.py pick
```

打印形如：

```
OBJ  0 uv=(0.412,0.603) z=0.365 area=4225 bbox=(364,294,64,64) BGR=(52,108,246)
```

字段含义：

| 字段 | 含义 |
|---|---|
| `OBJ 0` | FastSAM 实例编号（**每次运行会变**，只用于本次） |
| `uv` | 质心归一化坐标（0–1），乘上 960/540 得到像素 |
| `z` | 该实例的中位深度（米） |
| `area` | bbox 面积（像素²） |
| `bbox=(x,y,w,h)` | **左上角 x、左上角 y、宽、高，单位像素，坐标系是 960×540 左目图** |
| `BGR` | 该实例的平均颜色，用来认物体（橙色球是 `R` 高、`B` 低，如 `(52,108,246)`） |

图片保存到两处：

```bash
# 容器内 /tmp（容器重建会丢）
docker cp rebot-arm-driver:/tmp/servo_pick.png ./pick.png

# 直接看宿主机（推荐）
# ~/project/rebot-stereo/out/servo_pick.png
```

由人/LLM 根据图选定目标（例如橙色球），**只需要记下它的 `OBJ` 编号**。
不需要测量或抄 bbox，后续命令都用这个编号。**不要自动选**，先看图确认。

### Step 2：双 TRACK（只跟踪，不动）

```bash
bash tools/grasp_servo/run.sh servo_node.py trackobj <OBJ_ID> 600
```

例如 `pick` 里橙球是 `OBJ 0`，就写：

```bash
bash tools/grasp_servo/run.sh servo_node.py trackobj 0 600
```

参数含义：

| 参数 | 含义 |
|---|---|
| `OBJ_ID` | Step 1 里目标那一行的 `OBJ` 编号 |
| `600` | 跟踪秒数，可省略（默认 300） |

脚本会自己重新分割、取该编号的框并初始化左右目，**不需要你填任何像素坐标**。

- 左目框：该 `OBJ` 的 bbox；右目框：按 `z≈0.36` 的视差自动初始化；
- 发布 `/servo/track`、`/servo/track_r`；
- Web 上左右目各一个黄框 + 红点；**进程退出后 2 秒内框自动消失**。

```bash
# 确认话题
bash tools/grasp_servo/ros2.sh topic echo /servo/track --once
bash tools/grasp_servo/ros2.sh topic echo /servo/track_r --once
```

> 如果提示 `OBJ n not found`，说明这个编号在当前帧不存在：
> 重新 `pick`，用新输出里目标那一行的编号。
> `trackonly X Y W H` 仍然保留，但只是 bbox 兜底，正常流程不需要用。

### Step 3：逼近到 10 cm（沿“夹爪原点 → 物体”直线）

```bash
bash tools/grasp_servo/run.sh servo_node.py approach_obj 0 0.10
```

| 参数 | 含义 |
|---|---|
| `0` | 目标 `OBJ` 编号（和 Step 1/2 同一个） |
| `0.10` | 停在距指尖 10 cm，可省略（默认 0.10） |

脚本自己分割并取该对象的框，**不需要像素坐标**。

每一步：`Δ = P_obj - (P_gripper + axis·stop)` 的轴向分量 → 目标点 = 当前位姿 + Δ。
MoveIt2 规划执行；到 10 cm 自动停并保持跟踪 90 s。

> bbox 版本 `approach_dist X Y W H 0.10` 仍保留，但只在编号不稳定时兜底。

### Step 4：对中到工具轴 + 5 cm

```bash
# 4.0 先张爪，避免手指挡视野（也可在 Step 3 前做）
bash tools/grasp_servo/ros2.sh action send_goal /rebotarm/gripper/command \
  control_msgs/action/GripperCommand \
  '{command: {position: -2.965, max_effort: 1.0}}'

# 4.1 重新分割：物体变近了，编号可能变，重新确认目标那一行
bash tools/grasp_servo/run.sh servo_node.py pick

# 4.2 用新的 OBJ 编号对中到 5 cm（示例编号 3）
bash tools/grasp_servo/run.sh servo_node.py align_obj 3 0.05
```

| 参数 | 含义 |
|---|---|
| `3` | 4.1 里目标那一行的 `OBJ` 编号 |
| `0.05` | 停在距指尖 5 cm，可省略（默认 0.05） |

`align_obj` 的偏移量：

```text
delta = P_obj - (P_fingertip + axis · 0.05)
```

同时修正横向（上轴）与轴向（5 cm），误差 < 8 mm 打印 `ALIGNED` 并停。

### Step 5：HGGD 位姿估计（fused 深度）

```bash
bash tools/grasp_servo/ros2.sh service call /rebot_stereo_grasp/detect \
  std_srvs/srv/Trigger '{}'
```

期望返回：

```
score 0.441 width 19.7 mm source hggd frame camera_optical
```

- `source hggd` 表示学习模型给出了 6-DoF 位姿（`bridge_node` 已改为**优先 hggd**）；
- 同时发布 `/rebot_stereo_grasp/target_pose`（`base_link`）与 `/width`；
- `/rebot_stereo_grasp/debug` 给出 `rejected` 统计：`no_depth`、`gamma`、`width` 等。

若 `no_depth` 很大，说明深度空洞，检查是否用了 `camera_use_mono:=true` 与
`depth_topic:=/stereo/depth`。

### Step 6：执行抓取

```bash
bash tools/grasp_servo/ros2.sh service call /rebot_stereo_grasp/execute \
  std_srvs/srv/Trigger '{}'
```

执行器状态机：

```text
DETECT → COMPUTE → OPEN → PRE_GRASP → (REFINE) → APPROACH → CLOSE → LIFT → VERIFY
```

`motion_backend:=moveit` 时所有位姿由 MoveIt2 规划，带规划场景（桌面/物体）。
日志：

```bash
docker exec rebot-arm-driver bash -lc 'grep "\[EXEC\]" /tmp/pipeline.log | tail -20'
```

### Step 7：判定是否夹住

看 `CLOSE` 行：

```
[EXEC][CLOSE] done position=-0.1135 effort=0.0269 stalled=False reached_goal=True
```

- `stalled=True` 或 `effort` 明显上升（>0.25）→ 接触，可能夹住；
- `position≈0` 且 `effort≈0` → 空夹；
- `VERIFY` 会给出 `HELD/MISSED` 判断。

夹爪宽度换算（DM）：

```text
width_mm = -16.545 * position + 5.247
```

### 备用：无 HGGD 的直接抓取

```bash
python3 /workspace/tools/grasp_servo/servo_node.py grasp_now 0.068 0.05
```

沿工具轴前进 68 mm → 力控闭合 → 抬升 50 mm，用 effort/宽度判定。
适合 HGGD 位姿不可信时的人工兜底。

---

## 3. 脚本参考

目录：`/workspace/tools/grasp_servo/`（容器内路径；宿主机是 `~/project/rebot-stereo/tools/grasp_servo/`）。

### 3.0 两条通用规则

1. 所有 Python 脚本依赖 ROS 2，**不能**在宿主机直接 `python3 xxx.py`。
2. 在宿主机仓库根目录用 `bash tools/grasp_servo/run.sh <脚本> [参数]`；
   在容器内则先 source，再用 `python3 /workspace/tools/grasp_servo/<脚本> [参数]`。

`run.sh` 的作用就是替你进容器并 source ROS：

```bash
cd ~/project/rebot-stereo
bash tools/grasp_servo/run.sh servo_node.py status
```

### 3.1 `run.sh` — 宿主侧执行包装

| 项 | 说明 |
|---|---|
| 用法 | `bash tools/grasp_servo/run.sh <脚本名> [参数...]` |
| 脚本名 | 相对 `tools/grasp_servo/` 的路径，如 `servo_node.py`、`diagnostics/obj_base.py` |
| 环境变量 | `NAME`：容器名，默认 `rebot-arm-driver` |
| 前提 | 容器必须已在运行，否则直接报错并提示先跑 `start_session.sh` |
| 行为 | `docker exec` 进容器 → source `/opt/ros/jazzy` 与工作空间 → `exec python3 ...` |
| 参数 | 原样透传，不解析、不改写 |

```bash
# 例子
bash tools/grasp_servo/run.sh servo_node.py -h
bash tools/grasp_servo/run.sh servo_node.py status
bash tools/grasp_servo/run.sh diagnostics/obj_base.py 470 380 0.36
```

### 3.1b `ros2.sh` — 宿主侧 ros2 命令包装

```bash
bash tools/grasp_servo/ros2.sh <ros2 子命令> [参数...]
```

| 项 | 说明 |
|---|---|
| 作用 | 进容器、source ROS、执行 `ros2 "$@"` |
| 环境变量 | `NAME`：容器名，默认 `rebot-arm-driver` |
| 用途 | 服务调用、action、`topic echo/list`、`tf2_echo` 等 |

```bash
bash tools/grasp_servo/ros2.sh topic list
bash tools/grasp_servo/ros2.sh service call /rebotarm/enable std_srvs/srv/Trigger '{}'
bash tools/grasp_servo/ros2.sh action send_goal /rebotarm/gripper/command \
  control_msgs/action/GripperCommand '{command: {position: -2.965, max_effort: 1.0}}'
```

### 3.2 `start_session.sh` — 一键启动

```bash
MODEL=dm bash tools/grasp_servo/start_session.sh
```

执行顺序：

1. 自动找串口 `/dev/ttyACM*` 与相机 `/dev/video*`（找不到就报错退出）；
2. 重建并启动容器 `rebot-arm-driver`（驱动 `driver.launch.py`，`joint_state_rate:=30`）；
3. 等 `/rebotarm/joint_states` 出现；
4. 调用 `/rebotarm/enable` 使能电机（**保持当前姿态，不归零**）；
5. 启动 MoveIt2（`hardware.launch.py`，无 RViz）；
6. 启动相机 + 抓取管线（fused 深度、`motion_backend:=moveit`）；
7. 启动 8080 web 与 `state_writer.py`；
8. 打印管线发布频率和后续命令提示。

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `IMAGE` | `rebotarm-ros2:jazzy-vision` | 容器镜像 |
| `NAME` | `rebot-arm-driver` | 容器名 |
| `ARM_DEV` | 自动 | 机械臂串口，如 `/dev/ttyACM1` |
| `CAM_DEV` | 自动 | 相机设备，如 `/dev/video1` |
| `SKIP_DRIVER` | `0` | 设为 `1` 时不动已有容器，只启动使能/MoveIt/管线/web |

```bash
# 驱动已经在跑，只补齐后面的服务
SKIP_DRIVER=1 MODEL=dm bash tools/grasp_servo/start_session.sh

# 指定设备
ARM_DEV=/dev/ttyACM0 CAM_DEV=/dev/video1 MODEL=dm bash tools/grasp_servo/start_session.sh
```

各服务日志（容器内）：

| 日志 | 内容 |
|---|---|
| `/tmp/moveit.log` | MoveIt2 / move_group |
| `/tmp/pipeline.log` | camera、bridge、executor |
| `/tmp/cam_web.log` | 8080 web |
| `/tmp/state_writer.log` | FK 状态写入 |

> 脚本只“使能并保持”，不会自动回零。运行前确认工作空间没有障碍物。

### 3.3 `stop_session.sh` — 安全收尾

```bash
bash tools/grasp_servo/stop_session.sh
```

执行顺序：

1. 杀掉管线 / 相机 / bridge / executor / web / state_writer；
2. 调 `/rebotarm/safe_home`（除非 `NO_HOME=1`）；
3. 调 `/rebotarm/disable` 失能；
4. 可选停止容器。

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `NAME` | `rebot-arm-driver` | 容器名 |
| `NO_HOME` | `0` | `1` = 不执行 safe_home，只停服务并失能 |
| `STOP_CONTAINER` | `0` | `1` = 最后 `docker stop` 容器 |

```bash
NO_HOME=1 bash tools/grasp_servo/stop_session.sh        # 只停服务+失能
STOP_CONTAINER=1 bash tools/grasp_servo/stop_session.sh # 连容器一起停
```

> `safe_home` 会让机械臂运动。若当前姿态被卡住/自碰撞，先看第 7 节，必要时用
> `recover.py` 或断电，不要硬执行。

### 3.4 `servo_node.py` — 主脚本

```text
python3 servo_node.py <mode> [args...]
```

| 模式 | 参数（默认值） | 是否运动 | 说明 |
|---|---|---|---|
| `status` | — | 否 | 打印 6 轴 `status_code`/力矩，最后一行 `safe: True/False` |
| `pick` | — | 否 | FastSAM 分割，打印 `OBJ/uv/z/area/bbox/BGR`，存图 |
| `trackobj` | `OBJ_ID [SEC=300]` | 否 | 分割后跟踪指定 `OBJ` 编号 |
| `approach_obj` | `OBJ_ID [STOP_M=0.10]` | 是 | 按 `OBJ` 编号沿“夹爪原点→物体”逼近 |
| `align_obj` | `OBJ_ID [STOP_M=0.05]` | 是 | 按 `OBJ` 编号对中工具轴 + 到 STOP_M |
| `trackonly` | `X Y W H [SEC=300]` | 否 | bbox 兜底：左右目独立 NanoTrack |
| `approach_dist` | `X Y W H [STOP_M=0.10]` | 是 | bbox 兜底：逼近到 STOP_M |
| `align_dist` | `X Y W H [STOP_M=0.05]` | 是 | bbox 兜底：对中 + 到 STOP_M |
| `grasp_now` | `[ADVANCE_M=0.065] [LIFT_M=0.05]` | 是 | 轴向进给 → 力控闭合 → 抬升 |
| `track` | `X Y W H [Z_DES=0.22]` | 是 | 旧版图像误差伺服（保留） |
| `approach` | `U V [Z_DES=0.22]` | 是 | 旧版像素质心伺服（保留） |
| `servo` | `U V [ZOFF=0.02]` | 是 | 旧版伺服并立即抓取（保留） |

所有会动的模式入口都会先调 `health()`：

- 6 轴状态必须齐全，`status_code ∈ {0,1}`；
- `|torque|`：joint1–3 上限 20，joint4–6 上限 5；
- 当前关节角必须在安全限位内；
- 目标点必须满足 `r = hypot(x,y) ∈ [0.10, 0.56] m`、`z ∈ [0.03, 0.60] m`。

任一不满足就打印 `MOTOR PROTECT` / `HIGH TORQUE` / `motor status incomplete` 并拒绝运动。

#### 3.4.1 `status`

```bash
bash tools/grasp_servo/run.sh servo_node.py status
```

```text
joint1 status=1 torque=0.00
...
joint6 status=1 torque=0.00
safe: True
```

`safe: False` 时先别动，按第 7 节查 `status_code`（12 = 过温锁存，需断电冷却）。

#### 3.4.2 `pick`

```bash
bash tools/grasp_servo/run.sh servo_node.py pick
```

```text
OBJ  0 uv=(0.412,0.603) z=0.365 area=4225 bbox=(364,294,64,64) BGR=(52,108,246)
saved /tmp/servo_pick.png
saved /workspace/out/servo_pick.png  (host: ~/project/rebot-stereo/out/servo_pick.png)
```

- 分割基于**冻结帧**，打印的 bbox 与保存的图严格对应；
- 图：容器 `/tmp/servo_pick.png`，宿主机 `out/servo_pick.png`；
- `BGR` 用来认物体（橙球 R 高 B 低，如 `(52,108,246)`）；
- 每次运行 `OBJ` 编号都会变，别跨次复用。

#### 3.4.3 `trackobj`（推荐）

```text
trackobj OBJ_ID [SECONDS]
```

```bash
bash tools/grasp_servo/run.sh servo_node.py trackobj 0 600
```

- 内部重新分割，按 `OBJ_ID` 取该对象的框，初始化左右目跟踪；
- 不需要任何像素坐标；
- 编号不存在时打印当前可用编号列表，重新 `pick` 即可；
- 右目框按 `z≈0.36` 的视差自动初始化；
- 发布 `/servo/track`、`/servo/track_r`，约 20 Hz；退出后 web 2 秒内清框。

```text
OBJ 0 -> bbox (364,294,64,64)
TRACK init L=(364,294,64,64) R=(272,294,64,64)
track L=(357,287,67,67) R=(267,287,68,67)
```

#### 3.4.4 bbox 兜底：`trackonly`

```bash
bash tools/grasp_servo/run.sh servo_node.py trackonly 364 294 64 64 600
```

- `X Y W H` = `pick` 目标那一行的 bbox（960×540，像素）；
- 只在 `trackobj` 编号不稳定时使用。

#### 3.4.5 `approach_obj`（推荐）

```bash
bash tools/grasp_servo/run.sh servo_node.py approach_obj 0 0.10
```

- 内部重新分割，按 `OBJ_ID` 取目标；
- 每步算 `Δ = P_obj - (P_gripper + axis·STOP_M)` 的轴向分量；
- 目标点 = 当前位姿 + Δ，交给 MoveIt2 规划执行（相对伺服，不做绝对 IK）；
- 单步最大 40 mm（远）/ 20 mm（近），深度取最近 3 帧中值；
- 到达 `STOP_M`（默认 0.10 m）打印 `REACHED ... STOP`；
- 结束后保持跟踪 90 秒。

bbox 兜底：`approach_dist X Y W H 0.10`。

#### 3.4.6 `align_obj`（推荐）

```bash
# 1) 先张爪，避免手指挡视野
bash tools/grasp_servo/ros2.sh action send_goal /rebotarm/gripper/command \
  control_msgs/action/GripperCommand \
  '{command: {position: -2.965, max_effort: 1.0}}'

# 2) 重新分割，确认近距离下目标的新 OBJ 编号
bash tools/grasp_servo/run.sh servo_node.py pick

# 3) 按编号对中到 5 cm（示例编号 3）
bash tools/grasp_servo/run.sh servo_node.py align_obj 3 0.05
```

- 先重新 `pick`，因为物体变近后编号可能变；
- 修正横向（落到工具轴）与轴向（到 `STOP_M`，默认 0.05 m）；
- 误差 < 8 mm 打印 `ALIGNED ...` 并停；
- 结束后保持跟踪 25 秒。

bbox 兜底：`align_dist X Y W H 0.05`。

#### 3.4.7 `grasp_now`

```bash
bash tools/grasp_servo/run.sh servo_node.py grasp_now 0.065 0.05
```

- 参数 1：沿工具轴前进距离，默认 0.065 m；
- 参数 2：抬升距离，默认 0.05 m；
- 闭合用 `max_effort=1.0`，按 `effort`/`stalled` 判断是否夹住；
- 适合 HGGD 不可信时的人工兜底。

#### 3.4.8 旧版模式（保留兼容）

| 模式 | 用法 | 说明 |
|---|---|---|
| `track` | `track 364 294 64 64 [0.22]` | 图像误差伺服到指定相机距离 |
| `approach` | `approach 470 380 [0.22]` | 按归一化像素质心伺服 |
| `servo` | `servo 0.5 0.5 [0.02]` | 伺服收敛后立即抓取 |

新流程优先用 `approach_dist` / `align_dist` / `grasp_now`；旧模式没有双 TRACK 一致性检查。

### 3.5 `cam_web.py` — 8080 多面板

```bash
# 容器内
python3 /workspace/tools/grasp_servo/cam_web.py
# 或在宿主机重启
docker exec -d rebot-arm-driver bash -lc \
 'source /opt/ros/jazzy/setup.bash; source /workspace/ros2_ws/install/setup.bash; \
  exec python3 /workspace/tools/grasp_servo/cam_web.py > /tmp/cam_web.log 2>&1'
```

- 端口固定 `8080`，面板显示分辨率 640×360（源图 960×540 等比缩放）；
- 六个面板：`left + TCP`、`right`、`FastSAM (left)`、`depth (fused)`、`depth (stereo-only)`、`HGGD`；
- 端点：`/` 页面、`/s/rgb`、`/s/right`、`/s/seg`、`/s/depth`、`/s/sdepth`、`/s/hggd`、`/detect`；
- 页面上的 **run HGGD detect** 按钮等价于调 `/rebot_stereo_grasp/detect`。

叠加图例：

| 颜色/标记 | 含义 |
|---|---|
| 黄色框 + `TRACK` | 左右目 NanoTrack 框（2 秒无消息自动消失） |
| 绿色线 + `grip` | 夹爪中轴线（工具轴） |
| 蓝色箭头 + `MOVE` | 伺服下一步运动方向（指向跟踪目标 3D 点） |
| 洋红 `TCP` 十字 | 当前末端投影 |
| 灰白网格 | `base_link` 网格（左右目都画） |

### 3.6 `joint_move.py` — 直接关节轨迹

```bash
bash tools/grasp_servo/run.sh joint_move.py J1 J2 J3 J4 J5 J6 [SECONDS]
```

- 走 `/rebotarm/follow_joint_trajectory`，单点轨迹，`SECONDS` 默认 6；
- **不经过 MoveIt、不做碰撞/限位检查**，只适合已知安全的姿态（如回零）；
- 输出 `accepted True/False`、`success <error_code> <msg>`。

```bash
# 回零（弧度）
bash tools/grasp_servo/run.sh joint_move.py 0 0 0 0 0 0 8
```

### 3.7 `moveit_joint.py` — MoveIt2 关节目标

```bash
bash tools/grasp_servo/run.sh moveit_joint.py J1 J2 J3 J4 J5 J6
```

- 先检查 6 轴电机状态，任一 `status_code ∉ {0,1}` → 退出码 `2`；
- 目标超出 `SAFE` 限位 → 退出码 `3`；
- MoveIt2 规划（关节容差 ±0.01 rad），逐点复检限位，违规 → 退出码 `4`；
- 规划成功后用 `/execute_trajectory` 执行；
- 用于回零点、回观察位、脱困后的定位。

```bash
# 观察位（腕部俯视桌面）
bash tools/grasp_servo/run.sh moveit_joint.py 0.849 -0.872 -1.097 1.175 0.718 0.947
# 零点
bash tools/grasp_servo/run.sh moveit_joint.py 0 0 0 0 0 0
```

输出示例：

```text
start [0.849, -0.872, ...] -> [0.0, 0.0, ...]
accepted True
plan code 1
traj points 82
exec accepted True
exec code 1
```

### 3.8 `recover.py` — 从折叠/自碰撞姿态脱困

```bash
bash tools/grasp_servo/run.sh recover.py
```

- 直接用 `FollowJointTrajectory` 分 3 段（每段 6 秒）回观察位；
- 用于 MoveIt 报 `CheckStartStateCollision` 无法规划时；
- 运行前检查电机保护，异常直接 `REFUSE`；
- 航点：先抬腕 → 再弯肘 → 最后恢复腕部。

### 3.9 `state_writer.py` — FK 状态输出

```bash
bash tools/grasp_servo/run.sh state_writer.py --model dm
```

- 订阅 `/rebotarm/joint_states`，用 Pinocchio 算 `end_link` FK；
- 以 20 Hz 原子写入 `/workspace/.handeye/state.json`（宿主机 `~/project/rebot-stereo/.handeye/state.json`）；
- 字段：`stamp`、`joints[6]`、`T`（3×4 行优先）；
- 供手眼标定工具读取当前位姿，不参与抓取控制。

### 3.10 `diagnostics/` — 诊断脚本

#### `moveit_probe.py`

```bash
bash tools/grasp_servo/run.sh diagnostics/moveit_probe.py
```

- 以**当前位姿**下发一个位置+姿态目标，`plan_only=True`，只规划不执行；
- 打印当前 `xyz`、规划 `code`、轨迹点数、起止关节角；
- 用来验证 MoveIt/TF 是否正常：`code 1` 且 `points > 0` 即正常。

#### `obj_base.py`

```bash
bash tools/grasp_servo/run.sh diagnostics/obj_base.py U V Z
```

- `U V`：像素质心（960×540），`Z`：深度（米）；
- 用固定内参（`fx=fy=554.769, cx=468.887, cy=282.520`）和手眼外参算物体在 `base_link` 的坐标；
- 打印 `EE`、`OBJ base`、水平半径 `r`；
- 仅用于人工核对，不进入主控制链路。

> 所有会动的脚本（`servo_node.py` 运动模式、`moveit_joint.py`、`joint_move.py`、
> `recover.py`、`stop_session.sh` 的 safe_home）都会改变机械臂姿态；执行前确认
> 工作空间清空、急停可用。

---

## 4. 安全机制（代码内）

| 机制 | 位置 | 行为 |
|---|---|---|
| 关节限位 | `servo_node.SAFE_LIMITS` + URDF | joint1 ±145°，joint2 −170…0°，joint3 −180…0°，joint4 −80…90°，joint5 ±90°，joint6 ±103° |
| 运动前健康检查 | `health()` | 保护码/高力矩/状态缺失 → 拒绝 |
| 轨迹检查 | `move_pose()` | 逐点检查限位；接近限位时先 plan-only 再执行 |
| STALL GUARD | `move_pose()` | 规划终点把关节推向限位 <0.025 rad → 拒绝 |
| 可达范围 | `approach_dist/align_dist` | `r=0.10–0.56 m`、`z=0.03–0.60 m` |
| 连续失败 | 伺服循环 | 连续 3–6 次规划失败即停 |
| 过温锁存 | 驱动硬件 | status 12 需断电冷却 |

MoveIt2 侧：

- 规划组 `arm`，末端 `end_link`/`gripper_tcp`；
- SRDF 已加入 `link2-link4`、`link2-link5` 的 `disable_collisions`（否则折叠位姿无法规划）；
- URDF 关节限位已按上表收紧。

---

## 5. 标定参数

### 5.1 内参（运行管线，校正后 960×540）

```text
fx = 554.7688   fy = 554.7688
cx = 468.8874   cy = 282.5205
D  = [0,0,0,0,0]
基线 = 59.963 mm（P2.Tx = -fx·B）
```

原始 640×480 出厂内参：

```text
左 K = [341.6967, 0, 307.3921; 0, 342.5932, 262.5766; 0,0,1]
右 K = [342.5337, 0, 303.9781; 0, 343.1092, 259.7712; 0,0,1]
左 D = [0.075651, -0.102345, 0.000649, 0.000123, 0.036982]
右 D = [0.077178, -0.136265, 0.000223, 0.000531, 0.100318]
```

`CALIB_V_OFFSET_640=72.7` 用于修正 1920×1080 相对 640×480 的纵向裁切偏移。

### 5.2 外参（eye-in-hand）

```text
end_link → camera_optical
t   = (-0.098817, 0.036413, 0.099021) m
rpy = (-125.860°, -1.732°, -89.413°)

R = [ 0.010244  -0.585520   0.810593 ]
    [-0.999491  -0.030496  -0.009398 ]
    [ 0.030223  -0.810084  -0.585534 ]
```

文件：`calibration/results/t_end_cam.yaml`

> 注意：手眼标定使用的是自标定内参（fx≈999@1920），运行时投影用 P1（fx≈554.77@960），
> 相差约 11%。若发现抓取点系统性偏移，应按运行时 P1 重解手眼。

---

## 6. 已知问题 / TODO

1. **HGGD 宽度偏小**（橙球 42 mm，HGGD 给 19–31 mm）。
   - 执行器开爪宽度 = `width + gripper_open_margin(0.02)`，会小于物体；
   - 建议 `gripper_open_margin:=0.035`，或宽度取 `max(HGGD, 几何)`。
2. **REFINE 修正被拒**：预抓取处重检测的位姿跳变 50–80 mm，超过限制（xy 15 mm / z 12 mm）被丢弃。
   - 可放宽 `refine_max_xy/refine_max_z`，或直接用 refined 位姿。
3. **`attach_object()` 报 “MoveIt rejected attaching the target”**：
   同一 diff scene 里 attach 又 remove 同一 id；应拆成两次 apply。
4. **右目 TRACK 无极线约束**：近距离 `dy` 会漂（>100 px）。
   - 建议右目只在 `v≈左目 v ±15 px` 带内匹配；不一致时用视差重建并标记深度不可信。
5. **双目在光滑/低纹理物体上空洞多**：必须用 fused 深度；纯双目 `valid≈30%`。
6. 手眼内参与运行内参不一致（见 5.2 注）。

---

## 7. 故障排查

| 现象 | 检查 |
|---|---|
| `motors not healthy` | 逐轴 `status_code`；12 = 过温，断电冷却 |
| 关节不动但命令成功 | 电机保护/失能；`/rebotarm/enable`；检查 `torque` |
| TF 与 FK 不一致 | 驱动 `joint_states` QoS 是否为 RELIABLE；重启 driver + MoveIt |
| 串口打不开 | `/dev/ttyACM*` 编号变了；按 1.1 重建容器 |
| 深度 `valid≈30%` | 未开 mono；用 `camera_use_mono:=true` + `depth_topic:=/stereo/depth` |
| HGGD `no_depth` 很大 | 同上；或物体太近 <150 mm |
| 规划失败 `CheckStartStateCollision` | 起始姿态自碰撞；用 `moveit_joint.py` 先回观察位/零点 |
| Web 无画面 | `cam_web.py` 是否在跑；8080 是否被占 |
| TRACK 框套在纸/笔/背景上 | `OBJ` 选错了：重新 `pick`，用目标那一行的编号，或 `trackobj <OBJ_ID>` |
| TRACK 框不动了 | 跟踪进程已退出；`cam_web` 会在 2 秒后自动清掉旧框 |
| `pick` 找不到 `servo_pick.png` | 图在容器内 `/tmp`；看宿主机 `out/servo_pick.png` |
| 抓取 MISS（空夹） | 开爪宽度 < 物体；HGGD 宽度偏小；位姿偏差 |

---

## 8. 一次完整会话（可直接复制）

在宿主机执行，工作目录必须是 `~/project/rebot-stereo`：

```bash
cd ~/project/rebot-stereo
```

```bash
# 0) 一键启动（容器 + 使能 + MoveIt + 相机 + web）
MODEL=dm bash tools/grasp_servo/start_session.sh

# 如果容器和驱动已经在跑，用这个只补后面的服务
# SKIP_DRIVER=1 MODEL=dm bash tools/grasp_servo/start_session.sh

# 1) 状态检查：要看到 6 行 status=1 和 safe: True
bash tools/grasp_servo/run.sh servo_node.py status

# 2) 抬到观察位：成功打印 exec code 1
bash tools/grasp_servo/run.sh moveit_joint.py \
  0.849 -0.872 -1.097 1.175 0.718 0.947

# 3) 分割：看图 out/servo_pick.png，记下目标那一行的 OBJ 编号
bash tools/grasp_servo/run.sh servo_node.py pick

# 4) 跟踪（把 0 换成目标 OBJ 编号）
bash tools/grasp_servo/run.sh servo_node.py trackobj 0 600

# 5) 逼近到 10 cm（同一个 OBJ 编号）
bash tools/grasp_servo/run.sh servo_node.py approach_obj 0 0.10

# 6) 张爪 + 重新 pick + 按新编号对中到 5 cm
bash tools/grasp_servo/ros2.sh action send_goal /rebotarm/gripper/command \
  control_msgs/action/GripperCommand \
  '{command: {position: -2.965, max_effort: 1.0}}'
bash tools/grasp_servo/run.sh servo_node.py pick
bash tools/grasp_servo/run.sh servo_node.py align_obj 3 0.05

# 7) HGGD 检测 + 执行
bash tools/grasp_servo/ros2.sh service call /rebot_stereo_grasp/detect \
  std_srvs/srv/Trigger '{}'
bash tools/grasp_servo/ros2.sh service call /rebot_stereo_grasp/execute \
  std_srvs/srv/Trigger '{}'

# 8) 判定是否夹住
bash tools/grasp_servo/ros2.sh topic echo /rebot_stereo_grasp/debug --once

# 9) 收尾
bash tools/grasp_servo/stop_session.sh
```

> 第 4/5/6 步里的 `0`、`3` 是**示例编号**，每次都要换成当时 `pick` 打印的
> 目标 `OBJ` 编号。物体变近后编号可能变，所以 Step 6 要重新 `pick` 一次。
> 全程不需要测量或填写任何像素坐标。

对应的手动收尾命令（不想用脚本时）：

```bash
bash tools/grasp_servo/ros2.sh service call /rebotarm/safe_home std_srvs/srv/Trigger '{}'
bash tools/grasp_servo/ros2.sh service call /rebotarm/disable   std_srvs/srv/Trigger '{}'
```