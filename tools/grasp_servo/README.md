# grasp_servo

机械臂视觉抓取链路的现场脚本（在 `rebot-arm-driver` 容器内运行）。
完整说明见 [`docs/grasp_servo_pipeline.md`](../../docs/grasp_servo_pipeline.md)。

## 脚本

| 文件 | 用途 |
|---|---|
| `servo_node.py` | FastSAM / 双 TRACK / MoveIt2 逼近 / 对中 / 抓取主脚本 |
| `cam_web.py` | 8080 六面板 web（rgb、right、seg、depth、sdepth、hggd） |
| `joint_move.py` | 关节空间轨迹（FollowJointTrajectory） |
| `moveit_joint.py` | MoveIt2 关节目标（限位校验 + 执行） |
| `recover.py` | 折叠/失能姿态分步回观察位 |
| `state_writer.py` | FK 状态写入 `.handeye/state.json` |
| `run.sh` | 在容器内执行任意脚本（自动 source ROS） |
| `ros2.sh` | 在容器内执行 ros2 命令（自动 source ROS） |
| `start_session.sh` | 一键：容器→使能→MoveIt→fused 管线→web |
| `stop_session.sh` | 安全收尾：停管线→safe_home→disable |
| `scan_motors.sh` | 停驱动→扫描电机 ID→重启（扫描需独占串口） |
| `diagnostics/moveit_probe.py` | 只规划不执行，验证 MoveIt/TF |
| `diagnostics/obj_base.py` | uv+深度 → 物体 base 坐标 |

## 一键启停

```bash
# 启动（自动找 /dev/ttyACM* 与 /dev/video*）
bash tools/grasp_servo/start_session.sh

# 收尾（停管线、safe_home、disable）
bash tools/grasp_servo/stop_session.sh
```

## 快速用法

全程只用 **OBJ 编号**，不需要测量像素 bbox：

```bash
# 宿主机直接调用（自动进容器并 source）
bash tools/grasp_servo/run.sh servo_node.py status
bash tools/grasp_servo/run.sh moveit_joint.py 0.849 -0.872 -1.097 1.175 0.718 0.947   # 抬到观察位
bash tools/grasp_servo/run.sh servo_node.py pick        # 看 out/servo_pick.png，记下目标 OBJ 编号
bash tools/grasp_servo/run.sh servo_node.py trackobj    0 600
bash tools/grasp_servo/run.sh servo_node.py approach_obj 0 0.10
bash tools/grasp_servo/run.sh servo_node.py pick        # 变近后重新确认编号
bash tools/grasp_servo/run.sh servo_node.py align_obj   3 0.05
```

### 为什么用 OBJ 编号

```text
trackobj     OBJ_ID [SECONDS]      只跟踪
approach_obj OBJ_ID [STOP_M]       逼近到 STOP_M
align_obj    OBJ_ID [STOP_M]       对中并到 STOP_M
```

脚本自己分割、自己取目标框。编号取 `pick` 输出里目标那一行，例如：

```text
OBJ  0 uv=(0.412,0.603) z=0.365 area=4225 bbox=(364,294,64,64) BGR=(52,108,246)
     ↑ 用这个编号
```

`bbox` 只是 `pick` 打印的调试信息，**不用抄、不用量**。
只有编号在两次分割间不稳定时，才用 bbox 兜底版本：
`trackonly` / `approach_dist` / `align_dist`。

等价的手动方式（容器内）：

```bash
# 容器内先 source
source /opt/ros/jazzy/setup.bash
source /workspace/ros2_ws/install/setup.bash

python3 /workspace/tools/grasp_servo/servo_node.py status
python3 /workspace/tools/grasp_servo/servo_node.py pick
python3 /workspace/tools/grasp_servo/servo_node.py trackobj 0 600
python3 /workspace/tools/grasp_servo/servo_node.py approach_obj 0 0.10
python3 /workspace/tools/grasp_servo/servo_node.py align_obj 3 0.05
python3 /workspace/tools/grasp_servo/servo_node.py grasp_now 0.068 0.05
```

`servo_node.py -h` 可打印全部模式。

## 其余脚本

```bash
# 关节目标（MoveIt2，带限位/电机检查）
bash tools/grasp_servo/run.sh moveit_joint.py 0.849 -0.872 -1.097 1.175 0.718 0.947  # 观察位
bash tools/grasp_servo/run.sh moveit_joint.py 0 0 0 0 0 0                               # 零点

# 直接关节轨迹（不走 MoveIt，不做碰撞检查）
bash tools/grasp_servo/run.sh joint_move.py 0 0 0 0 0 0 8

# 折叠/自碰撞姿态脱困，分 3 段回观察位
bash tools/grasp_servo/run.sh recover.py

# FK 状态写入 .handeye/state.json（手眼标定用）
bash tools/grasp_servo/run.sh state_writer.py

# ros2 命令（服务 / action / topic）
bash tools/grasp_servo/ros2.sh service call /rebot_stereo_grasp/detect std_srvs/srv/Trigger '{}'
bash tools/grasp_servo/ros2.sh action send_goal /rebotarm/gripper/command \
  control_msgs/action/GripperCommand '{command: {position: -2.965, max_effort: 1.0}}'

# 诊断
bash tools/grasp_servo/run.sh diagnostics/moveit_probe.py      # 只规划不执行
bash tools/grasp_servo/run.sh diagnostics/obj_base.py 470 380 0.36

# web 面板（容器内重启）
docker exec -d rebot-arm-driver bash -lc \
 'source /opt/ros/jazzy/setup.bash; source /workspace/ros2_ws/install/setup.bash; \
  exec python3 /workspace/tools/grasp_servo/cam_web.py > /tmp/cam_web.log 2>&1'

# 扫描电机 ID（会先停驱动，扫完自动重启）
bash tools/grasp_servo/scan_motors.sh

# 安全收尾
bash tools/grasp_servo/stop_session.sh
NO_HOME=1 bash tools/grasp_servo/stop_session.sh
STOP_CONTAINER=1 bash tools/grasp_servo/stop_session.sh
```

完整参数、输出和退出码见
[`docs/grasp_servo_pipeline.md`](../../docs/grasp_servo_pipeline.md) 第 3 节。

## 注意

- 所有会动的模式启动前都会检查 6 轴 `status_code`/力矩/限位，异常时拒绝运动。
- 电机 `status_code=12` 是过温锁存，必须断电冷却。
- 断电重启后串口可能在 `/dev/ttyACM0`、`/dev/ttyACM1` 之间跳变，需要重建容器。
- HGGD 需要 fused 深度：`camera_use_mono:=true`、`depth_topic:=/stereo/depth`。