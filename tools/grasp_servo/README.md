# grasp_servo

机械臂视觉抓取链路的现场脚本（在 `rebot-arm-driver` 容器内运行）。真机流程和 MuJoCo 各有独立入口。
完整说明见 [`docs/grasp_servo_pipeline.md`](../../docs/grasp_servo_pipeline.md)。

## 脚本

| 文件 | 用途 |
|---|---|
| `servo_node.py` | FastSAM / 双 TRACK / MoveIt2 逼近 / 对中 / 抓取主脚本 |
| `visual_approach.py` | 真机与仿真共用的双目 NanoTrack 逼近和对中循环 |
| `mujoco_approach.py` | ROS 2 + MuJoCo 腕部双目仿真与真值记录 |
| `hardware_pick.py` | 真机目标选定、NanoTrack 逼近、HGGD、末端闭环与执行 |
| `cam_web.py --hardware` | 真机六面板只读网页，包含双目跟踪和实际逼近方向 |
| `joint_move.py` | 关节空间轨迹（FollowJointTrajectory） |
| `moveit_joint.py` | MoveIt2 关节目标（限位校验 + 执行） |
| `recover.py` | 折叠/失能姿态分步回观察位 |
| `state_writer.py` | FK 状态写入 `.handeye/state.json` |
| `run.sh` | 在容器内执行任意脚本（自动 source ROS） |
| `ros2.sh` | 在容器内执行 ros2 命令（自动 source ROS） |
| `start_session.sh` | 默认启动 RS 驱动、MoveIt 和 FK，`MODEL=dm` 启动原视觉抓取链路 |
| `stop_session.sh` | 安全收尾：停管线→safe_home→disable |
| `scan_motors.sh` | 停驱动→扫描电机 ID→重启（扫描需独占串口） |
| `diagnostics/moveit_probe.py` | 只规划不执行，验证 MoveIt/TF |
| `diagnostics/obj_base.py` | uv+深度 → 物体 base 坐标 |

## B601-RS 真机模型

```bash
ARM_DEV=can0 bash tools/grasp_servo/start_session.sh
```

默认通过 SocketCAN 连接，驱动和 MoveIt 均加载上游 B601-RS URDF。MoveIt 同时使用 RS 的 SRDF 和关节限位。FK 输出以 `gripper_end` 为末端帧。驱动启动会使能机械臂。

RS 会话只启动驱动、MoveIt 和 FK。下文的视觉抓取流程使用 DM 的 `end_link`、手眼外参、限位和夹爪参数。RS 视觉抓取需要针对新末端重新标定并适配这些参数。

## B601-DM 真机视觉闭环

真机使用 `hardware_pick.py` 执行，`cam_web.py --hardware` 仅观察。真机相机和执行画面使用 `/rebot_hardware/stereo/*` 和 `/rebot_hardware/servo/*`，与 MuJoCo 的主题分开。真机 ROS 域也应与仿真域分开，避免 MoveIt 收到仿真的关节状态。

在驱动容器对应的工作空间内重新构建 `rebot_stereo_grasp` 后，从仓库根目录运行：

```bash
# DM 真机模式，启动驱动、MoveIt2、腕部相机和只读网页
MODEL=dm bash tools/grasp_servo/start_session.sh

# 可单独启动观察窗口服务，端口应与已有服务错开
bash tools/grasp_servo/run.sh cam_web.py --hardware --port 8081

# 只观察和分割，或者按像素框预览所选物体的 HGGD 结果
bash tools/grasp_servo/run.sh hardware_pick.py
bash tools/grasp_servo/run.sh hardware_pick.py --bbox X Y W H
```

默认网页地址为 `http://<host-ip>:8080/`。点击「框选左目目标」并拖框，页面会给出左目原图坐标的 `--bbox` 参数。左、右目分别显示 NanoTrack 框，蓝色箭头是当前脚本**实际下发**的运动方向，另有 FastSAM、双目深度、融合深度和 HGGD 面板。框选只生成参数，网页没有执行入口。

### 使用腕部双目执行抓取

真机闭环使用夹爪上同一台双目相机。确保腕部双目内参与 `end_link` 到相机光学坐标系的手眼外参已标定。只在加 `--execute` 时执行动作。

```bash
bash tools/grasp_servo/run.sh hardware_pick.py --bbox X Y W H --execute
```

脚本匹配 FastSAM 的目标实例，左右 NanoTrack 依次逼近 100 mm、对中到 50 mm。HGGD 在冻结的目标掩码内生成抓取候选。腕部闭环同时记录同一掩码内带可靠双目深度的特征点，并在预抓取位和闭爪前重新匹配这些点。用手眼外参把目标相对位移换算为末端平移修正；姿态参考仍来自机械臂 TF。视觉残差在 4 mm 内才继续，单步修正限 12 mm、累计限 40 mm。目标缺少纹理、特征被夹指遮住或超出双目近距量程，无法获得可靠复测时，脚本停止。抓取结束通过夹爪反馈确认夹持。 真机双目光学深度下限为 **177 mm**，从左目光心沿光轴计算。它与夹爪参考点到目标的 100 mm、50 mm 停距采用不同的参考点。相机发布、NanoTrack 视差估深和末端复测都排除超近观测；闭爪前没有量程内的新测量时停止动作。

`SERVO_MODE=legacy` 可启动旧的检测服务和执行器，原有 `servo_node.py` 分步命令仍可使用。MuJoCo 使用下文独立命令和 ROS 域。

## ROS 2 + MuJoCo 仿真

仿真从本仓库锁定的 SDK 子模块直接加载 [B601-DM URDF](../../ros2_ws/third_party/reBotArm_control_py/urdf/DM/urdf/ReBot_Arm_DM.urdf) 和配套网格，按照真机脚本的 `end_link`、35.6 mm 指尖偏移、腕部手眼外参和 59.96 mm 双目基线布置相机。MuJoCo 渲染的左右图、SGBM 深度、内参和末端 TF 通过 ROS 2 传给同一套逼近及对中循环。每次关节更新使用 MuJoCo 的雅可比做运动学 IK。工作台有木纹、地面有地砖纹理，目标球有双色表面。暖色主光投射阴影，冷色补光保留背光细节。本实验覆盖视觉闭环，MoveIt2 规划、碰撞和接触动力学验证仍需完整执行栈。

在仓库根目录安装环境。主机已有 ROS 2 Lyrical，虚拟环境沿用同版本系统 Python 和 OpenCV。NanoTrack 权重来自 OpenCV 文档指向的 [SiamTrackers NanoTrackV2](https://github.com/HonglinChu/SiamTrackers/tree/master/NanoTrack/models/nanotrackv2)。

```bash
git submodule update --init ros2_ws/third_party/reBotArm_control_py
source /opt/ros/lyrical/setup.bash
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install 'mujoco==3.17.0'
mkdir -p yolo/nanotrack
nano_source=https://raw.githubusercontent.com/HonglinChu/SiamTrackers/master/NanoTrack/models/nanotrackv2
curl -fL "$nano_source/nanotrack_backbone_sim.onnx" -o yolo/nanotrack/bb.onnx
curl -fL "$nano_source/nanotrack_head_sim.onnx" -o yolo/nanotrack/head.onnx
```

仿真默认使用项目内的 URDF 路径，也可用 `--urdf` 指定路径。两种模式都从渲染图中获取左目初始框。`image` 在每段开始时按同样的颜色阈值获取右目初始框，`nominal` 使用真机原逻辑按 36 cm 和 20 cm 深度推算右框。框初始化后，每步都由左右两个 NanoTrack 独立更新。

```bash
source /opt/ros/lyrical/setup.bash
export ROS_DOMAIN_ID=73 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST

.venv/bin/python tools/grasp_servo/mujoco_approach.py
.venv/bin/python tools/grasp_servo/mujoco_approach.py \
  --right-init nominal --output out/mujoco_b601_dm_nominal
```

在图形桌面上运行时加 `--gui` 启动六格感知监视窗。监视窗分别显示 FastSAM、HGGD、左右目 NanoTrack、MuJoCo 真值深度和 SGBM 双目深度。运行结束后按 `R` 回放，按 `Q` 或 `Esc` 关闭。三维场景可用下文的 MuJoCo 原生窗口查看。 两幅深度预览共用左目有效搜索区，裁掉左侧 160 列并保留原始比例。ROS 深度话题及视觉计算仍使用完整帧。

默认输出到 `out/mujoco_b601_dm/`，包含初始左图、结束时的双目跟踪框、场景总览和逐步真值 CSV。用仓库锁定的 URDF 从距球心约 276 mm 开始，两种初始化均通过仿真设定的 25 mm 真值容差。

| 右目初始化 | 逼近结束真值距离（目标 100 mm） | 对中结束真值轴向距离（目标 50 mm） | 对中结束真值横向偏移 |
|---|---:|---:|---:|
| 图像 | 84.5 mm | 53.5 mm | 5.7 mm |
| 固定深度 | 85.1 mm | 62.4 mm | 8.7 mm |

## 完整抓取与 MuJoCo 三维查看器

完整模式使用 [rebot-mujoco 分支](https://gitea.nstar.ltd/Antonio/rebot/src/branch/rebot-mujoco) 的三维状态镜像方式和 MoveIt2 配置。仿真从观察关节位开始，执行 FastSAM 选目标、双目 NanoTrack 逼近和对中、FastSAM 复测、HGGD 候选检测、张爪、预抓取、接近、闭爪、抬升和验证。对于仿真球体，融合深度和球半径用于估计球心，HGGD 排序用于选择夹爪闭合方向，最终位姿受桌面侧夹姿态约束。MuJoCo 检测到连续双侧指垫接触后启用夹持约束，验证抬升高度及物体相对夹爪的位移。手臂使用运动学驱动，桌面与非目标物体同步到 MoveIt2 规划场景。MuJoCo 在执行前采样检查轨迹，并在执行中检查接触，包括夹爪、相机外壳和目标物体。

在同一个图形桌面的三个终端中使用相同的 ROS 域。完整模式需要 NanoTrack 权重、ONNX Runtime、Depth Anything V2、FastSAM 和 HGGD 权重。

```bash
git clone --depth 1 --branch rebot-mujoco git@gitea.nstar.ltd:Antonio/rebot.git .venv/rebot-mujoco
.venv/bin/python -m pip install onnxruntime
bash scripts/download_models.sh
bash tools/hggd/setup.sh
.venv/bin/python tools/grasp_servo/mujoco_moveit_config.py .venv/rebot-mujoco out/full_pick/moveit.yaml

# 每个终端都先执行这两行
source /opt/ros/lyrical/setup.bash
export ROS_DOMAIN_ID=78 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST

# 终端 1，MoveIt2 规划
ros2 run moveit_ros_move_group move_group --ros-args --params-file out/full_pick/moveit.yaml

# 终端 2，六格监视窗及完整抓取
.venv/bin/python tools/grasp_servo/mujoco_approach.py --full-pick --moveit --gui --output out/full_pick

# 终端 3，等终端 2 写出 scene.mjb 后打开原生三维窗口
.venv/bin/python tools/grasp_servo/mujoco_viewer.py out/full_pick/scene.mjb
```

原生窗口从 ROS 2 的 `/mujoco/state` 读取仿真状态。鼠标左键拖动旋转视角，右键拖动平移，滚轮缩放。监视窗按 `R` 时，三维窗口同步回放对应状态。

### 随机多面体桌面

沿用上述 ROS 2 域和 MoveIt2 服务。固定随机种子可复现四个物体的位置、朝向及三棱柱、五棱柱和六棱柱的摆放顺序。默认框选橙色方块，用 FastSAM 分割并启动双目 NanoTrack。末端以分割掩膜内的腕部双目点云估计顶面与夹持中心，用 HGGD 排列夹持方向，再通过双侧指垫接触和抬升验证抓取。

```bash
.venv/bin/python tools/grasp_servo/mujoco_approach.py --full-pick --moveit --gui \
  --polyhedra-seed 68265 --min-depth-mm 177 --output out/mujoco_polyhedra/demo

.venv/bin/python tools/grasp_servo/mujoco_viewer.py \
  out/mujoco_polyhedra/demo/scene.mjb --focus-bench
```

`--min-depth-mm` 按左目光轴过滤计算深度，MuJoCo 真值深度可在监视窗对比。`workbench.json` 记录目标及各物体起止位置，`terminal_metrics.json` 记录接触、抬升、夹持漂移和最近一次被 MuJoCo 拦截的碰撞。候选姿态受阻时尝试其它夹持方向，找不到可执行姿态时停止抓取。

加入 `--sort-color --terminal-slowdown 4` 可在带取料台和分拣台的场景中做一次分拣。程序从 FastSAM 掩膜内的 RGB 判断颜色，抬升后搬运至对应台面，释放并撤离，再验证物体落在目标区域内且接触台面。GUI 从 50 mm 对中开始按设定倍率放慢三维动作，按 `R` 可回放中间状态。

三维窗口同时显示 Seeed 官方 Gemini 2 相机外壳、镜头和 D435/Gemini 2 安装支架。安装变换来自随仓库保存的装配 URDF，装配根 `gripper_end` 对齐本项目的 `end_link`。在原生窗口的相机列表可选择 `gemini2_cad_left` 和 `gemini2_cad_right` 查看 CAD 名义视角，启动查看器时加 `--focus-wrist` 可近距离跟随腕部。抓取使用项目手眼标定的 `left` / `right`，外壳和支架网格参与场景碰撞检测。

手动模式在终端 2 的命令后加 `--select-target`。在左目图上拖出矩形，按 Enter 确认。FastSAM 用矩形匹配目标掩码，掩码框用于左目跟踪初始化，掩码框内的双目视差用于定位右目初始框。只有选出掩码、双目测量有效时才开始逼近。可用 `--target-box X Y W H` 直接提供 640×360 左目图的像素坐标，复现同一选目标流程。当前末端夹取使用仿真球体的几何约束。

仿真深度默认保留原 SGBM 左目匹配参数，再做左右一致性检查。它从当前姿态渲染左右目的 URDF 夹爪掩码，排除夹爪与轮廓附近的像素。监视窗用灰色标记排除像素。单目先验补洞也遵循这个掩码。完整流程在约 100 mm 处缓存张爪观察位的目标掩码、深度和末端位姿。50 mm 处仅在目标掩码深度覆盖达到 25% 且中心至少有 20 个双目点时更新测量。在静止目标的仿真中，近距测量不足就使用缓存，无可靠测量就停止抓取。

`depth_metrics.json` 用每一帧相同的 MuJoCo 真值比较原始 SGBM 和过滤结果，包括目标有效率、误差超过 10 mm 的目标像素比例，以及超近区域被误报有效的比例。用 `--baseline-depth` 可单独运行原始深度策略。

## 末端定位误差仿真

`--ik-bias-mm X Y Z` 在终端预抓取、进给和抬升的仿真执行层注入基座坐标系下固定的平移误差，每轴可设为 ±20 mm。感知和 NanoTrack 的逼近阶段继续使用原流程。根据受偏差影响的末端目标求出实际执行关节位置，MoveIt2 规划仍使用指令目标。

```bash
.venv/bin/python tools/grasp_servo/mujoco_approach.py --full-pick \
  --ik-bias-mm 20 -20 20 --output out/ik_open

.venv/bin/python tools/grasp_servo/mujoco_approach.py --full-pick \
  --ik-bias-mm 20 -20 20 --visual-refine --output out/ik_refined
```

视觉修正使用标定后的外部双目相机观察夹爪上的三个色标，从 RGB 图三角化末端平移。每轮最多修正 20 mm，累计上限 40 mm，视觉残差在 3 mm 以内才继续进给。标记无法确认或修正不可达时结束该次抓取。MuJoCo 真值用于注入和评估，修正量来自外部相机测量。输出 `terminal_metrics.json` 记录视觉残差、实际进给终点误差和抬升结果。此实验验证静态平移偏差，姿态误差、随负载变化的挠曲和视野外的遮挡仍需要真机数据验证。

## 一键启停

```bash
# 启动（自动找 /dev/ttyACM* 与 /dev/video*）
MODEL=dm bash tools/grasp_servo/start_session.sh

# 收尾（停管线、safe_home、disable）
bash tools/grasp_servo/stop_session.sh
```

## 旧版分步用法

下列命令配合 `SERVO_MODE=legacy` 启动的会话使用。全程只用 **OBJ 编号**，不需要测量像素 bbox：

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
bash tools/grasp_servo/run.sh state_writer.py --model dm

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
