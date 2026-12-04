# 从双目到抓取位姿：当前链路与优化说明

> 目标平台：Seeed reBot Arm B601-DM（夹爪 0–90 mm，工作范围约 0.15–1.0 m）
> 相机：腕部 eye-in-hand 被动双目，基线 59.96 mm，左目为测量基准
> 计算：Ryzen 7 8845HS（当前）/ RK3588 6 TOPS（目标）
> 更新日期：2026-12-02

## 0. 结论

当前仓库打通的是：

```text
被动双目 → 连续深度 → 类无关分割 → 每个物体的 6-DoF 抓取位姿（左相机坐标系）
```

**感知段已打通，真机执行段已接上第一版。** 仓库内有 HGGD → `base_link` 位姿桥
（`ros2_ws/src/rebot_stereo_grasp`）和执行节点 `grasp_executor`，通过官方
`reBotArmController_ROS2` 的 `/rebotarm/move_to_pose` 与 `/rebotarm/gripper/command`
驱动机械臂和夹爪。手眼标定、碰撞检测、夹爪宽度标定仍未完成，见第 5 节。

本文说明：

1. 目前已做的优化；
2. 从双目到抓取位姿的完整算法链路；
3. 抓取字段和坐标约定；
4. “抓取位姿 → 机械臂执行”还缺什么；
5. 当前性能与瓶颈。

---

## 1. 已做的优化

### 1.1 近距离深度：消除视差饱和

| 优化 | 做法 | 效果 |
|---|---|---|
| 扩大视差搜索范围 | `--stereo-min-depth 150`，按最近工作距离反算 `numDisparities` | 960 px 下 192 → **240**，0.19 m 不再顶到上限 |
| 单目→视差拟合限定工作区 | 只用 `z=0.15–1.0 m` 且落在 ROI 内的双目点 | 远背景不再主导拟合 |
| 近处加权 | 权重随距离从 1.0 线性降到 0.1 | 桌面物体决定尺度，而不是远处墙面 |
| 单调拟合 | 按 mono 值分 32 个 bin，加权中位数，再用 PAVA 强制单调 | 能表达近/远非线性，近处不会被压出界 |
| refined 深度 | `d_refined = d_mono + smooth(d_stereo - d_mono)` | 保留单目连续轮廓，同时拉回双目绝对尺度 |
| 快速残差平滑 | 归一化 boxFilter + Gaussian，残差裁剪 ±16 px | 比 `cv2.inpaint` 快几十倍，空洞不撕裂 |

0.19 m 桌面帧实测：

```text
裸 SGBM 有效深度     ~9.6%
refined 有效深度     100%
refined 中位深度     177 mm（饱和） → 212 mm
饱和比例             44% → 0%
```

### 1.2 目标选择：从“YOLO 认类”改为“类无关分割”

| 优化 | 做法 |
|---|---|
| 分割模型 | FastSAM `segment everything`，只输出 mask，不输出类别 |
| 工作区过滤 | 只保留与桌面 ROI 重叠超过一半的 mask |
| 面积过滤 | 小于 ROI 的 0.2% 丢掉；大于 55% 丢掉；大于 40% 的桌面/背景优先丢掉 |
| 碎片合并 | 并查集：包含率 > 0.60 或 IoU > 0.35 合并为同一物体 |
| 逐物体路由 | 每个物体用自己的 bbox ROI + mask 单独跑一次 HGGD |
| 人/手臂抑制 | YOLO11n-seg 只生成 person mask，**不参与物体分类** |
| 细长突出物 | 开运算 15 px；最大内切圆直径 < 12 mm 且贴着更大物体的段跳过 |

因此系统可以抓从未见过的收纳袋、饼干袋、黑盒、发射器，不依赖 COCO 类别。

### 1.3 抓取解码：HGGD 在 CPU 上完整跑通

- 重写官方 host 侧逻辑，去掉 `pytorch3d` 和 CUDA-only 的 `cupoch`：
  - 2D 热力图 top-k + NMS；
  - ball query 区域聚合；
  - PointNet + LocalNet 6D 解码；
  - 3D 非极大值抑制（2 cm 邻域）。
- 修正 `_rotation_from_2d()`：开合/上抬方向的 3D 向量应为 `[x, y, 0]`，
  而不是 `[x, y, 1]`；后者会让夹爪坐标轴拧出图像平面。
- 过滤链：
  - 深度 `0.15–1.0 m`；
  - 夹爪宽度 `10–90 mm`；
  - `|gamma| ≤ 60°`；
  - 邻域有效点 ≥ 32；
  - 2 cm NMS。

发射器帧示例：

```text
2D 候选 28 个
6D 只剩 3 个
其中 73 个候选被 |gamma| > 60° 拒绝
```

### 1.4 2.5D 几何兜底：HGGD 失败时仍能抓盒体

HGGD 对薄天线打分很高，但盒体本身的 2D 候选会被 6D 角度过滤掉。
新增的兜底流程：

```text
物体 body mask
  → 反投影到相机 XY 平面
  → cv2.minAreaRect 最小外接矩形
  → 短边 = 夹爪闭合方向
  → 接近方向 = 相机 +Z（俯抓）
  → 抓取宽度 = 短边
```

两个关键修正：

1. `width` 改为**接触宽度**，不再加 `×1.06 + 4 mm` 的预张开量；
2. 增加 `--width-bias` 补偿 mask 边界外扩。

发射器盒体实测：

| 项目 | 卷尺 | 系统 | 误差 |
|---|---:|---:|---:|
| 短边（闭合方向） | 55.0 mm | 57.2 mm | +4.0% |
| 长边 | 70.0 mm | 73.4 mm | +4.9% |
| 加 `--width-bias -0.002` | 55.0 mm | 55.2 mm | +0.4% |

> 该 fallback 是 2.5D 顶抓，适合平面桌面上的盒子/袋子/卷状物；
> 它不替代 HGGD 的任意 6D 姿态，只在 HGGD 失败或只抓到突出物时兜底。

### 1.5 工程与交互优化

- 三档性能预设：`fast` 640×360 ≈13 fps、`balanced` 800×450 ≈10 fps、
  `quality` 960×540 ≈4 fps；
- `--mono-every N`：单目不必每帧跑，其余帧复用先验；
- 深度图默认显示 **0.2–1 m**，网页可实时修改范围，冻结帧立即重编码；
- 网页测量台：
  - 点击测深度；
  - 两点三维距离 + 直尺比例校验；
  - 类无关分割实例列表；
  - **检测抓取**按钮，后台跑 HGGD，叠加最高分抓取的矩形和三轴。

---

## 2. 端到端链路

```text
左右目 side-by-side
        │
        ▼
① 拆分 + 缩放到工作分辨率（默认 960）
        │
        ▼
② 去畸变 + 立体校正（K/D/R/P，Q，baseline 59.96 mm）
        │
        ├──────────────► 左目 RGB
        ▼
③ SGBM + LR 一致性 + speckle + median
        │  d_stereo, valid
        ▼
④ Depth Anything V2 → 相对逆深度 m
        │
        ▼
⑤ 工作区约束 + 近处加权 + 分位数分箱 + PAVA 单调拟合
        │  d_mono
        ▼
⑥ d_refined = d_mono + smooth(d_stereo - d_mono)
        │
        ▼
⑦ Z = reprojectImageTo3D(Q) → 深度 mm / 点云（左相机系）
        │
        ▼
⑧ 桌面 ROI 0.15,0.20,0.75,1.00 + person mask
        │
        ▼
⑨ FastSAM 类无关分割
   → ROI/面积过滤 → 并查集合并 → body mask → 细长突出物剔除
        │
        ▼
⑩ 每个物体单独跑 HGGD
   → 预处理 → 2D 热力图 → top-k/NMS → ball query
   → PointNet+LocalNet → 6D 位姿 → 过滤/NMS
        │
        ├──────────────► 2.5D 几何兜底（minAreaRect）
        ▼
⑪ 合并、按 score 排序、取 top-k
        │
        ▼
⑫ grasps.json / 网页叠加
   translation + rotation + width + score + pixel + segment
        │
        ▼
   【未实现】手眼变换 → 碰撞 → 逆解/轨迹 → CAN → 夹爪
```

### 2.1 代码索引

| 阶段 | 代码 |
|---|---|
| 立体校正 / 内参 / Q | `depth/camera_config.py` |
| SGBM、mono 拟合、refined | `depth/mono_fusion.py` |
| 采集、分割、HGGD、输出 | `tools/hggd/stereo_hggd.py` |
| HGGD 预处理 / 2D / 6D | `tools/hggd/hggd_core.py` |
| 网页测量与抓取按钮 | `depth/web_measure.py`、`depth/web_ui.html` |

---

## 3. 各阶段算法

### 3.1 采集与校正

- 双目水平并排，左目作为测量坐标系；
- 右目只参与匹配，不单独输出测量；
- `camera_config.py` 提供内参、畸变、`R/T`、`P1/P2`、`Q`；
- baseline **59.96 mm**；
- 校正后内参（示例）：

| 工作宽度 | 输出尺寸 | fx | cx | 150 mm 所需视差 |
|---:|---:|---:|---:|---:|
| 640 | 640×360 | 375.35 | 312.63 | 160 |
| 800 | 800×450 | 469.27 | 390.81 | 192 |
| 960 | 960×540 | 563.19 | 468.99 | 240 |

### 3.2 SGBM

```text
blockSize        7
P1               8·3·7²
P2               64·3·7²
disp12MaxDiff    1
uniquenessRatio  8
speckleWindow    200
speckleRange     2
mode             SGBM_3WAY
```

后处理：

1. 左右一致性检查 `|d_left + d_right| < 2.0`；
2. `filterSpeckles`；
3. `medianBlur(5)`；
4. 无效像素置 0。

没有 `cv2.ximgproc` 时，用 `minDisparity=-nd` 的第二个 SGBM 代替
`createRightMatcher`，等价完成 LR 检查。

### 3.3 单目先验拟合

```text
输入：mono 相对深度 m，d_stereo，valid
约束：z ∈ [0.15, 1.0] m，且在 ROI 内
权重：w = 1.0 → 0.1（近 → 远）
分箱：32 个分位 bin，每 bin 至少 40 点
聚合：加权中位数
单调：PAVA
输出：d_mono = interp(mono)
```

旧版是全局仿射拟合，会被远处背景拉偏，近距离视差全部被 clip 到
`nd-1`，形成平坦的 177 mm 平台。当前默认 `--fit-mode monotone`。

### 3.4 refined 深度

```text
residual  = clip(d_stereo - d_mono, -16, +16)
corr      = Gaussian(normalized_box(residual, valid), sigma=12)
d_refined = clip(d_mono + corr, 0, nd-1)
```

- 单目负责连续性和边缘；
- 双目负责局部绝对尺度；
- 没有有效双目时，残差平滑场自然衰减到 0，不产生接缝。

`--depth-source` 可选：

| 值 | 含义 |
|---|---|
| `fused` | 默认（与 MuJoCo `fusion_mode:=fused` 一致）：双目有效处用双目，空洞用 refined 补 |
| `refined` | 单目骨架 + 双目低频残差 |
| `stereo` | 裸 SGBM，适合对比/调试 |

### 3.5 深度 → 三维

```text
[x, y, z, w] = Q · [u, v, disparity, 1]
X = x/w, Y = y/w, Z = z/w
```

`Z` 超出 `100–6000 mm` 的像素视为无效。
测量和抓取都使用**左相机光学坐标系**，单位米，Z 向前。

### 3.6 工作区与人的抑制

- 默认 ROI：`0.15, 0.20, 0.75, 1.00`，即桌面区域；
- HGGD 在 GraspNet 的物体中心视角上训练，整幅房间图会让热力图扑向
  最近杂物或手臂；
- `person mask` 从 YOLO11n-seg 来，只做像素屏蔽，不做类别选择；
- 网页触发抓取时使用 `--no-exclude-person`，避免再加载 YOLO。

### 3.7 类无关分割

```text
FastSAM-s, imgsz=1024, conf=0.4, iou=0.9

过滤：
  与 ROI 重叠 < 50%          丢弃
  ROI 面积占比 < 0.2%        丢弃
  ROI 面积占比 > 55%         丢弃
  ROI 面积占比 > 40%         优先丢弃（桌面/背景）

合并：
  containment > 0.60 或 IoU > 0.35  → 同一物体

body mask：
  MORPH_OPEN，椭圆核 15 px
  若开运算后面积 < 原 mask 25%，认为物体本身很小，保留原 mask

细长突出物：
  最大内切圆直径 < 12 mm，且 7×7 膨胀后与更大 mask 相交 → 跳过

腕部夹爪（eye-in-hand）：
  --exclude-roi（默认 0.50,0.68,1.00,1.00）内的像素从每个 mask 删除
  --drop-border 丢弃接触画面边缘的 mask（夹爪/背景/被裁物体）
```

夹爪与相机刚性连接，因此夹爪在画面中的位置固定；默认取右下角区域，
既不会把夹爪当成可抓物体，也不会让夹爪遮挡处把整个目标 mask 判掉
（只去掉被夹爪覆盖的像素，目标剩余部分仍参与 HGGD）。
网页和 `grasp_bridge` 都默认开启，可在网页上开关/调整，或用
`--no-exclude-gripper` / `--no-drop-border` 关闭。

### 3.8 HGGD 2D 推理

预处理必须严格复刻官方：

```text
RGB → 转置（模型 H = 图像宽，模型 W = 图像高）
深度 → clip 0–1000 mm → /1000 → 减均值 → clip [-1,1]
输入 → 4 通道 [depth, R, G, B]，默认 320×160
```

2D 解码：

```text
loc_map     → sigmoid → GaussianBlur(9,9,sigma=10)
             → 8×8 网格取最大 → top-64 中心
cls          → 6 个平面旋转 anchor
theta        → 6 个 anchor + 偏移
depth offset → ANCHOR_Z=20 mm，范围 ±40 mm
width        → 50·exp(offset) 模型像素
NMS          → 8 px + 30°
```

### 3.9 HGGD 6D 解码

```text
模型像素 → 全图像素
  x = x0 + r · crop_w / 320
  y = y0 + c · crop_h / 160

取中心深度 z（5×5 中值）
宽度 = width_px · (crop_w/320) · (z/1000) / fx
ball query 半径 = width_px · (z/1000) / fx
采样 512 点，不足 32 点丢弃
PointNet → LocalNet → 7×7=49 个 gamma/beta anchor
gamma/beta 来自 checkpoint 的归一化 anchor
|gamma| > 60° 丢弃
3D 中心加 offset（±2 cm）
NMS：2 cm 邻域保留最高分
```

### 3.10 2.5D 几何兜底

只对每个物体的 body mask 做：

```text
mask 内像素反投影到相机 XY 平面
  X = (u - cx) · z / fx
  Y = (v - cy) · z / fy

cv2.minAreaRect → 短边/长边/中心/角度
闭合轴 = 短边
接近轴 = 相机 +Z
宽度   = 短边（可加 width_bias）
分数   = 0.52（固定值）
```

黑盒或深度空洞物体：优先用 mask 内有效深度中值；
没有有效点时用局部中值，再退回整帧中值。

适用：平面桌面上的盒子、袋子、卷状物。  
不适用：侧面抓、倾斜抓、堆叠物体。

### 3.11 排序与输出

每个物体产生的 HGGD 候选和几何候选合并后：

```text
按 score 降序
取 top-k（默认 10）
写入 grasps.json
```

网页显示 `grasps[0]`，即最高分抓取。

输出文件：

| 文件 | 内容 |
|---|---|
| `01_left_depth.jpg` | 左目 + 深度伪彩 |
| `02_heatmap.jpg` | HGGD 2D 热力图（含掩码/轮廓） |
| `03_grasps2d.jpg` | 2D 抓取矩形 |
| `04_grasps3d.jpg` | 6D 抓取三轴 |
| `05_segments.jpg` | 类无关分割结果 |
| `cloud.ply` | 左相机点云 |
| `grasps.json` | 6D 位姿、宽度、分数、像素、segment |

---

## 4. 坐标与字段约定

`grasps.json` 里每个抓取：

| 字段 | 含义 |
|---|---|
| `translation` | 抓取中心，左相机光学坐标系，米 |
| `rotation` | 3×3 旋转；列 0 = 接近方向，列 1 = 闭合方向，列 2 = 手指方向 |
| `width` | 接触时两指间距（物体宽度），米 |
| `score` | HGGD 热力图置信度；几何兜底固定 0.52，**不是校准概率** |
| `theta` | 图像平面内角度 |
| `gamma` / `beta` | 绕两个轴的面外倾斜 |
| `pixel` | 抓取中心像素 |
| `depth` | 抓取中心 Z，米 |
| `segment` | 所属分割物体编号 |
| `source` | `hggd` 或 `geometric` |

注意：

- `width` 是接触宽度，不是预张开宽度；
- 真机执行时应先张开到 `width + 10–20 mm`，再靠力/电流限位闭合；
- `score` 只适合在同一帧、同一来源内排序，跨来源比较没有校准意义。

---

## 5. 执行抓取动作：现状与缺口

### 5.1 已经具备

- 目标物体的 mask、bbox、segment 编号；
- 抓取中心 `translation`；
- 接近方向 `R[:,0]`；
- 闭合方向 `R[:,1]`；
- 接触宽度 `width`；
- 抓取分数，可用于多目标选择；
- 左相机点云 `cloud.ply`，可用于碰撞检查。

### 5.2 已有 / 仍缺

| 环节 | 现状 |
|---|---|
| 手眼标定 `T_base_cam` | 仍未标定；`grasp_executor` 依赖外部 TF |
| 相机 → 机械臂 base 变换 | `bridge_node` 通过 TF 完成 `T_base_grasp = T_base_cam · T_cam_grasp` |
| 抓取碰撞检测 | HGGD 原版依赖 `cupoch`（CUDA-only）；真机执行器现可选 MoveIt PlanningScene（桌面 + 目标 box） |
| 逆解 / 轨迹规划 | 驱动 `MoveToPose` 点对点；`motion_backend:=moveit` 走 MoveIt `compute_ik` + OMPL `RRTConnect` + `follow_joint_trajectory` |
| CAN 驱动 B601-DM | 已接官方 `reBotArmController_ROS2` + `reBotArm_control_py`（Docker `rebotarm-ros2:jazzy`） |
| 夹爪控制 | `grasp_executor` 调 `/rebotarm/gripper/command`；宽度映射仍是线性近似 |
| 抓取闭环 / 失败重试 | 抬升后已用 `/rebotarm/gripper/state` 做在位/掉件判断；还没有自动重抓 |
| 力 / 电流检测 | 驱动回报 `effort`；`max_effort` 目前只用于 stall 判定，不是力限 |

B601-DM 约束：

- 夹爪最大开口 **90 mm**；
- 工作范围约 **0.15–1.0 m**；
- CAN 1 Mbps；
- 腕部 eye-in-hand，相机 20° 上仰；
- 末端相机 + 支架已占约 0.2–0.3 kg，额定负载 1.5 kg。

### 5.3 建议执行状态机

```text
IDLE
  → DETECT        冻结帧，跑分割 + HGGD
  → SELECT        按 score / 宽度 / 可达性选 top-1
  → TRANSFORM     T_base_grasp = T_base_cam · T_cam_grasp
  → PRECHECK      工作空间、桌面高度、夹爪开口
  → PLAN          沿 -approach 退 5–10 cm 的预抓取位姿
                  检查接近走廊是否碰撞
  → APPROACH      张开到 width + 10–20 mm，直线接近
  → CLOSE         电流/力限位闭合
  → LIFT          抬起 3–5 cm
  → VERIFY        看物体是否随夹爪移动 / 力是否保持
  → DONE 或 RETRY
```

其中：

```text
p_pre = p_grasp - d_approach · R[:,0]
```

`ros2_ws/src/rebot_stereo_grasp/rebot_stereo_grasp/executor_node.py` 已实现
`DETECT → CHECK → COMPUTE → OPEN → PRE_GRASP → APPROACH → CLOSE → LIFT`
（默认 `dry_run:=true`）。`motion_backend:=moveit` 时改用 MoveIt
`compute_ik → plan_kinematic_path → execute_trajectory`，并支持 PlanningScene、
attach/detach 和预抓取位视觉复测（`refine_at_pregrasp`）。目前 `p_pre`
从**指尖目标位姿**回退，并增加 `finger_offset` 让物体进入两指之间：

```text
p_end  = p_grasp + approach * finger_offset
p_pre  = p_end   - approach * pre_grasp_clearance
p_lift = p_end   + lift_axis  * lift_clearance
```

碰撞检查至少覆盖：

1. 桌面平面；
2. 接近走廊的扫掠体；
3. 两指闭合时的扫掠体；
4. 相邻物体的体素占用。

手眼标定建议：eye-in-hand，采集 20+ 组位姿，解 `AX=XB`，
验收标准重投影 < 1 mm / 0.3°。

---

## 6. 当前性能

CPU（Ryzen 8845HS）：

| 环节 | 耗时 |
|---|---:|
| SGBM 960 px | 70–90 ms |
| Depth Anything V2 small | ~165 ms |
| FastSAM-s 960 px | 0.4–0.5 s |
| HGGD 2D+6D | 0.1–0.3 s / 物体 |
| 网页“检测抓取”端到端 | ~4.7 s（含进程启动和模型加载） |

实时预览：

| profile | 分辨率 | 单目输入 | 帧率 |
|---|---|---|---:|
| fast | 640×360 | 308 | ~13 fps |
| balanced | 800×450 | 378 | ~10 fps |
| quality | 960×540 | 518 | ~4 fps |

当前瓶颈是 **FastSAM 在 CPU 上太慢**，HGGD 不是主要瓶颈。

---

## 7. 瓶颈与下一步

1. **手眼标定 + 碰撞 + 机械臂驱动**
   这是从“能出抓取位姿”到“能真抓”的最大缺口。
   先做 eye-in-hand 标定，输出 `T_base_cam`；再用体素/Open3D 做接近走廊碰撞检查。

2. **FastSAM 上 RKNN 或降低调用频率**
   目标 0.4–0.5 s → 30–50 ms；也可以只在场景变化时重跑分割，
   逐帧只跑 HGGD。

3. **HGGD INT8 校准**
   用 200–300 帧真实桌面数据校准；热力图头保留 FP16 或 `auto_hybrid`。

4. **补真实数据**
   GraspNet 是 RealSense 结构光数据，与当前被动双目有域差；
   黑色、透明、弱纹理物体仍是难点。

5. **抓取闭环**
   夹爪电流/力反馈、抬起后复检、失败重试，比继续调抓取分数更能提升真实成功率。

---

## 8. 一句话总结

> 已经打通“双目 → 连续深度 → 类无关分割 → 每个物体的 6-DoF 抓取位姿”，
> 并针对近距离饱和、多物体歧义、薄突出物和 HGGD 盒体失败做了专门修正；
> “抓取位姿 → 机械臂执行”已接上官方驱动和 `grasp_executor`
> （`OPEN → PRE_GRASP → APPROACH → CLOSE → LIFT`），但手眼标定、碰撞检测、
> 夹爪宽度标定和抬升后复检仍未完成，真机首次运行必须保持 `dry_run` 并现场确认。