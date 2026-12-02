# HGGD on real stereo frames

把 `THU-VCLab/HGGD`（RA-L 2023, MIT）跑在真实双目帧上。
所有测量以**左目相机坐标系**为基准；右目只用于 SGBM 视差。

两条主路径：

- **深度**：`refined`（单目骨架 + 双目低频残差校正），并在工作距离内做
  单调 mono→disparity 拟合，避免近距离视差饱和。
- **目标选择**：`--segment-all`（FastSAM 类无关“全分割”）。
  不依赖 COCO 类别，因此可以处理从未见过的收纳袋、饼干袋、黑盒等物体。
  `--target`（YOLO 类别）只保留作调试。

```text
stereo pair
   ├─ SGBM + LR 一致性 ──┐
   └─ 左目校正彩图        ├─ refined = mono + smooth(stereo - mono) ──► Z (mm)
        └─ Depth Anything ┘
             │
             ▼
   桌面 ROI ──► FastSAM 全分割 ──► 掩码分组 ──► 每个物体单独跑 HGGD
             │                                      │
             ▼                                      ▼
    ResNet-34 + AnchorNet (RGB-D) ──► 热力图 + 32ch 特征
             │
             ▼
    2D 解码 (top-k + NMS) ──► 抓取中心 / 角度 / 宽度
             │
             ▼
    3D 提升 (左目内参) ──► ball query ──► PointNet + LocalNet
             │
             ▼
    6-DoF 位姿 (x,y,z,θ,γ,β,width) + 空间 NMS
```

## 文件

| 文件 | 说明 |
|---|---|
| `hggd_core.py` | 预处理、2D 解码、点云/区域聚合、6D 解码、NMS |
| `stereo_hggd.py` | 命令行入口：双目图 / 相机 / 已对齐 RGB-D / 全分割 |
| `export_onnx.py` | 导出融合模型和 4 个拆分子模型 |
| `convert_rknn.py` | 转 RK3588 `.rknn`（可选 INT8） |
| `setup.sh` | 下载 40 MB checkpoint 和 23 MB FastSAM-s |
| `vendor/hggd_models/` | HGGD 的 4 个网络定义（MIT，原样保留） |
| `vendor/hggd_checkpoint.pth` | 权重，不提交（`setup.sh` 下载） |
| `../../yolo/FastSAM-s.pt` | 类无关分割权重，不提交（`setup.sh` 下载） |

## 快速开始

```bash
cd /home/serin/project/rebot-stereo
bash tools/hggd/setup.sh          # 首次：HGGD + FastSAM 权重

# 1) 相机（默认 /dev/video0，3840x1080 左右拼接）
#    refined 深度 + B601 桌面 ROI + 类无关全分割
python3 tools/hggd/stereo_hggd.py --camera 0 --work 960 --segment-all

# 2) 已有的左右拼接图
python3 tools/hggd/stereo_hggd.py --image samples/stereo_capture_test.jpg \
    --work 960 --segment-all

# 3) 已对齐的 RGB + 深度 PNG（例如 Gemini 2 输出）
python3 tools/hggd/stereo_hggd.py --rgb left.png --depth depth.png

# 4) 手工/自定义目标掩码（白色=允许区域；适合快速验证）
python3 tools/hggd/stereo_hggd.py --camera 0 --mask target_mask.png

# 5) 只用裸 SGBM（会出现空洞；一般只用于对比）
python3 tools/hggd/stereo_hggd.py --camera 0 --depth-source stereo

# 6) 全画幅（不裁剪；适合调试，不建议直接抓取）
python3 tools/hggd/stereo_hggd.py --camera 0 --roi 0,0,1,1
```

`--roi x0,y0,x1,y1` 支持归一化 `0–1` 或像素；默认
`0.15,0.20,0.75,1.00` 是本机 B601 桌面工作区。

输出：

```text
tools/hggd/out/
├── 01_left_depth.jpg   校正左目 + 深度伪彩（近红 / 远蓝）
├── 02_heatmap.jpg      抓取热力图（掩码外清零）
├── 03_grasps2d.jpg     2D 抓取矩形
├── 04_grasps3d.jpg     6-DoF 抓取坐标轴（X 红 / Y 绿 / Z 蓝）
├── 05_segments.jpg     类无关分割结果（--segment-all）
├── grasps.json         相机坐标系下的 6-DoF 位姿（米）
├── cloud.ply           点云（可选）
└── frame_left/right.png  加 --dump-frame 时保存原始帧
```

## 深度：refined 的近距离修正（A）

`--depth-source` 三选一：

| 值 | 含义 |
|---|---|
| `refined`（默认） | mono 骨架 + 双目残差低频校正，连续、无空洞 |
| `fused` | 双目有效处用 SGBM，空洞处用 mono |
| `stereo` | 裸 SGBM，最快，但低纹理/黑色物体有大片空洞 |

旧实现在 0.19 m 桌面上有两个问题：

1. `numDisparities` 只按 180 mm 最小深度算到 192，而 0.19 m 的视差约
   190 px，物体直接顶到 `nd-1`，深度被压成 **177 mm 平台**；
2. mono→disparity 用全图线性拟合，被远处背景主导，近处更容易饱和。

现在的做法：

```text
nd = fx * baseline / min_depth      # --stereo-min-depth 默认 150 mm
                                   # 960 px 时 nd = 240，支持到 ~141 mm
fit 只用 150–1000 mm 内的有效双目点（--fit-z-min/--fit-z-max）
按 mono 值分 32 个 bin，取加权中位数，PAVA 强制单调，再插值
近处点权重更高（1.0 → 0.1），避免背景拉偏尺度
```

同一帧（0.19 m 桌面）修正前后：

| 指标 | 修正前 | 修正后 |
|---|---:|---:|
| `numDisparities` | 192 | 240 |
| refined 中位 Z | 177 mm（饱和平台） | **212 mm** |
| 深度有效像素 | 100% 但被压平 | 100%，`sat=0.0%` |
| 拟合点数 | 49 770（全图） | 8 711（ROI + 150–1000 mm） |

相关参数：

```bash
--stereo-min-depth 150   # 最近工作距离；越近 -> nd 越大
--fit-mode monotone      # 或 linear（旧行为）
--fit-z-min 150 --fit-z-max 1000
--fit-roi 0.15,0.20,0.75,1.00   # 默认跟 --roi 一致
```

> 如果仍然使用 180 mm 的旧视差范围，0.15–0.18 m 的物体会再次饱和。
> 真机工作距离若稳定在 0.3 m 以上，可把 `--stereo-min-depth` 调大以提速。

## 目标选择：类无关全分割（C）

### 为什么不用 YOLO 类别

`yolo11n-seg.pt` 是 COCO 80 类分割。它只能分割训练过的类别：
绿色收纳袋、饼干袋、黑色小盒等会直接漏掉。按类别名选目标
（`--target "cell phone"`）无法满足“抓从未见过的物体”的要求。

### FastSAM 全分割

`--segment-all` 用 FastSAM 做 **类别无关** 的实例分割，不需要知道物体是什么：

```bash
python3 tools/hggd/stereo_hggd.py --camera 0 --segment-all
```

流程：

```text
FastSAM(segment everything) -> N 个 mask
    -> 只保留桌面 ROI 内、面积 0.2%–55% 的 mask
    -> 去掉面积 >40% 的大 mask（通常是桌面/背景）
    -> 用 mask 包含关系合并同一物体的重复/嵌套 mask
    -> 形态学开运算去掉细长突出物（天线/线缆）
    -> 细且贴着大物体的 mask 直接跳过
    -> 每个物体单独跑一次 HGGD（--seg-mode per-mask，默认）
    -> 对每个物体计算 2.5D 桌面抓取（--fallback-2d）
    -> 所有 6D 抓取按 score 合并排序
```

关键点：

- **不需要类别标签**，也不要求物体出现在 COCO 里；
- **按 mask 而不是 bbox 抑制热力图**，多物体桌面退化成“单物体”场景；
- **mask 包含关系分组**：FastSAM 会把一个长条物体拆成几段，或对同一物体
  输出多个嵌套 mask；包含度 >60% 或 IoU >35% 的会合并。
  这不会把“颜色相同但相邻”的两个物体误合并；
- **per-mask 路由**：每个物体有自己的 ROI 和热力图，长物体/紧凑物体都
  不会被拉成一条超宽 ROI；
- `--seg-mode union` 可切回单次 union 推理（更快，但多物体 ROI 会变宽）。

常用参数：

```bash
--fastsam-model yolo/FastSAM-s.pt
--seg-conf 0.4 --seg-iou 0.9 --seg-imgsz 1024
--seg-min-area 0.002 --seg-max-area 0.55 --seg-drop-largest 0.40
--body-open 15 --thin-width 0.012      # 去细长突出物 / 跳过天线
--fallback-2d                          # 2.5D 顶抓兜底（默认开）
--width-bias -0.002                    # 补偿 mask 边界外扩（可选）
--seg-gap / --seg-color        # 兼容旧分组参数，当前按 mask 包含关系分组
```

`person` 默认仍会被 YOLO 人掩码从热力图中剔除（`--no-exclude-person` 关闭），
避免把操作员手臂当成抓取目标。FastSAM 只负责“分割”，不负责“识别”。

### 盒子 + 天线：为什么以前抓到天线

FastSAM 会把天线和盒子分成两个 mask。HGGD 单独看天线时，天线又细又像
“可抓物”，2D 分数很高；盒子的 2D 候选在 6D 阶段被 `|gamma|>60°` 全部
拒绝。结果就是 `tools/hggd/out` 里的抓取全落在天线上，盒子本身没有抓取。

现在的处理：

1. **`--body-open 15`**：对每个 mask 做形态学开运算，去掉细长突出物
   （天线、线缆、把手），HGGD 只看到物体主体；
2. **`--thin-width 0.012`**：如果一个 mask 的最大内切圆直径 < 12 mm，
   并且它贴着更大的 mask，就判定为突出物并跳过；
3. **`--fallback-2d`**（默认开）：对每个物体 body mask 计算桌面投影的
   最小外接矩形，直接生成一个自上而下的 2.5D 抓取：

   ```text
   closing axis = 矩形短边
   approach     = 相机 +z
   宽度         = 短边 * 1.06 + 4 mm
   Z            = 物体深度中位数
   ```

   即使 HGGD 因 gamma / 宽度把盒子全部拒绝，这个几何抓取仍然存在。

发射器实测（0.16 m，盒体 + 天线）：

| 项目 | 修正前 | 修正后 |
|---|---|---|
| 分割 | 盒子 + 天线 2 段 | 盒子 1 段，天线判为突出物 |
| 顶部抓取 | 天线，宽 14–25 mm | **盒体，宽 57.2 mm** |
| 盒体投影 | — | 57.2 × 73.4 mm（抓取宽度 57.2 mm） |
| 天线 | 5 个 6D 抓取 | 跳过（厚 9.7 mm） |

卷尺实测盒体 **55 × 70 mm**（短边 × 长边）：

| 项目 | 实测 | 本系统 | 误差 |
|---|---:|---:|---:|
| 短边（夹爪闭合方向） | 55.0 mm | 57.2 mm | **+2.2 mm / +4.0%** |
| 长边 | 70.0 mm | 73.4 mm | **+3.4 mm / +4.9%** |

误差主要来自 FastSAM mask 边界外扩约 1–2 px（154 mm 处约 0.27 mm/px）
和透视/深度量化，不是尺度算错。夹爪 `width` 现在直接取短边（接触宽度），
不再加正 margin；上位机应在接近前张开到 `width + 10–20 mm`，再靠力/电流
限位闭合。

需要更贴近 55 mm 时加 `--width-bias -0.002`，抓取宽度变为 **55.2 mm**
（+0.2 mm），可用于位置控制且没有力反馈的夹爪。

关闭方式：`--no-fallback-2d`、`--body-open 0`、`--thin-width 0`。

> 这个 fallback 是 2.5D 顶抓，适合平面桌面上的盒子/袋子/卷状物；
> 它不替代 HGGD 的任意 6D 姿态，只在 HGGD 失败或只抓到突出物时兜底。

### 手工掩码

如果上游已有分割结果（颜色阈值、自训练单类 YOLO、SAM2 等），直接用
`--mask`：

```bash
python3 tools/hggd/stereo_hggd.py --camera 0 --mask target_mask.png
```

白色=允许区域，ROI 自动取掩码外接框。

### 旧接口（调试）

```bash
python3 tools/hggd/stereo_hggd.py --camera 0 --target "cell phone"
python3 tools/hggd/stereo_hggd.py --camera 0 --target keyboard
```

`--target` 按 COCO 类别选实例，仅用于对比/调试；**不要作为未知物体的主路径**。

## 实测

| 输入 | 深度 | 目标选择 | 2D | 6D | 说明 |
|---|---|---|---:|---:|---|
| HGGD 官方 demo RGB-D（0.43–0.49 m） | 官方 | 默认 ROI | 25 | 8 | 坐标轴落在牙膏盒、潘婷管上 |
| 本机桌面帧（键盘/饼干袋/黑盒，~0.36 m） | refined | 默认 ROI | 27 | 12 | 坐标轴落在键盘和黑盒上 |
| 本机桌面帧（有人的手臂） | refined | 默认 + 人掩码 | 27 | 8 | 手臂被移除 |
| 鼠标/收纳袋/发射器，~0.19 m | 裸 SGBM | 默认 ROI | 29 | 6 | 19 个中心无深度；抓取落在鼠标/边缘 |
| 鼠标/收纳袋/发射器，~0.19 m | refined | `--mask pouch.png` | 7 | 4 | 收纳袋上 4 个抓取，宽度 15–24 mm |
| 0.19 m 桌面（发射器 + 长条物体） | refined（旧） | 默认 ROI | 29 | 6 | 177 mm 饱和平台，3D 可信度低 |
| 0.19 m 桌面（发射器 + 长条物体） | refined（新） | `--segment-all` | 40 | **8** | 13 raw → 2 个物体；Z 188–210 mm，宽度 17–51 mm |
| 0.16 m 发射器（盒体 + 天线） | refined | `--segment-all` | — | — | 天线 9.7 mm 判为突出物并跳过；盒体 57×73 mm，顶部 57.2 mm 抓取（实测 55×70，+4%/+5%） |
| 本机天花板帧（~1.38 m） | refined | 默认 ROI | — | 0 | 超出 0.15–1.0 m 工作距离 |

> 发射器那行用 `tools/hggd/out` 里保存的 RGB 和天线深度重建验证
> （原始双目帧未保存）；新代码在真实 `refined` 深度上走同一条路径。

CPU（Ryzen 8845HS）耗时：

- 双目 SGBM 960 px：约 **70–90 ms**
- mono Depth Anything V2 small：约 **165 ms**
- FastSAM-s 960 px（CPU）：约 **0.4–0.5 s**（首次加载另算）
- HGGD 2D+6D：约 **0.2–0.3 s/物体**

> 5–10 fps 需要在 RK3588 上把 FastSAM 换成 RKNN/更小输入，或改成
> “只在场景变化时重跑分割，逐帧只跑 HGGD”。

### 为什么之前看起来“偏移 / 完全不能用”

1. **当时没有用 refined**：只喂了裸 SGBM。桌面帧的有效深度只有 32%，
   键盘、饼干袋、黑盒正好都是空洞；HGGD 的深度通道被 0 填满，
   2D 中心大量落在没有深度的地方，6D 全被丢弃。
2. **全画幅不是 HGGD 的训练分布**：HGGD 用 GraspNet-1Billion 的
   物体中心视角训练，画面里没有整张桌子、显示器、人。整幅图送进去后，
   热力图会扑向最近的杂物/手臂，预测宽度 110–260 mm，全部超过 90 mm，
   于是 `03_grasps2d.jpg` 的框看着像“偏到别处去了”。
3. **近距离视差饱和**：0.19 m 的视差接近旧的 `nd=192` 上限，refined 被
   压成 177 mm 平台；已通过 `--stereo-min-depth` + 单调拟合修正。
4. **3D 姿态有一个真实 bug**：`_rotation_from_2d()` 里把开合/上抬方向
   写成了 `[x, y, 1]`，正确的应当是 `[x, y, 0]`（官方关键点与抓取中心
   同深度）。这会把夹爪坐标轴拧出图像平面，看起来像 3D 偏移；已修正。

**单物体 vs 多物体**：平面上只有一个物体时，HGGD 没有竞争，结果通常
可用；多物体时它按自己的“可抓性”排序，可能选中鼠标而不是你想要的物体。
这不是深度/坐标错，而是**目标歧义**。`--segment-all` 给每个物体单独
跑 HGGD，再由调用方按 score / 宽度 / 可达性选择，避免这种歧义。

## 坐标与预处理约定（重要）

1. **模型输入是转置的**：官方 demo 把图像 `transpose(1,0)` 后再插值，
   模型看到的 `H` 是原图宽度。`hggd_core.preprocess()` 已复刻；
   2D 中心 `(r,c)` 映射回原图是 `x = x0 + r·Wroi/320`、
   `y = y0 + c·Hroi/160`（`x0,y0` 是 ROI 原点）。
2. **深度单位 mm**，裁剪到 0–1000，再 `/1000` 并减均值到 `[-1,1]`。
3. **工作距离 0.15–1.0 m**。HGGD 在 GraspNet-1Billion 上训练，
   深度裁剪 1 m；1.2 m 以外的物体会预测出过大的夹持宽度。
   `--depth-scale auto` 只缩放**网络输入的深度通道**（中位数拉到 600 mm），
   3D 仍用真实深度，避免尺度错乱。
4. **夹爪上限**：B601-DM 配置 `finger_open_position=0.045`（90 mm），
   默认 `--max-width 0.09`；默认 `--min-width 0.010` 过滤按钮/纹理上的
   无效窄抓取。
5. 2D NMS 用 `grid_size=8 px` + 角度 30°，6D 用 2 cm 空间 NMS。
6. **6D 姿态**：开合/上抬关键点与抓取中心同深度，所以它们在相机
   坐标系中的向量 `z=0`；`x_axis=[0,0,1]` 是夹爪接近方向。
   `gamma` / `beta` 分别绕夹爪自身 z / y 轴右乘。

## 已知限制

- **没有碰撞检测**（原版依赖 `cupoch`，CUDA-only）。上真机前需要补体素碰撞。
- **`--fallback-2d` 是 2.5D 顶抓**：假设桌面近似水平、从相机方向接近；
  倾斜桌面或需要侧抓时以 HGGD 的 6D 结果为准。它也不处理堆叠/遮挡。
- **FastSAM 仍是 2D 分割**：透明物体、极低对比度物体、强反光表面可能漏分；
  此时可用 `--mask` 手工兜底。
- **per-mask 会多跑几次 HGGD**：物体多时 CPU 端会明显变慢；RK3588 上建议
  先分割、再对候选物体逐个推理，或限制 `--topk` / 物体数。
- **`--target` 是 COCO 类别接口**，不能处理未知物体；保留仅作调试。
- `--max-width` / `--min-width` / `--z-min` / `--z-max` 是硬过滤，参数不对
  会得到 0 个 6D 抓取；现在会打印每个阶段丢弃的数量
  （`no-depth / z-outside / width / few-points / gamma`）。
- 默认 ROI 是 B601 桌面；换相机/工位时用 `--roi` 重新框定，或 `0,0,1,1` 看全幅。
- 6D 的 `gamma/beta` 来自 7×7 锚点；极端角（±60°）需要机械臂可达性检查。
- 权重训练于 GraspNet-1Billion（非商用），且相机 FOV/色彩与训练集不同；
  当前结果可用于验证链路，批量部署前建议用本机数据微调或做颜色/曝光校正。

## RK3588

已验证 4 个子模型都能转成 `.rknn`（浮点与 INT8），融合模型仿真与 PyTorch
余弦 0.999999。步骤：

```bash
python3 tools/hggd/export_onnx.py --out tools/hggd/onnx

# Python 3.12 + rknn-toolkit2 2.5.0
python tools/hggd/convert_rknn.py --onnx-dir tools/hggd/onnx \
    --out tools/hggd/rknn --calib calib.txt --hybrid
```

细节和算子/量化注意事项见
[`docs/hggd_rk3588_feasibility.md`](../../docs/hggd_rk3588_feasibility.md)。

## 许可

网络定义来自 [THU-VCLab/HGGD](https://github.com/THU-VCLab/HGGD)（MIT）。
FastSAM 来自 [ultralytics](https://github.com/ultralytics/ultralytics)（AGPL-3.0）。
权重训练于 GraspNet-1Billion（非商用）；商用需用自有数据重训。