# HGGD on real stereo frames

把 `THU-VCLab/HGGD`（RA-L 2023, MIT）跑在真实双目帧上。
所有测量以**左目相机坐标系**为基准；右目只用于 SGBM 视差。
深度默认使用 `refined`（mono 骨架 + 双目残差低频校正），而不是裸 SGBM。

```text
stereo pair
   ├─ SGBM + LR 一致性 ──┐
   └─ 左目校正彩图        ├─ refined = mono + smooth(stereo - mono) ──► Z (mm)
        └─ Depth Anything ┘
             │
             ▼
   桌面 ROI 裁剪 ──► ResNet-34 + AnchorNet (RGB-D)
             │        └─► 抓取热力图 + 属性 + 32ch 像素特征
             ▼
   2D 解码 (top-k + NMS) ──► 抓取中心 / 角度 / 宽度
             │
             ▼
   3D 提升 (左目内参) ──► 区域聚合 (ball query) ──► PointNet + LocalNet
             │
             ▼
   6-DoF 位姿 (x,y,z,θ,γ,β,width) + 空间 NMS
```

## 文件

| 文件 | 说明 |
|---|---|
| `hggd_core.py` | 预处理、2D 解码、点云/区域聚合、6D 解码、NMS |
| `stereo_hggd.py` | 命令行入口：双目图 / 相机 / 已对齐 RGB-D |
| `export_onnx.py` | 导出融合模型和 4 个拆分子模型 |
| `convert_rknn.py` | 转 RK3588 `.rknn`（可选 INT8） |
| `setup.sh` | 下载 40 MB checkpoint |
| `vendor/hggd_models/` | HGGD 的 4 个网络定义（MIT，原样保留） |
| `vendor/hggd_checkpoint.pth` | 权重，不提交（`setup.sh` 下载） |

## 快速开始

```bash
cd /home/serin/project/rebot-stereo

# 1) 相机（默认 /dev/video0，3840x1080 左右拼接）
#    默认：refined 深度 + B601 桌面 ROI
python3 tools/hggd/stereo_hggd.py --camera 0 --work 960

# 2) 已有的左右拼接图
python3 tools/hggd/stereo_hggd.py --image samples/stereo_capture_test.jpg --work 960

# 3) 已对齐的 RGB + 深度 PNG（例如 Gemini 2 输出）
python3 tools/hggd/stereo_hggd.py --rgb left.png --depth depth.png

# 指定目标（YOLO 类别；自动裁剪 + 实例掩码，掩码外热力图清零）
python3 tools/hggd/stereo_hggd.py --camera 0 --target "cell phone"

# 自定义目标掩码（白色=允许区域；适合 YOLO 认不出的物体）
python3 tools/hggd/stereo_hggd.py --camera 0 --mask target_mask.png

# 全画幅（不裁剪；适合调试，不建议直接抓取）
python3 tools/hggd/stereo_hggd.py --camera 0 --roi 0,0,1,1

# 只用裸 SGBM（会出现空洞；一般只用于对比）
python3 tools/hggd/stereo_hggd.py --camera 0 --depth-source stereo
```

`--roi x0,y0,x1,y1` 支持归一化 `0–1` 或像素；默认
`0.15,0.20,0.75,1.00` 是本机 B601 桌面工作区。

输出：

```text
tools/hggd/out/
├── 01_left_depth.jpg   校正左目 + 深度伪彩
├── 02_heatmap.jpg      抓取热力图
├── 03_grasps2d.jpg     2D 抓取矩形
├── 04_grasps3d.jpg     6-DoF 抓取坐标轴（X 红 / Y 绿 / Z 蓝）
├── grasps.json         相机坐标系下的 6-DoF 位姿（米）
├── cloud.ply           点云（可选）
└── frame_left/right.png  加 --dump-frame 时保存原始帧
```

## 实测

| 输入 | 深度 | ROI | 2D | 6D | 说明 |
|---|---|---|---:|---:|---|
| HGGD 官方 demo RGB-D（0.43–0.49 m） | 官方深度 | 默认 | 25 | 8 | 坐标轴落在牙膏盒、潘婷管上 |
| 本机桌面帧（键盘/饼干袋/黑盒，~0.36 m） | refined | 默认 | 27 | 12 | 坐标轴落在键盘和黑盒上 |
| 本机桌面帧 | refined | 全画幅 | 23 | 0 | 23 个宽度全部 >90 mm，被正确过滤 |
| 本机桌面帧 | 裸 SGBM | 默认 | 31 | 0 | 31 个中心里只有 1 个有深度 |
| 本机桌面帧（有人的手臂） | refined | 默认 + 人掩码 | 27 | 8 | 手臂被移除，最高分落到左下电缆 |
| 本机桌面帧（有人的手臂） | refined | `--target "cell phone"` | 27 | 4 | ROI 锁到黑盒，宽度 21–32 mm |
| 本机桌面帧 | refined | `--target keyboard` | 30 | 11 | 坐标轴落在键盘键帽上 |
| 鼠标/收纳袋/发射器，~0.19 m | 裸 SGBM | 默认 | 29 | 6 | 19 个中心无深度；抓取落在鼠标/边缘 |
| 鼠标/收纳袋/发射器，~0.19 m | refined | `--mask pouch.png` | 7 | 4 | 4 个抓取全在收纳袋上，宽度 15–24 mm |
| 本机天花板帧（~1.38 m） | refined | 默认 | — | 0 | 超出 0.15–1.0 m 工作距离 |

CPU（Ryzen 8845HS）耗时约 **0.25–0.37 s/帧**（含 PointNet/LocalNet）；
双目 SGBM 960 px 约 **70 ms**，mono 约 **170 ms**。

### 为什么之前看起来“偏移 / 完全不能用”

1. **当时没有用 refined**：只喂了裸 SGBM。桌面帧的有效深度只有 32%，
   键盘、饼干袋、黑盒正好都是空洞；HGGD 的深度通道被 0 填满，
   2D 中心大量落在没有深度的地方，6D 全被丢弃。
2. **全画幅不是 HGGD 的训练分布**：HGGD 用 GraspNet-1Billion 的
   物体中心视角训练，画面里没有整张桌子、显示器、人。整幅图送进去后，
   热力图会扑向最近的杂物/手臂，预测宽度 110–260 mm，全部超过 90 mm，
   于是 `03_grasps2d.jpg` 的框看着像“偏到别处去了”。
3. **3D 姿态有一个真实 bug**：`_rotation_from_2d()` 里把开合/上抬方向
   写成了 `[x, y, 1]`，正确的应当是 `[x, y, 0]`（官方关键点与抓取中心
   同深度）。这会把夹爪坐标轴拧出图像平面，看起来像 3D 偏移；已修正。
4. **宽度的米制换算**之前按整幅图算；裁剪 ROI 后必须按 ROI 宽度算，
   否则宽度会放大 3–4 倍。`run(roi=...)` 已统一处理。

修正后：热力图在 ROI 内落在键盘/黑盒上，6D 宽度 40–89 mm，
坐标轴与物体重合。

**单物体 vs 多物体**：平面上只有一个物体时，HGGD 没有竞争，结果通常
可用；桌面上同时有鼠标、收纳袋、发射器时，它会按自己的“可抓性”排序，
可能选中鼠标而不是你想要的收纳袋。这不是深度/坐标错，而是**目标歧义**。
解决办法是 `--target`（YOLO 类别 + 实例掩码）或 `--mask`（任意自定义掩码）：
把掩码外的热力图清零，多物体场景就退化成单物体场景。

## 目标选择（YOLO region steering）

HGGD 只看“哪里像可抓物”，不知道你想抓哪个。桌面上的键盘、电缆、
人的手臂都可能比目标分高。两种约束方式：

```bash
# 1) 作用域 ROI：只保留桌面区域（默认已是 B601 桌面）
python3 tools/hggd/stereo_hggd.py --camera 0 --roi 0.15,0.20,0.75,1.00

# 2) 指定目标：YOLO11n-seg 找到目标 -> ROI + 实例掩码
#    掩码外的热力图会被清零，多物体场景退化成“单物体”场景
python3 tools/hggd/stereo_hggd.py --camera 0 --target "cell phone"
python3 tools/hggd/stereo_hggd.py --camera 0 --target cup
python3 tools/hggd/stereo_hggd.py --camera 0 --target keyboard

# 3) 自定义掩码：YOLO 认不出的物体（绿色收纳袋、饼干袋、黑盒等）
#    白色=允许区域；ROI 自动取掩码外接框
python3 tools/hggd/stereo_hggd.py --camera 0 --mask target_mask.png
```

`person` 默认会被 YOLO 掩码从热力图中剔除（`--no-exclude-person` 关闭），
避免把操作员的手臂当成抓取目标。YOLO 首次加载约 1.5–2 s，
之后可以复用同一个 `YOLO` 实例做逐帧推理。

实测：绿色收纳袋 YOLO 不识别，用颜色阈值生成 `target_mask.png` 后，
同一帧从“鼠标/边缘 6 个抓取”变成“收纳袋上 4 个抓取（宽度 15–24 mm）”。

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
   默认 `--max-width 0.09`；超过的直接丢弃。
5. 2D NMS 用 `grid_size=8 px` + 角度 30°，6D 用 2 cm 空间 NMS。
6. **6D 姿态**：开合/上抬关键点与抓取中心同深度，所以它们在相机
   坐标系中的向量 `z=0`；`x_axis=[0,0,1]` 是夹爪接近方向。
   `gamma` / `beta` 分别绕夹爪自身 z / y 轴右乘。

## 已知限制

- **没有碰撞检测**（原版依赖 `cupoch`，CUDA-only）。上真机前需要补体素碰撞。
- 2D 候选会聚集在高置信区域；HGGD 会把键盘/大平面/成卷电缆当成可抓物。
  已加 `--roi` 和 `--target`（YOLO 类别）两级 region steering；
  但 YOLO 只认 COCO 80 类，饼干袋、黑色小盒等可能识别不到，
  需要补充自定义目标检测或手工 ROI。
- `--max-width` / `--z-min` / `--z-max` 是硬过滤，参数不对会得到 0 个 6D 抓取；
  现在会打印每个阶段丢弃的数量（`no-depth / z-outside / width / few-points / gamma`）。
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
权重训练于 GraspNet-1Billion（非商用）；商用需用自有数据重训。