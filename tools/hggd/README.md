# HGGD on real stereo frames

把 `THU-VCLab/HGGD`（RA-L 2023, MIT）跑在真实双目帧上。
所有测量以**左目相机坐标系**为基准；右目只用于 SGBM 视差。

```text
stereo pair
   ├─ SGBM + LR 一致性 ──► 深度 Z (mm)
   └─ 左目校正彩图
             │
             ▼
   ResNet-34 + AnchorNet (RGB-D) ──► 抓取热力图 + 属性 + 32ch 像素特征
             │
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
python3 tools/hggd/stereo_hggd.py --camera 0 --work 960

# 2) 已有的左右拼接图
python3 tools/hggd/stereo_hggd.py --image samples/stereo_capture_test.jpg --work 960

# 3) 已对齐的 RGB + 深度 PNG（例如 Gemini 2 输出）
python3 tools/hggd/stereo_hggd.py --rgb left.png --depth depth.png
```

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

| 输入 | 2D | 6D | 说明 |
|---|---:|---:|---|
| HGGD 官方 demo RGB-D（桌面 0.43–0.49 m） | 25 | 8 | 坐标轴落在牙膏盒、潘婷管上 |
| 本机双目实时帧（当前朝向天花板，~1.38 m） | 43 | 0 | 中心无有效深度，正确被过滤 |

CPU（Ryzen 8845HS）耗时约 **0.36 s/帧**（含 PointNet/LocalNet）；
双目 SGBM 960 px 约 **70 ms**。

## 坐标与预处理约定（重要）

1. **模型输入是转置的**：官方 demo 把图像 `transpose(1,0)` 后再插值，
   模型看到的 `H` 是原图宽度。`hggd_core.preprocess()` 已复刻；
   2D 中心 `(r,c)` 映射回原图是 `x = r·W/320`、`y = c·H/160`。
2. **深度单位 mm**，裁剪到 0–1000，再 `/1000` 并减均值到 `[-1,1]`。
3. **工作距离 0.15–1.0 m**。HGGD 在 GraspNet-1Billion 上训练，
   深度裁剪 1 m；1.2 m 以外的物体会预测出过大的夹持宽度。
   `--depth-scale auto` 只缩放**网络输入的深度通道**（中位数拉到 600 mm），
   3D 仍用真实深度，避免尺度错乱。
4. **夹爪上限**：B601-DM 配置 `finger_open_position=0.045`（90 mm），
   默认 `--max-width 0.09`；超过的直接丢弃。
5. 2D NMS 用 `grid_size=8 px` + 角度 30°，6D 用 2 cm 空间 NMS。

## 已知限制

- **没有碰撞检测**（原版依赖 `cupoch`，CUDA-only）。上真机前需要补体素碰撞。
- 2D 候选会聚集在高置信区域（原版没有 workspace mask）。
  实际使用时建议用 YOLO 掩码做 region steering。
- `--max-width` / `--z-min` / `--z-max` 是硬过滤，参数不对会得到 0 个 6D 抓取。
- 6D 的 `gamma/beta` 来自 7×7 锚点；极端角（±60°）需要机械臂可达性检查。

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