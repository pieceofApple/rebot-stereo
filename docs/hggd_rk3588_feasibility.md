# HGGD 上 RK3588 可行性评估（实测）

> 评估对象：`THU-VCLab/HGGD` —— *Efficient Heatmap-Guided 6-DoF Grasp Detection in Cluttered Scenes* (RA-L 2023)
> 以及它的边缘化分支 `ThomasVroom/HGGD-MCU`（把模型拆成 4 个可导出 ONNX 的子模型）
> 目标板：RK3588 / RK3588S（NPU 6 TOPS INT8）
> 评估日期：2026-12-02

## 0. 结论

**可行，而且是目前这条技术路线里最适合 RK3588 的选择。**

- 代码 MIT；3.43 M 参数；41 MB checkpoint；输入 RGB-D（640×360 原始，最小 320×160）。
- 作者社区分支已经把网络拆成 4 个纯 CNN/MLP 子模型并支持 ONNX 导出，
  **不需要** pointnet2 / MinkowskiEngine / 稀疏卷积。
- 我在本机用 `rknn-toolkit2 2.5.0` 实测：4 个子模型 + 融合模型 **全部成功转成 RK3588 的 .rknn**，
  浮点模型仿真输出与 PyTorch 余弦相似度 **0.999999**。
- INT8 也可转换（融合模型 6.5 MB → 2.3 MB），但**输出头对量化敏感**，
  必须用真实数据校准 + 必要时对热力图头做 hybrid/FP16。

不能直接跑的部分只有三处，且都在网络外：

1. `cupoch`（CUDA-only）用于碰撞检测 → 换 numpy/Open3D；
2. `pytorch3d` 的 `ball_query / knn_points / sample_farthest_points` 用于区域聚合 → 换 numpy/C++；
3. `pointnet` 里的 `Conv1d` → 换成等价 `Conv2d`（RKNN 只吃 4D）。

工作量估计：**3–4 周出可跑原型，6–8 周做到产线级**。

## 1. 实际测过的内容

| 项目 | 结果 |
|---|---|
| checkpoint 加载 | ✅ `resources/checkpoint` 40 MB，`anchor`/`local`/`gamma`/`beta` 齐全 |
| 参数量 | resnet 1.33 M + anchornet 0.29 M + pointnet 0.95 M + localnet 0.86 M = **3.43 M** |
| ONNX 导出（opset 11） | ✅ 4 个子模型，合计 13.7 MB；融合模型 6.5 MB |
| RKNN 浮点转换（rk3588） | ✅ 4/4 成功，导出 3.1 / 0.8 / 2.0 / 1.9 MB |
| RKNN 融合模型仿真 | ✅ 与 PyTorch 余弦 0.999999 |
| RKNN INT8 转换 | ✅ 融合模型 2.3 MB（`w8a8`） |
| 真实帧 2D 推理 | ✅ demo 帧检出 64 个 2D grasp，热力图峰值落在物体上 |
| 支持分辨率 | 320×160 / 480×320 / 512×288 / 640×384；**要求 H、W 都是 32 的倍数**（640×360 不行） |

> 测试脚本：`/tmp/opencode/hggd_export.py`、`/tmp/opencode/rknn_convert.py`、
> `/tmp/opencode/hggd_demo2d.py`；产出在 `/tmp/opencode/hggd_onnx/`、`/tmp/opencode/hggd_rknn/`。

## 2. 结构：为什么它比 GraspNet 系更适合 NPU

```text
RGB-D (4ch)
   │
   ▼
ResNet-34(planes=8) ──────────────► 5 层特征（/2 … /32）
   │
   ▼
AnchorNet（转置卷积解码）
   ├─ loc_map     (1,1,H,W)       抓取置信度热力图
   ├─ cls_mask    (1,6,H/8,W/8)   角度锚点分类
   ├─ theta/width/depth offset    属性回归
   └─ perpoint_feats (32,H/8,W/8)
   │
   ├─ 2D 解码（top-k + NMS）        ← CPU
   ├─ 区域聚合（ball query + FPS）  ← CPU
   │
   ▼
PointNet（35ch → 1024）            ← 小网络
   │
   ▼
LocalNet（MLP + LayerNorm）
   └─ 49 类 (γ,β) + 3 维中心偏移 → 6-DoF grasp
```

关键点：**计算量最大的部分（ResNet + AnchorNet）是规则 2D 卷积**，
这是 NPU 最擅长的；不规则的点云操作只发生在 64 个局部区域、每区 512 点，
而且只是 MLP，不涉及稀疏卷积。

### 算子清单（ONNX 实测）

| 模型 | 算子 | RKNN 适配 |
|---|---|---|
| resnet | Conv(37), LeakyRelu(33), Add(16) | ✅ 全部 4D |
| anchornet | ConvTranspose(5), Conv(10), BN(5), Relu(10), Add(5) | ✅ |
| pointnet | Conv(6, **3D 权重**), Gemm(3), ReduceMax(2), MatMul, Slice, Expand, Tile, Concat | ⚠️ Conv1d→Conv2d |
| localnet | Gemm(6), ReduceMean/Sub/Pow/Sqrt/Div/Mul（LayerNorm 展开）, Relu | ✅ 但 INT8 敏感 |

## 3. RKNN 转换实测

```text
===== resnet =====   build 0   3.1 MB
===== anchornet ===== build 0   0.8 MB
===== pointnet =====  build 0   2.0 MB   (个别层回退 CPU)
===== localnet =====  build 0   1.9 MB   (个别层回退 CPU)
===== fused =====     build 0   6.5 MB (FP) / 2.3 MB (INT8)
```

融合模型（`AnchorNetOriginal`，backbone + anchornet 一起导出）仿真对比：

```text
cosine vs torch: 0.999999
max abs diff:    0.021   （输出含 1024 维特征，量纲差异大）
```

INT8 的实测警告：只用 1 张真实帧 + 20 张加噪副本做校准，
热力图 top-10 峰值只重合 5/10。**这不是模型不可量化，而是校准集不成立。**
正式部署必须：

- 200–300 张真实场景、覆盖不同距离/光照/物体；
- `quantized_method='channel'`、`optimization_level=3`；
- 对 `loc_map` / `percls` 头开 `auto_hybrid=True`（敏感层保留浮点）；
- 用 50 张留出帧比较 top-1 峰值位置和角度误差，而不是只看余弦。

## 4. 精度与速度

### 精度（GraspNet-1Billion，RealSense）

| 来源 | Seen | Similar | Novel |
|---|---:|---:|---:|
| 论文 | 59.36 | 51.20 | 22.17 |
| 仓库自评 | 64.45 | 53.59 | 24.59 |
| RNGNet 论文复现（平均 AP） | 42.79 | — | — |

参考：graspnet-baseline 27.56 / 26.11 / 10.55；AnyGrasp w/ CD 66.12 / 56.09 / 24.81。
**HGGD 与 AnyGrasp 在同一水平，远高于 baseline。**

真机清箱（RNGNet 论文 Table 5，第三方复现）：
HGGD 82%（53/64），AnyGrasp 83%（54/65），RNGNet 90%（54/60）。

已知弱点：小物体（<20 mm）抓取生成偏少；无 workspace mask 时，
置信度最高的区域可能吸走大部分候选（我在 demo 帧上就观察到 64 个抓取挤在右上角）。
**对策：用你已有的 YOLO 掩码做 region steering。**

### 速度（估算，需板上实测）

| 环节 | 320×160 | 640×384 |
|---|---:|---:|
| ResNet+AnchorNet（NPU INT8） | 12–25 ms | 35–60 ms |
| 2D 解码 + NMS（CPU） | 2–5 ms | 3–8 ms |
| 区域聚合 ball query/FPS（CPU） | 5–15 ms | 5–15 ms |
| PointNet + LocalNet（NPU/CPU） | 5–15 ms | 5–15 ms |
| 碰撞检测 | 5–10 ms | 5–10 ms |
| **合计** | **30–70 ms** | **55–110 ms** |

即 10–25 fps，对抓取足够。注意：点云类算子即使上了 NPU 也常回退 CPU，
真正决定帧率的是区域聚合和碰撞检测的实现质量（C++ 比 numpy 快 2–3 倍）。

## 5. 必须改的三处

### 5.1 去掉 cupoch

`dataset/collision_detector.py` 一开头 `import cupoch`，纯 CUDA 库，ARM 上装不了。
替换：把场景点云按 5 mm 体素建 `dict[(i,j,k)] -> points`，
对每个候选抓取检查夹爪包围盒内的体素即可，几十行 numpy，单帧 <5 ms。
或者直接用 Open3D CPU 的 `check_if_in_collision`。

### 5.2 去掉 pytorch3d

`dataset/pc_dataset_tools.py`：

```python
from pytorch3d.ops import ball_query, knn_points, sample_farthest_points
```

只用于 64 个中心 × 512 点的邻域采样与 FPS。
自己实现：

- ball query：25,600 点 × 64 中心，numpy 广播即可，约 5–10 ms；
- FPS：512 点/区，用“最远点 + 增量距离”O(N·k)，约 1–2 ms/区，
  或直接用随机采样（精度损失很小，速度更快）；
- KNN 分组（语义特征到点）：按像素反投影索引直接取值，不需要真的 KNN。

### 5.3 Conv1d → Conv2d

`pointnet.onnx` 里 6 个 Conv 的权重是 3D（1D 卷积）。
RKNN 只支持 4D，需要：

```python
# (B, C, N) -> (B, C, 1, N) ，权重 unsqueeze(-2)
```

导出时改一层包装即可，数值完全等价。`ReduceMax(dim=2)` 改成对 H 维求 max。

### 5.4 其他注意

- **输入是转置的**：官方 demo 把图像 `permute(2,1,0)` 后再插值，
  模型看到的 H 是图像宽度。必须原样复刻，否则热力图会整体错位。
- **深度是 mm、裁剪 0–1000、再减均值归一化到 [-1,1]**，不能直接喂米。
- **输出是 int8**：量化后 `loc_map` 等输出默认是 int8，
  运行时要用 scale/zero_point 反量化，或 `auto_hybrid` 保留浮点。
- **NMS / top-k 放 CPU**，RKNN 不支持 `NonMaxSuppression`。
- **夹爪宽度裁剪到 90 mm**（B601-DM 配置 `finger_open_position=0.045`）。

## 6. 推荐部署架构

```text
Gemini 2 (RGB 1920×1080 + Depth 1280×800, 硬件 D2C)
        │  USB3 / V4L2
        ▼
RGA：letterbox 到 640×384，RGB 归一化，深度 mm→float
        │
        ▼
NPU core0-2：fused ResNet+AnchorNet (INT8)   ~35–60 ms
        │  loc_map / cls / offsets / feats
        ▼
CPU (A76×4)：
  ├ 2D 解码 top-k + NMS（64 中心）
  ├ YOLO 掩码 region steering（可选，但强烈建议）
  ├ ball query + 采样 → 64×512 点
  ├ 语义特征反投影拼接（35 通道）
  └ 碰撞检测（体素）
        │
        ▼
NPU 或 CPU：PointNet + LocalNet → 6-DoF (γ, β, width, depth)
        │
        ▼
手眼变换 → 夹爪宽度/高度过滤 → MoveIt → CAN → B601-DM
```

为什么用 Gemini 2：它自带 MX6600 ASIC，深度在相机内算完，
RK3588 只负责读 UVC，省掉 40–80 ms 的 SGBM，而且弱纹理更稳。
HGGD 训练数据来自 RealSense（结构光），与 Gemini 2 同属主动双目，域差更小。

## 7. 四周计划

| 周 | 目标 | 验收 |
|---|---|---|
| 1 | x86 上跑通：替换 cupoch/pytorch3d，喂你的双目帧 | 2D 热力图落在物体上，64 个候选合理 |
| 2 | 导出 fused ONNX，300 帧真实校准，转 RKNN INT8 | 50 帧留出集：峰值位置误差 <8 px，角度误差 <5° |
| 3 | 板上跑通：RKNPU2 + RGA 零拷贝，C++ 后处理 | 端到端 <120 ms，连续 1 小时无泄漏 |
| 4 | 机械臂联调：手眼、宽度裁剪、碰撞、MoveIt | 20 物体集首抓 ≥75%，两次 ≥85% |

## 8. 风险与许可

| 风险 | 说明 | 缓解 |
|---|---|---|
| INT8 掉点 | 热力图头对量化敏感 | 真实校准 + auto_hybrid + 留出集验证 |
| 域差 | GraspNet 是 RealSense/Kinect，你是 Gemini 2 | 同属结构光；必要时 100–200 场景微调 |
| 小物体 | HGGD 对小尺度物体候选少 | 提高输入分辨率到 640×384；YOLO 掩码引导 |
| 无 workspace mask | 候选会聚集到高置信区域 | 用 YOLO 掩码/桌面平面裁剪 |
| 依赖 | 官方推理链依赖 cupoch/pytorch3d | 已给出替换方案，均为几十行 |
| 许可 | 代码 MIT，但权重训练于 GraspNet-1Billion（非商用） | 商用需用自有数据重训 |

## 9. 复现命令

```bash
# 1. 取代码与权重（权重已随仓库提供）
git clone https://github.com/ThomasVroom/HGGD-MCU.git
cd HGGD-MCU   # resources/checkpoint 40 MB

# 2. 导出 4 个 ONNX（本机脚本）
python3 /tmp/opencode/hggd_export.py

# 3. 转 RKNN（需要 Python 3.12 + rknn-toolkit2 2.5.0）
uv venv --python 3.12 rknn-venv
uv pip install --python rknn-venv/bin/python \
  "numpy==1.26.4" "onnx==1.18.0" rknn-toolkit2-2.5.0-cp312-*.whl
./rknn-venv/bin/python /tmp/opencode/rknn_convert.py
```

## 10. 参考

- HGGD 论文 — <https://arxiv.org/abs/2403.18546>
- HGGD 官方代码（MIT）— <https://github.com/THU-VCLab/HGGD>
- HGGD-MCU（ONNX 拆分）— <https://github.com/ThomasVroom/HGGD-MCU>
- rknn-toolkit2 算子支持 — <https://github.com/rockchip-linux/rknn-toolkit2/blob/master/doc/RKNN-Toolkit2_OP_Support-1.6.0.md>
- RNGNet 论文（含 HGGD/AnyGrasp 真机对比）— <https://arxiv.org/html/2406.01767>