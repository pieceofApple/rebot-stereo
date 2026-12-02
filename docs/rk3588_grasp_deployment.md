# 在 RK3588 上部署抓取模型：可行性、算子约束与推荐架构

> 目标平台：RK3588 / RK3588S（4×A76 + 4×A55，Mali-G610，NPU 6 TOPS INT8，8/16 GB LPDDR5）
> 对照平台：Ryzen 8845HS + Radeon 780M（当前开发机，无 CUDA）
> 机械臂：reBot Arm B601-DM，夹爪 0–100 mm，腕部 eye-in-hand 相机

## 0. 结论

1. **AnyGrasp 不能部署到 RK3588**：核心推理是 x86_64 闭源 `.so`，依赖
   MinkowskiEngine 稀疏卷积，权重与机器特征 ID 绑定，没有源码可移植。不是"难"，是"不可能"。
2. **graspnet-baseline 不能直接转 RKNN**：`pointnet2` / `knn` 是 CUDA 自定义算子，
   ONNX 导出就断。要做需要像 GraspNet-Edge 那样把算子改写成纯 PyTorch + 稠密卷积，
   再重新导出、量化、验精度——工作量以月计，且 INT8 后精度未知。
3. **RK3588 上可行的路线是"2.5D / 稠密热力图"抓取**：
   NPU 跑 YOLO 分割 + 抓取热力图网络（角度、宽度、质量），CPU 跑点云几何与碰撞。
   这条路 1–2 周能出原型，覆盖俯抓和大部分桌面物体。
4. **建议同时把深度源换成 Gemini 2**：它自带 MX6600 ASIC，深度在相机内算完，
   RK3588 只读 UVC 图像。被动双目 SGBM 在 RK3588 上要吃掉 40–80 ms 的 CPU，
   而且弱纹理处空洞更多。这一项对"可靠"的提升大于换抓取模型。

## 1. 为什么 CUDA 模型搬不过去

不是"CUDA 快慢"的问题，是**模型图里存在 NPU 没有对应实现的算子**。

| 模型 | 卡点 | RKNN 现状 |
|---|---|---|
| AnyGrasp | `gsnet.so` 闭源 x86_64；MinkowskiEngine 稀疏卷积 | 无源码，无法转换 |
| graspnet-baseline | pointnet2 的 `ball_query` / `group` / `three_nn`；knn CUDA 算子 | ONNX 导出即失败 |
| GSNet / RNGNet / EconomicGrasp | MinkowskiEngine 稀疏卷积 | 无 NPU 映射 |
| Contact-GraspNet | TF 版 pointnet2 自定义算子 | 同上 |
| GraspGen | `spconv-cu120` | 无 CPU/ARM 构建 |

RKNN-Toolkit2 的已知限制（v1.6–v2.5）：

- `GatherND` 不支持，`Gather` 支持但对动态索引很挑；
- `NonMaxSuppression` 不支持（后处理必须放 CPU）；
- `TopK` 旧版不支持，v2.5.0 起可回退 CPU；
- `NonZero` 不支持，遇到直接把图判成动态图；
- **6 维张量不支持，绝大多数算子只吃 4 维**；
- 动态 shape 只能"枚举几组固定 shape"模拟，不能真动态；
- 量化以 INT8 为主，回归头（角度、宽度、分数）对量化误差敏感。

结论：**凡是带"点云采样/分组/动态索引"的网络，都不适合 RKNN**。
硬件加速器擅长的是规则卷积；点云网络的瓶颈是随机访存，不是算力。

一个反例佐证：GraspNet 在 RTX 3090 上 85 ms，在 Jetson TX2 上 425 ms，
而 GSNet 在 TX2 上直接跑不起来（见 E3GNet 论文 Table II）。
也就是说，即使有 CUDA，"点云 6-DoF"在边缘设备上也很吃力。

## 2. 逐模型 RK3588 可行性

| 方案 | 能否上 RK3588 | 方式 | 工作量 | 风险 |
|---|---|---|---|---|
| AnyGrasp | ❌ | 无 | — | 闭源 + 许可绑定 |
| graspnet-baseline 原版 | ❌ | 无 | — | CUDA 算子 |
| GraspNet-Edge 改写版 | ⚠️ 可能 | 纯 PyTorch 算子 + 1D→2D 卷积 + ONNX | 4–8 周 | 量化掉点、算子回退 CPU |
| E3GNet 类热力图 6-DoF | ✅ 较可行 | 稠密 2D 热力图，ONNX→RKNN | 3–6 周（含训练） | 需重新训练/找权重 |
| GPD | ✅ | aarch64 编译 PCL/OpenCV，**纯 CPU** | 2–3 周 | 依赖老、单帧数秒 |
| GR-ConvNet / GG-CNN | ✅ 最可行 | 普通 CNN，416×416，INT8 | 1–2 周 | 只有俯抓（4-DoF） |
| 现有解析式俯抓 | ✅ | 纯 CPU | 已有 | 场景受限 |
| YOLO11n-seg | ✅ | Ultralytics 官方 `format=rknn` | 1–3 天 | 无 |
| Depth Anything V2 | ⚠️ | ViT 可转，但量化掉点明显 | 1–2 周 | 精度/速度都不划算 |

## 3. 推荐架构（NPU + CPU 分工）

```text
        ┌─────────────── RK3588 ───────────────┐
Gemini 2│ USB3 UVC                              │
深度/RGB├─► RGA 缩放/letterbox ─► NPU core0-2   │
        │                        ├ YOLO11n-seg  │  ~25–40 ms
        │                        └ 抓取热力图网 │  ~8–15 ms
        │                              │        │
        │    depth ──────────────┐     │        │
        │                        ▼     ▼        │
        │               CPU (A76×4) 后处理       │
        │   点云 → 实例聚类 → OBB/法向 → 候选 →   │  ~30–50 ms
        │   碰撞检查 → 逆解 → 轨迹               │
        └───────────────────┬───────────────────┘
                            ▼
                     CAN 1Mbps → B601-DM
```

延迟预算（估算，需实测）：

| 环节 | Gemini 2 + 2.5D | 被动双目 + 2.5D |
|---|---:|---:|
| 深度获取 | 0（相机内 ASIC） | 40–80 ms（SGBM） |
| YOLO11n-seg 640 INT8 | 25–40 ms | 25–40 ms |
| 抓取热力图 416 INT8 | 8–15 ms | 8–15 ms |
| 点云 + 聚类 + OBB | 20–35 ms | 20–35 ms |
| 碰撞 + 逆解 | 10–20 ms | 10–20 ms |
| **合计** | **~65–110 ms（9–15 fps）** | **~105–190 ms（5–9 fps）** |

抓取是准静态任务，5–10 fps 完全够用，不需要 30 fps。

### 为什么是"2.5D"而不是 6-DoF

- 2.5D：网络只在图像平面输出（抓取点、角度、宽度、质量），深度提供 Z，
  法向提供接近方向。**输出是稠密的 2D 张量，NPU 最擅长**。
- 6-DoF 点云网络：输出依赖不规则邻域聚合，NPU 最不擅长。
- 对本平台（俯视 eye-in-hand + 平行夹爪），2.5D 已能覆盖大部分桌面物体；
  侧抓/斜抓再用几何法向补，而不是靠网络回归。

## 4. 三条落地路线

### 路线 A（推荐，1–2 周）：2.5D 抓取

1. YOLO11n-seg 导出 RKNN（官方 Ultralytics `format="rknn"`，INT8，固定 640）；
2. 抓取网络选 GR-ConvNet（416×416，输出质量/角度 cos2θ,sin2θ/宽度），
   ONNX → RKNN，用真实场景 200–300 张图做量化校准；
3. CPU：深度 → 点云 → 每实例 OBB（短轴=宽度、长轴=偏航）→ 顶面 Z；
4. 后处理（NMS、top-k）放 CPU，RKNN 不做 NMS；
5. 失败重抓：±3 mm / ±5°，抬升 5 cm 校验。

覆盖：俯抓、20–90 mm、哑光、孤立或轻堆叠。
预估首抓 75–85%，加一次重抓 ~90%。

### 路线 B（3–6 周）：热力图式 6-DoF（E3GNet 思路）

- 输入 RGB-D，输出分层热力图 + 角度/宽度/深度偏移；
- 全稠密卷积，无 pointnet2，天然适配 NPU；
- 论文在 Xavier NX 上 127 ms、真机 94%；RK3588 INT8 预计 80–150 ms；
- 需要自己训练或找开源权重，数据是最大成本。

### 路线 C（不推荐）：移植 GraspNet-Edge

- 有先例：把 pointnet2 的 CUDA 算子用纯 PyTorch 重写、1D 卷积换 2D，
  成功导出 ONNX（原项目针对 Horizon X5 RDK）；
- 但换到 RKNN 还要过量化、算子回退、精度验证三关；
- 4–8 周起步，收益不如路线 B。

### 如果一定要 AnyGrasp 的体验

选 **Jetson Orin Nano / Orin NX**（aarch64 CUDA，AnyGrasp 2026 年 7 月起有 aarch64 分支），
或者 x86 + 千兆网把点云发给带 GPU 的主机。
RK3588 这条路走不通，不要在这上面投入时间。

## 5. 量化与导出注意事项

1. **导出在 x86 上做**：`rknn-toolkit2` 只跑 x86_64，板端只装 `rknn-toolkit-lite2` / `librknnrt.so`。
2. **固定 shape**：抓取网络固定 416×416 或 640×640，别用动态输入。
3. **角度用 cos2θ / sin2θ**，不要回归 θ（±π 不连续，量化后跳变）。
4. **量化校准集用真实深度图**，不要用合成图；`w8a8`，200–300 张。
5. **NMS / top-k / 排序全部放 CPU**，RKNN 不支持。
6. **零拷贝**：用 RGA 做 resize/色彩转换，避免 CPU memcpy；
   摄像头走 V4L2 + DMA-BUF。
7. **逐层比对**：ONNX 与 RKNN 输出做余弦相似度/最大绝对误差，回归头误差 >5% 就考虑混合精度。
8. **不要量化单目深度先验**：ViT + 逆深度回归，INT8 掉点明显，且抓取用不到它。

## 6. 其他平台事项

- **ROS 2**：RK3588 跑 Ubuntu 22.04/24.04 arm64 + Jazzy 没问题；
  MoveIt 规划是 CPU 任务，单次 10–50 ms，可接受。
- **CAN**：B601-DM 走 1 Mbps CAN，用 USB-CAN（`gs_usb`/CANable）→ `socketcan`；
  控制环建议放 MCU 或独立线程，别和感知抢 A76。
- **仿真**：Isaac Sim / Gazebo GUI 不要放板上，留在 x86，通过 ROS 2 通信。
- **散热**：RK3588 满负荷 NPU+CPU 需要散热片/风扇，否则降频。

## 7. 深度源：Gemini 2 的价值

| 项 | 被动双目（现状） | Gemini 2 |
|---|---|---|
| 原理 | SGBM + 单目补洞 | 主动红外结构光 + MX6600 ASIC |
| 深度范围 | 0.26–3 m（受视差范围限制） | 0.15–10 m，理想 0.2–5 m |
| 分辨率 | 1920×1080/眼 | 1280×800@30 |
| 基线 | 60 mm | 50 mm |
| 精度 | 1 px ≈ 3.7 mm @0.5 m | ≤2% @2 m |
| 宿主算力 | 40–80 ms CPU | ~0（相机内） |
| 弱纹理/白墙 | 空洞 | 明显更好 |
| 接口 | UVC 拼接图 | USB 3.0 UVC，硬件 D2C |

**结论：RK3588 上强烈建议用 Gemini 2 作为抓取深度源**，被动双目保留做远距离测距/校验。
仓库里已经有 Gemini 2 的安装架和 URDF，机械上不用重做。

## 8. 验收清单

- [ ] YOLO11n-seg RKNN 与 ONNX 输出一致（mAP 掉点 <1%）
- [ ] 抓取网络 RKNN 角度误差 <3°，宽度误差 <3 mm
- [ ] 端到端延迟 <150 ms（Gemini 2）/ <200 ms（被动双目）
- [ ] 20 物体集 top-1 有效率 ≥80%
- [ ] 首抓成功率 ≥75%，两次 ≥85%
- [ ] 连续 100 次抓取无内存泄漏、无 NPU 掉核
- [ ] 板端温度 <75°C，无降频

## 9. 参考

- RKNN-Toolkit2 算子支持 — <https://github.com/rockchip-linux/rknn-toolkit2/blob/master/doc/RKNN-Toolkit2_OP_Support-1.6.0.md>
- Ultralytics RKNN 导出 — <https://docs.ultralytics.com/integrations/rockchip-rknn>
- GraspNet-Edge（纯 PyTorch 重写 pointnet2 + ONNX）— <https://github.com/786739982/GraspNet-Edge>
- E3GNet（边缘 6-DoF 热力图，94%）— <https://arxiv.org/abs/2410.22980>
- Gemini 2 规格 — <https://www.orbbec.com/products/stereo-vision-camera/gemini-2/>
- AnyGrasp SDK（许可/平台）— <https://github.com/graspnet/anygrasp_sdk>