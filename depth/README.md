# depth —— 左目立体 + 单目融合 + 网页测量

所有测量以**左目相机坐标系**为基准。右目只参与视差匹配和左右一致性检查。

## 文件

| 文件 | 说明 |
|---|---|
| `camera_config.py` | 标定参数、分辨率换算、`stereoRectify` 映射、`Q` |
| `mono_fusion.py` | 主程序：SGBM + Depth Anything V2 + fused + 网页/推流 |
| `web_measure.py` | 交互测量服务：点击、两点距离、YOLO/FastSAM 分割、冻结、深度图流 |
| `web_ui.html` | 测量页面（上分割、下深度） |
| `pointcloud_3d.py` | 实时点云 + PLY 导出 |
| `depth_4views.py` | 四视图（左/右/视差/深度） |
| `cloud_utils.py` | 飞点剔除、体素下采样、统计/半径离群点 |
| `mjpeg_stream.py` | 简单 MJPEG 推流 |
| `stereo_fusion.py` | 半视差融合、公共视场掩码 |
| `fused_views.py` | 实验：融合中心视图（默认不用于测量） |
| `main.py` | 旧版多窗口显示 |

## 融合链路

```text
d_stereo = 左目 SGBM + 右目 LR 一致性 + speckle/median
m        = Depth Anything V2 相对逆深度
d_mono   = a*m + b          在 d_stereo 有效像素上稳健拟合
d_fused  = d_stereo（有效处），否则 d_refined
d_refined= d_mono + smooth(d_stereo - d_mono)
```

- `d_stereo`：米制最可信，弱纹理/遮挡处有空洞；
- `d_mono`：连续、轮廓清晰，绝对尺度靠全局拟合；
- `d_fused`：双目有效处直接用 SGBM，空洞用 refined 补；默认方案，
  与 MuJoCo 仿真的 `fusion_mode:=fused` 一致；
- `d_refined`：以 mono 为骨架，只把双目残差的低频部分回灌，
  连续且保留全局米制尺度。

`--sigma` 控制残差平滑尺度，默认 12；越大只保留越低频的校正。

## 运行

### 网页交互测量

```bash
python3 depth/mono_fusion.py --live --web --port 8080
# 类无关分割（未知物体推荐）
python3 depth/mono_fusion.py --live --web --port 8080 --segmenter fastsam
# 或从仓库根目录
bash scripts/run_web.sh
```

浏览器打开 `http://<本机IP>:8080/`。

页面：

- 上：分割图（RGB + 掩码）；`--segmenter fastsam` 为类无关全分割
- 下：深度图（红=近，蓝=远，黑=无效）
- 顶部：`全部 / 分割 / 深度`
- 点击：第 1 次 A，第 2 次 B，自动算三维直线距离
- 直尺校验：冻结 -> 点两个刻度 -> 输入实际 mm
- 深度源：`fused`（默认，双目 + 单目补洞）/ `refined` / `stereo`
- 分割列表：点实例把 A 放到分割中心
- **检测抓取**：冻结当前帧，后台跑 HGGD，显示最高分 6-DoF 抓取
  （score / 宽度 / Z / XYZ / 像素），并在画面上叠加抓取矩形和坐标轴
- **夹爪遮挡**：腕部 eye-in-hand 相机默认屏蔽右下角夹爪区域
  （`--gripper-roi`，默认 `0.50,0.68,1.00,1.00`），并丢弃接触画面
  边缘的分割；网页上可开关和调整。关闭用 `--no-exclude-gripper`
  或 `--no-drop-border`

分割后端：

| `--segmenter` | 说明 |
|---|---|
| `yolo`（默认） | COCO 80 类，只适合已知类别 |
| `fastsam` | 类无关全分割，可列出从未见过的物体 |
| `none` | 关闭分割，只测深度 |

FastSAM 权重默认 `yolo/FastSAM-s.pt`，可用 `--fastsam` 指定；
CPU 端建议 `--yolo-every 6` 以上，避免分割拖慢测量帧率。

### 实时推流 / 录制

```bash
python3 depth/mono_fusion.py --live --stream --port 8080
python3 depth/mono_fusion.py --live --show
python3 depth/mono_fusion.py --live --record output/mono_fusion.mp4
```

### 单帧

```bash
python3 depth/mono_fusion.py \
  --image ../samples/stereo_capture_test.jpg --show
```

### 性能预设

| profile | 分辨率 | 单目 | 帧率* |
|---|---|---:|---:|
| `fast` | 640×360 | 308 | ~13 fps |
| `balanced` | 800×450 | 378 | ~10 fps |
| `quality` | 960×540 | 518 | ~4 fps |

```bash
python3 depth/mono_fusion.py --live --web --profile fast
```

可单独覆盖：

```bash
--width 800
--mono-size 378
--mono-every 2
--threads 12
--sigma 12
```

`--mono-every N`：每 N 帧跑一次单目，其余帧复用上一帧先验。

### 深度图范围

默认 **0.2–1 m**，适合桌面近距离抓取：

```bash
--depth-min 200 --depth-max 1000
```

网页右侧 **深度显示范围** 卡片可以在线修改（单位 m），并带预设
`0.2–1 / 0.15–0.6 / 0.2–3`；改动只影响深度图伪彩色，不改变测量值。
接口：`/api/depth_range?min=200&max=1000`（mm）。

深度图换算：

```text
Z = (Q22·d + Q23) / (Q32·d + Q33)
```

与 `cv2.reprojectImageTo3D` 的 Z 一致。

## 点云

```bash
python3 depth/pointcloud_3d.py
```

输出：

```text
output/cloud_*.ply
output/cloud_*.png
```

保存前会做飞点剔除、体素下采样和统计/半径离群点清理。

环境变量：

```bash
CLOUD_VOXEL_MM=1.0
CLOUD_FLY_REL=0.005
CALIB_V_OFFSET_640=72.7
```

## 四视图

```bash
python3 depth/depth_4views.py
```

## HTTP 接口

```text
GET /api/status
GET /api/measure?u=&v=&source=fused|refined|stereo
GET /api/distance?u1=&v1=&u2=&v2=&source=
GET /api/seg
GET /api/freeze?on=1
GET /api/overlay?on=0
GET /stream
GET /depth?source=fused
GET /snapshot
GET /depth_snapshot?source=fused
```

## 精度

```text
δZ = Z² / (f·B) · δd
```

| 分辨率 | 1 px @ 1 m | 1 px @ 2 m |
|---|---:|---:|
| 640×360 | 44.4 mm | 177.7 mm |
| 800×450 | 35.5 mm | 142.2 mm |
| 960×540 | 29.6 mm | 118.4 mm |

## 注意

- 没有 `cv2.ximgproc` 时，用 `minDisparity=-nd` 的第二个 SGBM 做
  左右一致性检查，结果等价。
- `ultralytics` 导入会把 `cv2.setNumThreads` 改为 1；
  `web_measure.py` 会自动恢复，否则 SGBM/DA2 慢约 4 倍。
- `refined`/`fused` 的补洞区域没有真实视差，抓取/测距优先用 `stereo`。