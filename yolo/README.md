# yolo —— 双目 YOLO 实例分割 + 三维坐标

用 Ultralytics 实例分割模型在左目校正图上做分割，并把掩码内的有效三维点
取中位数，得到相机坐标系下的 `XYZ`。

## 安装

```bash
pip install -r requirements-yolo.txt
```

模型 `yolo11n-seg.pt` 已放在本目录，首次运行不需要联网。

## 运行

从仓库根目录：

```bash
python3 yolo/main.py --device cpu --width 960
```

或：

```bash
cd yolo
python3 main.py --device cpu
```

参数：

```text
--model yolo11n-seg.pt   # 分割权重
--width 960              # 单目处理宽度，16 的倍数
--device cpu             # 有 GPU 可写 0
```

按 `q` / `ESC` 退出。

## 显示

- 彩色区域 + 轮廓：实例掩码
- 十字：掩码二维质心
- `XYZ`：掩码内有效三维点的逐轴中位数，单位米
- 左下角坐标轴：左目光心，X 右、Y 下、Z 前

`XYZ` 是可见表面中心估计，不是被遮挡物体的几何中心。有效点不足时显示
`depth unavailable`。

## 说明

- 复用 `depth/camera_config.py` 的标定。
- 当前权重是 COCO 80 类；要分割特定物体（例如直尺），用 `--model`
  换成自己的分割权重。
- 没有 GPU 时 `--device cpu`，帧率取决于分辨率。