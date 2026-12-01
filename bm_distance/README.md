# bm_distance —— BM 测距最小示例

用 OpenCV `StereoBM` 做快速测距，适合验证相机和标定是否能出深度。

## 运行

```bash
python3 bm_distance/main.py
```

要求相机在 `/dev/video0` 输出左右拼接的 `1280×480`（左右各 640×480）。

- 窗口 `left` / `right`：左右目
- 窗口 `Deep disp`：视差图
- 在 `Deep disp` 上**左键点击**：终端打印该点到左目原点的距离
- 按 `q` 退出

输出示例：

```text
距离是：0.842 m  (X=12.3 Y=-45.6 Z=840.7 mm)
```

## 说明

- 使用 `camera_config.py` 中 2026-11-27 的标定参数，基线 59.9634 mm。
- 三维点使用**左目相机坐标系**，右目只用于视差匹配。
- BM 比 SGBM 快，但弱纹理/遮挡处空洞更多；正式测量用
  `depth/mono_fusion.py` 或 `depth/pointcloud_3d.py`。