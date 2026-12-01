# calibration —— 双目采集与标定

## 硬件与标定板

- 相机：`/dev/video0`，左右拼接 `1280×480`（每目 640×480）
- 标定板：显示器全屏显示 `calibration_code/R-C.jpg`
- 棋盘格：14×12 方格 → **13×11 内角点**
- 方格边长：**22.0 mm**

## 采集 + 标定

```bash
python3 calibration/capture_and_calibrate.py
```

操作：

1. 把显示器上的棋盘格面向双目相机；
2. 缓慢移动/倾斜棋盘格，覆盖画面各个区域；
3. 按 `Q` 或 `ESC` 结束采集；
4. 脚本自动标定并输出到 `calibration/stereo_capture_01/`。

输出：

```text
stereo_capture_01/
├── left/                 # 采集的左目图
├── right/                # 采集的右目图
├── debug/                # 角点检测调试图
├── calibration_result.json
├── calibration_result.txt
├── verify_rectified.jpg  # 校正后左右目
└── verify_depth.jpg      # 验证深度图
```

## 把新参数同步到测量代码

重新标定后，把 `stereo_capture_01/calibration_result.json` 里的
`K/D/R/T` 更新到：

```text
depth/camera_config.py
bm_distance/camera_config.py
calibration/camera_config.py
```

三个文件里的参数应保持一致。

## 已有标定结果

`calibration/results/` 里保存了当前标定：

```text
calibration_result.json
calibration_result.txt
verify_rectified.jpg
verify_depth.jpg
```

## 640×480 → 3840×1080

标定在 640×480 下完成。切到 1920×1080 单目（3840×1080 拼接）时：

- 内参按统一比例 **3.0** 缩放，不能用 `(3, 2.25)`；
- 纵向主点有裁切偏移：`v_640 ≈ v_1920/3 + 72.7`；
- 深度公式的 `f` 取 `stereoRectify(alpha=0)` 的 `P1[0,0]`。

细节和完整矩阵见 `calibration_params.md`。