# 单目模型

`mono_fusion.py` 默认使用：

```text
depth/models/depth_anything_v2_small.onnx
```

模型不提交到 Git（约 95 MB），下载：

```bash
bash scripts/download_models.sh
```

或手动：

```bash
mkdir -p depth/models
curl -L --fail -o depth/models/depth_anything_v2_small.onnx \
  https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx
```

也兼容文件名含 `midas` 的 MiDaS ONNX，用 `--model` 指定即可。