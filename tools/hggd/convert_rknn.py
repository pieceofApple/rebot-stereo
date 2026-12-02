#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert the HGGD ONNX models to RK3588 .rknn.

Requires Python 3.12 (or 3.10/3.11) + rknn-toolkit2:
    uv venv --python 3.12 .venv-rknn
    uv pip install --python .venv-rknn/bin/python \
      "numpy==1.26.4" "onnx<=1.18.0" "rknn-toolkit2==2.5.0"

Usage:
    # sanity check (no quantisation)
    python convert_rknn.py --onnx-dir onnx --out rknn

    # INT8 with a calibration list (one .npy per line, NCHW 1x4xHxW)
    python convert_rknn.py --onnx-dir onnx --out rknn --calib calib.txt
"""
import argparse
import os


def convert(onnx_path, out_path, target, calib=None, hybrid=False):
    from rknn.api import RKNN
    rk = RKNN(verbose=False)
    try:
        if rk.config(target_platform=target, quantized_dtype="w8a8",
                     optimization_level=3) != 0:
            raise RuntimeError("rknn.config failed")
        if rk.load_onnx(model=onnx_path) != 0:
            raise RuntimeError("load_onnx failed")
        kw = dict(do_quantization=bool(calib))
        if calib:
            kw["dataset"] = calib
        if hybrid:
            kw["auto_hybrid"] = True
        if rk.build(**kw) != 0:
            raise RuntimeError("build failed")
        if rk.export_rknn(out_path) != 0:
            raise RuntimeError("export failed")
        print(f"{os.path.basename(onnx_path):16s} -> {out_path}  "
              f"{os.path.getsize(out_path)/1e6:.2f} MB")
    finally:
        rk.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx-dir", default="onnx")
    ap.add_argument("--out", default="rknn")
    ap.add_argument("--target", default="rk3588")
    ap.add_argument("--calib", default=None,
                    help="dataset.txt for INT8 (NCHW 1x4xHxW .npy files)")
    ap.add_argument("--hybrid", action="store_true",
                    help="keep sensitive layers in float (recommended for the head)")
    ap.add_argument("--only", default=None, help="comma separated model names")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    names = args.only.split(",") if args.only else \
        ["fused", "resnet", "anchornet", "pointnet", "localnet"]
    for n in names:
        src = os.path.join(args.onnx_dir, n + ".onnx")
        if not os.path.exists(src):
            print("skip", src)
            continue
        convert(src, os.path.join(args.out, n + ".rknn"), args.target,
                args.calib, args.hybrid)


if __name__ == "__main__":
    main()