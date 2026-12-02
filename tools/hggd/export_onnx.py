#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export HGGD to ONNX (fused + the four split sub-models).

The split form is what the RK3588 pipeline uses:
    resnet -> anchornet -> (CPU 2D decode / region aggregation)
           -> pointnet -> localnet

Usage:
    python3 tools/hggd/export_onnx.py --out tools/hggd/onnx
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from vendor.hggd_models.anchornet import (AnchorGraspNet, AnchorNetOriginal,  # noqa: E402
                                          Backbone)
from vendor.hggd_models.localgraspnet import LocalNetOriginal, PointMultiGraspNet  # noqa: E402
from vendor.hggd_models.pointnet import PointNetfeat  # noqa: E402

FD, RATIO, AK = 128, 8, 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.path.join(HERE, "vendor", "hggd_checkpoint.pth"))
    ap.add_argument("--out", default=os.path.join(HERE, "onnx"))
    ap.add_argument("--width", type=int, default=320, help="model H (image width)")
    ap.add_argument("--height", type=int, default=160, help="model W (image height)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    fused = AnchorNetOriginal(feature_dim=FD, ratio=RATIO, anchor_k=AK,
                              in_dim=4, mode="34")
    fused.load_state_dict(ck["anchor"])
    fused.eval()

    resnet = Backbone(in_dim=4, planes=FD // 16, mode="34")
    anchornet = AnchorGraspNet(feature_dim=FD, ratio=RATIO, anchor_k=AK)
    resnet.load_state_dict(fused.backbone.state_dict())
    anchornet.load_state_dict(
        fused.trconv.state_dict(prefix="trconv.")
        | fused.hmap.state_dict(prefix="hmap.")
        | fused.cls_mask_conv.state_dict(prefix="cls_mask_conv.")
        | fused.theta_offset_conv.state_dict(prefix="theta_offset_conv.")
        | fused.width_offset_conv.state_dict(prefix="width_offset_conv.")
        | fused.depth_offset_conv.state_dict(prefix="depth_offset_conv."))

    ori_local = LocalNetOriginal(info_size=3, k_cls=7 ** 2, feature_len=3)
    ori_local.load_state_dict(ck["local"])
    pointnet = ori_local.pointnet
    localnet = PointMultiGraspNet(info_size=3, k_cls=7 ** 2)
    localnet.load_state_dict({k: v for k, v in ori_local.state_dict().items()
                              if not k.startswith("pointnet.")})
    for m in (resnet, anchornet, pointnet, localnet):
        m.eval()

    x = torch.randn(1, 4, args.width, args.height)
    pc = torch.randn(1, 35, 512)
    info = torch.rand(1, 3)
    with torch.no_grad():
        xs = resnet(x)
        out2d = anchornet(xs)
        f = pointnet(pc)
        out6d = localnet(f, info)

    def export(model, args_, path, inames, onames, dynamic_axes=None):
        torch.onnx.export(model, args_, path, export_params=True, opset_version=11,
                          do_constant_folding=True, dynamo=False,
                          input_names=inames, output_names=onames,
                          dynamic_axes=dynamic_axes)
        print(f"saved {path}  {os.path.getsize(path)/1e6:.1f} MB")

    export(fused, (x,), os.path.join(args.out, "fused.onnx"), ["rgbd"],
           ["loc_map", "cls_mask", "theta_off", "depth_off", "width_off", "feats"])
    export(resnet, (x,), os.path.join(args.out, "resnet.onnx"), ["rgbd"],
           ["l1", "l2", "l3", "l4", "l5"])
    export(anchornet, (xs,), os.path.join(args.out, "anchornet.onnx"),
           ["l1", "l2", "l3", "l4", "l5"],
           ["loc_map", "cls_mask", "theta_off", "depth_off", "width_off", "feats"])
    export(pointnet, (pc,), os.path.join(args.out, "pointnet.onnx"), ["pc"], ["feat"])
    export(localnet, (f, info), os.path.join(args.out, "localnet.onnx"),
           ["feat", "info"], ["anchor_pred", "offset_pred"])
    print("done")


if __name__ == "__main__":
    main()