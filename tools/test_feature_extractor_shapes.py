"""Shape, initialization, dual-BN, and backward checks for cross-modal V2."""

import argparse
import json
import os
import sys

import torch


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from cost_volume.gwc_volume import GWCVolumeBuilder
from feature.cross_modal_resnet34_fpn import RGBNIRCrossModalFeatureExtractorV2, DualBNBasicBlock
from utils.config import build_config


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def _has_grad(module):
    return any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        for p in module.parameters()
    )


def _first_dual_block(model):
    for module in model.modules():
        if isinstance(module, DualBNBasicBlock):
            return module
    raise RuntimeError("No DualBNBasicBlock found")


def parse_args():
    parser = argparse.ArgumentParser(description="Test cross-modal feature extractor V2.")
    parser.add_argument("--config", default="config/baseline_cross_modal_resnet34_fpn.yaml")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=1224)
    parser.add_argument("--output-dir", default="outputs/test_feature_extractor_shapes")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(_abs(args.output_dir), exist_ok=True)
    cfg = build_config(args.config)
    ex_cfg = cfg.feature_extractor
    fpn_cfg = ex_cfg.fpn
    align_cfg = ex_cfg.alignment
    model = RGBNIRCrossModalFeatureExtractorV2(
        weight_path=cfg.feature.pretrained_weight_path,
        fpn_channels=fpn_cfg.out_channels,
        align_channels=align_cfg.align_channels,
        gwc_groups=cfg.cost_volume.num_groups,
        use_layer4=ex_cfg.backbone.use_layer4,
        share_fpn=fpn_cfg.share_fpn,
        fpn_norm=fpn_cfg.norm,
        fpn_upsample_mode=fpn_cfg.upsample_mode,
        alignment_enabled=align_cfg.enabled,
        alignment_use_l2=align_cfg.use_l2_norm,
        share_projection=align_cfg.share_projection,
        use_channel_gate=align_cfg.use_channel_gate,
        use_spatial_gate=align_cfg.use_spatial_gate,
        gate_init=align_cfg.gate_init,
        use_projected_for_matching=align_cfg.use_projected_for_gwc,
    ).to(args.device)
    device = torch.device(args.device)
    rgb = torch.randn(args.batch_size, 3, args.height, args.width, device=device)
    nir = torch.randn(args.batch_size, 1, args.height, args.width, device=device)

    model.eval()
    with torch.no_grad():
        pre_rgb, pre_nir = model(rgb, nir)
        feat_rgb, feat_nir, meta = model.get_alignment_features(pre_rgb, pre_nir)
        gwc = GWCVolumeBuilder(
            max_disp=cfg.geometry.max_disp,
            feature_scale=cfg.geometry.feature_scale,
            num_groups=cfg.cost_volume.num_groups,
        )(feat_rgb, feat_nir)

    expected_nir = model.nir_conv1_expected_from_rgb_mean()
    max_abs_diff = float((model.nir_conv1.weight.detach() - expected_nir).abs().max().cpu())

    block = _first_dual_block(model)
    conv_shared = block.conv1 is block.conv1 and block.conv2 is block.conv2
    bn_separate = (
        block.bn1_rgb is not block.bn1_nir
        and block.bn2_rgb is not block.bn2_nir
        and block.bn1_rgb.running_mean.data_ptr() != block.bn1_nir.running_mean.data_ptr()
    )

    model.train()
    block = _first_dual_block(model)
    rgb_before = block.bn1_rgb.running_mean.detach().clone()
    nir_before = block.bn1_nir.running_mean.detach().clone()
    _ = model.layer1(model._stem(rgb, "rgb"), "rgb")
    rgb_after_rgb = block.bn1_rgb.running_mean.detach().clone()
    nir_after_rgb = block.bn1_nir.running_mean.detach().clone()
    _ = model.layer1(model._stem(nir, "nir"), "nir")
    rgb_after_nir = block.bn1_rgb.running_mean.detach().clone()
    nir_after_nir = block.bn1_nir.running_mean.detach().clone()

    model.zero_grad(set_to_none=True)
    pre_rgb, pre_nir = model(rgb, nir)
    feat_rgb, feat_nir, _ = model.get_alignment_features(pre_rgb, pre_nir)
    loss = feat_rgb.mean() + feat_nir.mean() + (feat_rgb * feat_nir).mean()
    loss.backward()

    checks = {
        "rgb_input_ok": list(rgb.shape) == [args.batch_size, 3, args.height, args.width],
        "nir_input_ok": list(nir.shape) == [args.batch_size, 1, args.height, args.width],
        "rgb_feature_shape_ok": list(feat_rgb.shape) == [args.batch_size, align_cfg.align_channels, args.height // 4, args.width // 4],
        "nir_feature_shape_ok": list(feat_nir.shape) == [args.batch_size, align_cfg.align_channels, args.height // 4, args.width // 4],
        "align_channels_divisible_by_groups": align_cfg.align_channels % cfg.cost_volume.num_groups == 0,
        "gwc_cost_shape_ok": list(gwc.shape[:3]) == [args.batch_size, cfg.cost_volume.num_groups, cfg.geometry.max_disp // cfg.geometry.feature_scale],
        "nir_conv1_init_from_rgb_mean": max_abs_diff < 1e-6,
        "conv_shared": conv_shared,
        "bn_separate": bn_separate,
        "rgb_bn_updated_only_on_rgb_forward": (
            not torch.equal(rgb_before, rgb_after_rgb)
            and torch.equal(nir_before, nir_after_rgb)
        ),
        "nir_bn_updated_only_on_nir_forward": (
            torch.equal(rgb_after_rgb, rgb_after_nir)
            and not torch.equal(nir_after_rgb, nir_after_nir)
        ),
        "rgb_stem_has_grad": model.rgb_conv1.weight.grad is not None,
        "nir_stem_has_grad": model.nir_conv1.weight.grad is not None,
        "shared_conv_has_grad": block.conv1.weight.grad is not None,
        "fpn_has_grad": _has_grad(model.rgb_fpn),
        "alignment_head_has_grad": _has_grad(model.alignment_head),
        "has_nan": any(torch.isnan(p).any().item() for p in model.parameters()),
        "has_inf": any(torch.isinf(p).any().item() for p in model.parameters()),
    }
    status_ok = all(
        value for key, value in checks.items()
        if key not in ("has_nan", "has_inf")
    ) and not checks["has_nan"] and not checks["has_inf"]
    summary = {
        "status": "PASS" if status_ok else "FAIL",
        "rgb_feature_shape": list(feat_rgb.shape),
        "nir_feature_shape": list(feat_nir.shape),
        "rgb_1_4_shape": list(model.last_features["rgb_multi"]["1/4"].shape),
        "rgb_1_8_shape": list(model.last_features["rgb_multi"]["1/8"].shape),
        "rgb_1_16_shape": list(model.last_features["rgb_multi"]["1/16"].shape),
        "nir_1_4_shape": list(model.last_features["nir_multi"]["1/4"].shape),
        "nir_1_8_shape": list(model.last_features["nir_multi"]["1/8"].shape),
        "nir_1_16_shape": list(model.last_features["nir_multi"]["1/16"].shape),
        "gwc_cost_shape": list(gwc.shape),
        "align_channels_divisible_by_groups": checks["align_channels_divisible_by_groups"],
        "nir_conv1_init_from_rgb_mean": checks["nir_conv1_init_from_rgb_mean"],
        "max_abs_diff": max_abs_diff,
        "dual_bn": {
            "conv_shared": checks["conv_shared"],
            "bn_separate": checks["bn_separate"],
            "rgb_bn_updated_only_on_rgb_forward": checks["rgb_bn_updated_only_on_rgb_forward"],
            "nir_bn_updated_only_on_nir_forward": checks["nir_bn_updated_only_on_nir_forward"],
        },
        "backward": {
            "rgb_stem_has_grad": checks["rgb_stem_has_grad"],
            "nir_stem_has_grad": checks["nir_stem_has_grad"],
            "shared_conv_has_grad": checks["shared_conv_has_grad"],
            "fpn_has_grad": checks["fpn_has_grad"],
            "alignment_head_has_grad": checks["alignment_head_has_grad"],
            "has_nan": checks["has_nan"],
            "has_inf": checks["has_inf"],
        },
        "checks": checks,
    }
    path = os.path.join(_abs(args.output_dir), "summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
