"""Smoke-test feature_alignment enabled path without training."""

import argparse
import json
import os
import sys

import torch


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from loss.resdis_loss import build_resdis_loss
from model.build_model import build_stereo_baseline
from utils.checkpoint import load_model_weights_only
from utils.diagnostic_dataset import build_diagnostic_config, build_diagnostic_dataset


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def _batch_to_device(batch, device):
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return {k: (v.unsqueeze(0) if torch.is_tensor(v) else [v]) for k, v in moved.items()}


def _projection_grad_stats(model):
    names = ["rgb_alignment_proj", "nir_alignment_proj"]
    stats = {}
    for name in names:
        module = getattr(model.feature_extractor, name, None)
        grads = []
        if module is not None:
            for p in module.parameters():
                if p.grad is not None:
                    grads.append(float(p.grad.detach().abs().mean().cpu()))
        stats[name] = {
            "has_module": module is not None,
            "grad_tensors": len(grads),
            "grad_abs_mean": float(sum(grads) / max(len(grads), 1)),
        }
    return stats


def parse_args():
    parser = argparse.ArgumentParser(description="Feature alignment smoke test.")
    parser.add_argument("--config", default="config/baseline_hourglass.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", default="diagnostic_all")
    parser.add_argument("--use-all-available", action="store_true")
    parser.add_argument("--max-samples", type=int, default=1)
    parser.add_argument("--output-dir", default="outputs/test_feature_alignment_smoke")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = _abs(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device(args.device)

    default_cfg = build_diagnostic_config(args.config)
    default_model = build_stereo_baseline(default_cfg)
    default_closed = (
        not default_cfg.feature_alignment.enabled
        and getattr(default_model.feature_extractor, "rgb_alignment_proj", None) is None
        and getattr(default_model.feature_extractor, "nir_alignment_proj", None) is None
    )

    cfg = build_diagnostic_config(args.config)
    cfg.feature_alignment.enabled = True
    cfg.feature_alignment.projection_channels = 64
    cfg.feature_alignment.use_l2_norm = True
    cfg.feature_alignment.use_projected_for_matching = True
    cfg.feature_alignment.loss_weight = 0.01
    cfg.feature_alignment.margin = 0.2
    cfg.feature_alignment.negative_offset = 4.0

    model = build_stereo_baseline(cfg).to(device)
    if args.checkpoint:
        load_model_weights_only(_abs(args.checkpoint), model, map_location=device, strict=False)
    model.train()

    _, dataset, _, _, _ = build_diagnostic_dataset(
        args.config,
        split=args.split,
        use_all_available=args.use_all_available or args.split == "diagnostic_all",
        max_samples=max(args.max_samples, 1),
        crop_mode="center",
    )
    batch = _batch_to_device(dataset[0], device)
    out = model(batch["left_rgb"], batch["right_nir"])
    model_outputs = {
        "mode": "baseline",
        "baseline": out,
        "d0": out["disp_pred"],
        "disp_pred": out["disp_pred"],
    }
    loss_fn = build_resdis_loss(cfg).to(device)
    loss_out = loss_fn(model_outputs, batch, mode="baseline")
    model.zero_grad(set_to_none=True)
    loss_out["total_loss"].backward()

    feature_alignment = out.get("feature_alignment", {})
    projected_shapes = {
        "F_L_projected": list(feature_alignment["F_L_projected"].shape)
        if "F_L_projected" in feature_alignment else None,
        "F_R_projected": list(feature_alignment["F_R_projected"].shape)
        if "F_R_projected" in feature_alignment else None,
    }
    grad_stats = _projection_grad_stats(model)
    checks = {
        "default_feature_alignment_closed": default_closed,
        "enabled_forward_meta": bool(feature_alignment.get("enabled", False)),
        "uses_projected_for_matching": bool(feature_alignment.get("use_projected_for_matching", False)),
        "projected_shapes_present": all(v is not None for v in projected_shapes.values()),
        "loss_feature_align_present": loss_out.get("loss_feature_align") is not None,
        "loss_feature_align_finite": torch.isfinite(loss_out["loss_feature_align"]).item(),
        "total_loss_finite": torch.isfinite(loss_out["total_loss"]).item(),
        "projection_grads_present": all(item["grad_tensors"] > 0 for item in grad_stats.values()),
    }
    summary = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "projected_shapes": projected_shapes,
        "loss_feature_align": float(loss_out["loss_feature_align"].detach().cpu()),
        "weighted_loss_feature_align": float(loss_out["weighted_loss_feature_align"].detach().cpu()),
        "projection_grad_stats": grad_stats,
    }
    path = os.path.join(output_dir, "summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
