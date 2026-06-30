"""Real-sample forward/backward smoke test for cross-modal backbone V2."""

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
from utils.config import build_config
from utils.diagnostic_dataset import build_diagnostic_dataset


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def _batch_to_device(sample, device):
    batch = {}
    for key, value in sample.items():
        if torch.is_tensor(value):
            batch[key] = value.unsqueeze(0).to(device)
        else:
            batch[key] = [value]
    return batch


def parse_args():
    parser = argparse.ArgumentParser(description="Cross-modal backbone real-data smoke test.")
    parser.add_argument("--config", default="config/baseline_cross_modal_resnet34_fpn.yaml")
    parser.add_argument("--split", default="diagnostic_all")
    parser.add_argument("--use-all-available", action="store_true")
    parser.add_argument("--max-samples", type=int, default=2)
    parser.add_argument("--output-dir", default="outputs/test_cross_modal_backbone_smoke")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = _abs(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device(args.device)
    cfg = build_config(args.config)
    _, dataset, ids, _, _ = build_diagnostic_dataset(
        args.config,
        split=args.split,
        use_all_available=args.use_all_available or args.split == "diagnostic_all",
        max_samples=max(args.max_samples, 1),
        crop_mode="center",
    )
    model = build_stereo_baseline(cfg).to(device)
    loss_fn = build_resdis_loss(cfg).to(device)
    model.train()
    samples = min(args.max_samples, len(dataset))
    losses = []
    shapes = []
    for index in range(samples):
        batch = _batch_to_device(dataset[index], device)
        out = model(batch["left_rgb"], batch["right_nir"])
        model_outputs = {
            "mode": "baseline",
            "baseline": out,
            "d0": out["disp_pred"],
            "disp_pred": out["disp_pred"],
        }
        loss_out = loss_fn(model_outputs, batch, mode="baseline")
        model.zero_grad(set_to_none=True)
        loss_out["total_loss"].backward()
        losses.append(float(loss_out["total_loss"].detach().cpu()))
        shapes.append({
            "sample_id": ids[index],
            "disp_pred": list(out["disp_pred"].shape),
            "disp_low": list(out["disp_low"].shape),
            "gwc_volume": list(out["gwc_volume"].shape),
            "cost": list(out["cost"].shape),
            "prob": list(out["prob"].shape),
            "F_L": list(out["F_L"].shape),
            "F_R": list(out["F_R"].shape),
            "has_features_dict": "features" in out,
            "feature_alignment_loss": (
                float(loss_out["loss_feature_align"].detach().cpu())
                if loss_out.get("loss_feature_align") is not None else None
            ),
        })
    grad_ok = any(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters() if p.requires_grad
    )
    checks = {
        "dataset_read": len(dataset) >= samples and samples > 0,
        "baseline_forward": all(shape["disp_pred"][1:] == [cfg.dataset.crop_height, cfg.dataset.crop_width] for shape in shapes),
        "gwc_forward": all(len(shape["gwc_volume"]) == 5 for shape in shapes),
        "hourglass_forward": all(len(shape["cost"]) == 4 for shape in shapes),
        "softargmin_forward": all(len(shape["prob"]) == 4 and len(shape["disp_low"]) == 3 for shape in shapes),
        "loss_finite": all(torch.isfinite(torch.tensor(value)).item() for value in losses),
        "feature_alignment_loss_computed": all(shape["feature_alignment_loss"] is not None for shape in shapes),
        "backward": grad_ok,
        "disp_shape_correct": all(shape["disp_pred"] == [1, cfg.dataset.crop_height, cfg.dataset.crop_width] for shape in shapes),
    }
    summary = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "samples": samples,
        "losses": losses,
        "shapes": shapes,
    }
    path = os.path.join(output_dir, "summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
