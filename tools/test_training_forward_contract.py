"""Check baseline V2 training forward/loss tensor contract."""

import argparse
import os
import sys

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from loss.resdis_loss import build_resdis_loss
from model.build_model import build_residual_diffusion_stereo
from tools.pretrain_check_utils import (
    all_finite,
    first_batch,
    scalar,
    shape,
    write_json,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--split-file", required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    cfg, _, batch, data_meta = first_batch(
        args.config,
        args.split_file,
        batch_size=args.batch_size,
        device=args.device,
        preferred_split="train",
        crop_mode="center",
    )
    cfg.train.stage = "baseline"
    cfg.residual_diffusion_stereo.stage = "baseline"
    model = build_residual_diffusion_stereo(cfg).to(args.device)
    model.train()
    loss_fn = build_resdis_loss(cfg)

    outputs = model(batch, mode="baseline")
    loss_out = loss_fn(outputs, batch)
    baseline = outputs["baseline"]
    feats = baseline.get("features", {})

    finite_tensors = [
        batch["left_rgb"], batch["right_nir"], batch["disp_filtered"].float(),
        outputs["d0"], baseline["disp_low"], baseline["gwc_volume"],
        baseline["cost"], baseline["prob"], loss_out["total_loss"],
    ]
    summary = {
        "status": "PASS",
        "data": data_meta,
        "rgb_shape": shape(batch["left_rgb"]),
        "nir_shape": shape(batch["right_nir"]),
        "disp_gt_shape": shape(batch["disp_filtered"]),
        "valid_mask_shape": shape(batch["valid_filtered"]),
        "rgb_aligned_shape": shape(feats.get("rgb_aligned", baseline.get("F_L"))),
        "nir_aligned_shape": shape(feats.get("nir_aligned", baseline.get("F_R"))),
        "gwc_cost_shape": shape(baseline["gwc_volume"]),
        "cost_shape": shape(baseline["cost"]),
        "prob_shape": shape(baseline["prob"]),
        "disp_low_shape": shape(baseline["disp_low"]),
        "disp_pred_shape": shape(outputs["d0"]),
        "loss_total": scalar(loss_out["total_loss"]),
        "loss_base": scalar(loss_out.get("loss_base")),
        "loss_feature_align": scalar(loss_out.get("loss_feature_align")),
        "loss_total_finite": torch.isfinite(loss_out["total_loss"]).item(),
        "loss_disp_finite": torch.isfinite(loss_out["loss_base"]).item(),
        "loss_feature_align_finite": (
            True if loss_out.get("loss_feature_align") is None
            else torch.isfinite(loss_out["loss_feature_align"]).item()
        ),
        "no_nan": all_finite(finite_tensors),
        "no_inf": all_finite(finite_tensors),
        "sample_id": batch.get("sample_id", []),
    }
    expected_groups = int(cfg.cost_volume.num_groups)
    checks = [
        summary["rgb_shape"][1] == 3,
        summary["nir_shape"][1] == 1,
        summary["rgb_aligned_shape"][1] == int(cfg.feature.feature_channels),
        summary["nir_aligned_shape"][1] == int(cfg.feature.feature_channels),
        summary["gwc_cost_shape"][1] == expected_groups,
        summary["loss_total_finite"],
        summary["loss_disp_finite"],
        summary["loss_feature_align_finite"],
        summary["no_nan"],
        summary["no_inf"],
    ]
    if not all(checks):
        summary["status"] = "FAIL"
    write_json(os.path.join(args.output_dir, "summary.json"), summary)
    print(summary)
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
