"""Diagnose RGB/NIR feature distributions and NIR branch health."""

import argparse
import os
import sys

import cv2
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.feature_diagnostics_common import (
    FeatureStatsAccumulator, gradient_magnitude, joint_pca_images, load_context,
    save_json, save_scalar_image,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/baseline_hourglass.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val",
                        choices=["train", "val", "diagnostic_all"])
    parser.add_argument("--output_dir", default="outputs/feature_statistics")
    parser.add_argument("--num_samples", type=int, default=0)
    parser.add_argument("--num_visualizations", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def save_visualization(output_dir, sample_id, sample, feature_left, feature_right):
    target = os.path.join(output_dir, "visualizations", sample_id.replace("/", "__"))
    os.makedirs(target, exist_ok=True)
    left = (sample["left_rgb"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    right = (sample["right_nir"][0].numpy() * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(target, "raw_left_rgb.png"), cv2.cvtColor(left, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(target, "raw_right_nir.png"), right)
    pca_left, pca_right = joint_pca_images(feature_left, feature_right)
    cv2.imwrite(os.path.join(target, "joint_pca_F_L.png"), cv2.cvtColor(pca_left, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(target, "joint_pca_F_R.png"), cv2.cvtColor(pca_right, cv2.COLOR_RGB2BGR))
    left_grad = gradient_magnitude(feature_left[0].numpy())
    right_grad = gradient_magnitude(feature_right[0].numpy())
    raw_right_small = cv2.resize(sample["right_nir"][0].numpy(), (right_grad.shape[1], right_grad.shape[0]))
    raw_right_grad = gradient_magnitude(raw_right_small)
    save_scalar_image(os.path.join(target, "F_L_feature_gradient.png"), left_grad)
    save_scalar_image(os.path.join(target, "F_R_feature_gradient.png"), right_grad)
    save_scalar_image(os.path.join(target, "NIR_raw_gradient.png"), raw_right_grad)
    return {
        "nir_raw_vs_F_R_gradient_correlation": float(np.corrcoef(raw_right_grad.reshape(-1), right_grad.reshape(-1))[0, 1]),
        "F_L_gradient_mean": float(left_grad.mean()),
        "F_R_gradient_mean": float(right_grad.mean()),
        "nir_raw_gradient_mean": float(raw_right_grad.mean()),
    }


def main():
    args = parse_args()
    config = os.path.abspath(args.config)
    checkpoint_path = os.path.abspath(args.checkpoint)
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device
    ))
    cfg, samples, ids, model, checkpoint = load_context(
        config, checkpoint_path, args.split, args.num_samples, args.seed
    )
    model = model.to(device)
    left_stats, right_stats = FeatureStatsAccumulator(), FeatureStatsAccumulator()
    visual_metrics = []
    input_ranges = {"left_min": [], "left_max": [], "right_min": [], "right_max": []}
    with torch.no_grad():
        for index, (sample, sample_id) in enumerate(zip(samples, ids)):
            left = sample["left_rgb"].unsqueeze(0).to(device)
            right = sample["right_nir"].unsqueeze(0).to(device)
            feature_left, feature_right = model.feature_extractor(left, right)
            left_stats.update(feature_left)
            right_stats.update(feature_right)
            input_ranges["left_min"].append(float(left.min()))
            input_ranges["left_max"].append(float(left.max()))
            input_ranges["right_min"].append(float(right.min()))
            input_ranges["right_max"].append(float(right.max()))
            if index < args.num_visualizations:
                visual_metrics.append(save_visualization(
                    output_dir, sample_id, sample, feature_left.cpu(), feature_right.cpu()
                ))
    left_summary = left_stats.summary()
    right_summary = right_stats.summary()
    std_ratio = right_summary["global"]["std"] / max(left_summary["global"]["std"], 1e-8)
    norm_gap = abs(right_summary["l2_norm"]["mean"] - left_summary["l2_norm"]["mean"])
    low_variance_ratio_left = float(np.mean(np.asarray(left_summary["channel_std"]) < 1e-3))
    low_variance_ratio_right = float(np.mean(np.asarray(right_summary["channel_std"]) < 1e-3))
    if right_summary["nan_count"] or right_summary["inf_count"]:
        nir_health = "UNHEALTHY_NONFINITE"
    elif std_ratio < 0.6 or low_variance_ratio_right > low_variance_ratio_left + 0.2:
        nir_health = "POSSIBLE_NIR_FEATURE_COLLAPSE"
    else:
        nir_health = "NIR_BRANCH_STATISTICALLY_HEALTHY"
    summary = {
        "config": config, "checkpoint": checkpoint_path, "checkpoint_epoch": checkpoint.get("epoch"),
        "split": args.split, "samples": len(samples),
        "input_preprocessing_evidence": {
            "dataset_code": "data/dataset.py loads RGB and grayscale NIR then divides by 255; no RGB mean/std is applied.",
            "observed_ranges": {key: {"min": min(value), "max": max(value)} for key, value in input_ranges.items()},
        },
        "F_L": left_summary, "F_R": right_summary,
        "comparison": {
            "F_R_to_F_L_global_std_ratio": std_ratio,
            "L2_norm_mean_gap": norm_gap,
            "F_L_low_variance_channel_ratio": low_variance_ratio_left,
            "F_R_low_variance_channel_ratio": low_variance_ratio_right,
            "L2_normalization_active": (
                left_summary["l2_norm_max_abs_deviation_from_1"] < 1e-4
                and right_summary["l2_norm_max_abs_deviation_from_1"] < 1e-4
            ),
            "visual_gradient_metrics": visual_metrics,
        },
        "notes": [
            "Global mean/std/min/max and channel moments are exact streaming statistics.",
            "Distribution quantiles use bounded samples to keep full-split memory stable.",
        ],
        "judgment": {
            "rgb_branch": "HEALTHY" if left_summary["nan_count"] == 0 and left_summary["inf_count"] == 0 else "UNHEALTHY",
            "nir_branch": nir_health,
            "same_feature_magnitude": norm_gap < 1e-3,
            "supports_modality_misalignment": "REQUIRES_SIMILARITY_DIAGNOSIS",
        },
    }
    save_json(os.path.join(output_dir, "summary.json"), summary)
    with open(os.path.join(output_dir, "report.md"), "w", encoding="utf-8") as handle:
        handle.write("# Feature Statistics Diagnosis\n\n")
        handle.write(f"- RGB branch: **{summary['judgment']['rgb_branch']}**\n")
        handle.write(f"- NIR branch: **{nir_health}**\n")
        handle.write(f"- F_R/F_L global std ratio: {std_ratio:.4f}\n")
        handle.write(f"- L2 normalization active: {summary['comparison']['L2_normalization_active']}\n")
        handle.write("- Modality alignment must be decided together with feature-similarity results.\n")
    print(f"NIR branch: {nir_health}")
    print(f"Summary: {os.path.join(output_dir, 'summary.json')}")


if __name__ == "__main__":
    main()
