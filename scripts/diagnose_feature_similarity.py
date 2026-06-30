"""Diagnose whether RGB/NIR features separate GT matches from wrong disparities."""

import argparse
import os
import sys

import cv2
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.diffusion.residual_target import mask_aware_downsample_disparity
from scripts.feature_diagnostics_common import (
    gather_correspondence_similarities, grouped_separability, joint_pca_images,
    load_context, make_wrong_offsets, save_histogram, save_json,
    separability_summary,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/baseline_hourglass.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val",
                        choices=["train", "val", "diagnostic_all"])
    parser.add_argument("--output_dir", default="outputs/feature_similarity")
    parser.add_argument("--num_samples", type=int, default=0)
    parser.add_argument("--num_visualizations", type=int, default=3)
    parser.add_argument("--max_points_per_sample", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def disparity_bin(disparity_full):
    for lower, upper in ((0, 16), (16, 32), (32, 64), (64, 128), (128, float("inf"))):
        if lower <= disparity_full < upper:
            return f"[{lower},{'inf' if np.isinf(upper) else upper})"
    return "invalid"


def save_failure_visualization(output_dir, sample, sample_id, feature_left, feature_right, result, scale):
    target = os.path.join(output_dir, "failure_visualizations", sample_id.replace("/", "__"))
    os.makedirs(target, exist_ok=True)
    left = (sample["left_rgb"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    right = (sample["right_nir"][0].numpy() * 255).astype(np.uint8)
    right = cv2.cvtColor(right, cv2.COLOR_GRAY2RGB)
    panel = np.hstack([left, right])
    order = np.argsort(result["margin"])[:min(80, len(result["margin"]))]
    width = left.shape[1]
    for index in order:
        x_left = int(round(result["x_left"][index] * scale))
        y = int(round(result["y"][index] * scale))
        x_right = int(round(result["x_right_pos"][index] * scale)) + width
        color = (255, 0, 0) if result["margin"][index] < 0 else (0, 255, 0)
        cv2.circle(panel, (x_left, y), 2, color, -1)
        cv2.circle(panel, (x_right, y), 2, color, -1)
        cv2.line(panel, (x_left, y), (x_right, y), color, 1)
    cv2.imwrite(os.path.join(target, "failed_correspondences.png"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    pca_left, pca_right = joint_pca_images(feature_left, feature_right)
    cv2.imwrite(os.path.join(target, "joint_pca_F_L.png"), cv2.cvtColor(pca_left, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(target, "joint_pca_F_R.png"), cv2.cvtColor(pca_right, cv2.COLOR_RGB2BGR))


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
    scale = int(cfg.geometry.feature_scale)
    min_valid_ratio = float(cfg.get("residual_target", {}).get("min_valid_ratio", 0.25))
    all_pos, all_neg, records, failures = [], [], [], []
    all_pos_pre, all_neg_pre, all_pos_post, all_neg_post = [], [], [], []

    with torch.no_grad():
        for index, (sample, sample_id) in enumerate(zip(samples, ids)):
            left = sample["left_rgb"].unsqueeze(0).to(device)
            right = sample["right_nir"].unsqueeze(0).to(device)
            feature_left_pre, feature_right_pre = model.feature_extractor(left, right)
            feature_left, feature_right = feature_left_pre, feature_right_pre
            if hasattr(model.feature_extractor, "get_alignment_features"):
                feature_left_post, feature_right_post, align_meta = (
                    model.feature_extractor.get_alignment_features(
                        feature_left_pre, feature_right_pre
                    )
                )
                if align_meta.get("enabled", False):
                    feature_left, feature_right = feature_left_post, feature_right_post
            disp_low, valid_low = mask_aware_downsample_disparity(
                sample["disp_filtered"].unsqueeze(0).to(device),
                sample["valid_filtered"].unsqueeze(0).to(device),
                feature_scale=scale, min_valid_ratio=min_valid_ratio,
            )
            offsets = make_wrong_offsets(disp_low, valid_low, seed=args.seed + index)
            result_pre = gather_correspondence_similarities(
                feature_left_pre, feature_right_pre, disp_low, valid_low, offsets
            )
            result = gather_correspondence_similarities(
                feature_left, feature_right, disp_low, valid_low, offsets
            )
            if len(result["margin"]) > args.max_points_per_sample:
                rng = np.random.default_rng(args.seed + index)
                chosen = rng.choice(len(result["margin"]), args.max_points_per_sample, replace=False)
                result = {key: value[chosen] for key, value in result.items()}
            scene = sample_id.split("/")[0]
            all_pos.extend(result["sim_pos"])
            all_neg.extend(result["sim_neg"])
            all_pos_pre.extend(result_pre["sim_pos"])
            all_neg_pre.extend(result_pre["sim_neg"])
            all_pos_post.extend(result["sim_pos"])
            all_neg_post.extend(result["sim_neg"])
            for bin_name in sorted(set(disparity_bin(value * scale) for value in result["disp_low"])):
                mask = np.array([disparity_bin(value * scale) == bin_name for value in result["disp_low"]])
                records.append({"scene": scene, "disp_range": bin_name,
                                "sim_pos": result["sim_pos"][mask].tolist(),
                                "sim_neg": result["sim_neg"][mask].tolist()})
            mean_margin = float(np.mean(result["margin"])) if len(result["margin"]) else float("-inf")
            failures.append((mean_margin, index, result, feature_left.cpu(), feature_right.cpu()))

    global_summary = separability_summary(all_pos, all_neg)
    pre_summary = separability_summary(all_pos_pre, all_neg_pre)
    post_summary = separability_summary(all_pos_post, all_neg_post)
    save_histogram(os.path.join(output_dir, "similarity_histogram.png"),
                   {"positive": all_pos, "negative": all_neg}, "Positive vs negative cosine similarity", "cosine similarity")
    save_histogram(os.path.join(output_dir, "margin_histogram.png"),
                   {"margin": np.asarray(all_pos) - np.asarray(all_neg)}, "Positive-negative margin", "margin")
    for _, index, result, feature_left, feature_right in sorted(failures)[:args.num_visualizations]:
        save_failure_visualization(output_dir, samples[index], ids[index], feature_left, feature_right, result, scale)

    if global_summary["positive_gt_negative_ratio"] is None:
        judgment = "INCONCLUSIVE_NO_USABLE_POINTS"
    elif global_summary["positive_gt_negative_ratio"] >= 0.70 and global_summary["margin"]["mean"] > 0.05:
        judgment = "FEATURES_MATCHABLE_FOR_DIRECT_GWC"
    elif global_summary["positive_gt_negative_ratio"] <= 0.58 or global_summary["margin"]["mean"] <= 0.02:
        judgment = "FEATURES_POORLY_ALIGNED_FOR_DIRECT_GWC"
    else:
        judgment = "FEATURE_ALIGNMENT_WEAK_OR_SCENE_DEPENDENT"
    summary = {
        "config": config, "checkpoint": checkpoint_path, "checkpoint_epoch": checkpoint.get("epoch"),
        "split": args.split, "samples": len(samples), "feature_scale": scale,
        "global": global_summary, "per_scene": grouped_separability(records, "scene"),
        "pre_align_global": pre_summary,
        "post_align_global": post_summary,
        "feature_source_for_judgment": "post_align_if_available_else_raw",
        "per_disparity_range": grouped_separability(records, "disp_range"),
        "judgment": judgment,
        "notes": ["Positive coordinates use x_right=x_left-disp_gt_low.",
                  "Fractional right coordinates use bilinear sampling.",
                  "Wrong disparities use random signed offsets that keep x_right_neg in bounds."],
    }
    save_json(os.path.join(output_dir, "summary.json"), summary)
    with open(os.path.join(output_dir, "report.md"), "w", encoding="utf-8") as handle:
        handle.write(f"# Feature Similarity Diagnosis\n\n- Judgment: **{judgment}**\n")
        handle.write(f"- Positive > negative: {global_summary['positive_gt_negative_ratio']}\n")
        handle.write(f"- Margin mean: {global_summary['margin']['mean']}\n")
        handle.write(f"- Cohen d: {global_summary['separability_score_cohen_d']}\n")
    print(f"Judgment: {judgment}")
    print(f"Summary: {os.path.join(output_dir, 'summary.json')}")


if __name__ == "__main__":
    main()
