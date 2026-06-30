"""Diagnose raw GWC and aggregated probability-volume stereo evidence."""

import argparse
import math
import os
import sys
from collections import defaultdict

import cv2
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.diffusion.residual_target import mask_aware_downsample_disparity
from scripts.feature_diagnostics_common import (
    gradient_magnitude,
    load_context,
    save_json,
    save_scalar_image,
    summarize_values,
)


PEAK_KEYS = (
    "prob_max", "prob_entropy", "entropy_normalized", "top1_prob", "top2_prob",
    "top1_top2_margin", "prob_at_gt", "prob_mass_gt_pm1", "prob_invalid_mass",
    "gt_is_local_prob_peak", "argmax_disparity", "softargmin_disparity",
    "argmax_error", "softargmin_error", "argmax_is_geometrically_invalid",
    "gwc_argmax_disparity", "gwc_argmax_error", "gwc_at_gt", "gwc_top1_margin",
    "gwc_best_group_argmax_error", "gwc_group_argmax_within1_ratio",
)


def _sample_disparity_curves(curves, disparity):
    count, depth = curves.shape
    lower = torch.floor(disparity).long().clamp(0, depth - 1)
    upper = (lower + 1).clamp(0, depth - 1)
    weight = (disparity - lower.float()).clamp(0, 1)
    rows = torch.arange(count, device=curves.device)
    return curves[rows, lower] * (1 - weight) + curves[rows, upper] * weight


def gather_peakiness_metrics(prob, disp_low, disp_gt_low, valid_low, gwc_volume):
    """Gather per-valid-pixel probability and raw-GWC peak metrics."""
    batch, depth, height, width = prob.shape
    x_grid = torch.arange(width, device=prob.device).view(1, 1, width)
    usable = valid_low & (disp_gt_low >= 0) & (disp_gt_low <= depth - 1)
    usable &= disp_gt_low <= x_grid
    b, y, x = torch.where(usable)
    if b.numel() == 0:
        return {key: np.array([], dtype=np.float32) for key in PEAK_KEYS}

    curves = prob[b, :, y, x]
    gt = disp_gt_low[b, y, x]
    soft = disp_low[b, y, x]
    top2 = torch.topk(curves, k=2, dim=1).values
    top1_prob = top2[:, 0]
    top2_prob = top2[:, 1]
    argmax = curves.argmax(dim=1).float()
    entropy = -(curves * torch.log(curves + 1e-8)).sum(dim=1)
    prob_at_gt = _sample_disparity_curves(curves, gt)

    candidates = torch.arange(depth, device=prob.device).view(1, depth)
    near_gt = (candidates - gt.view(-1, 1)).abs() <= 1.0
    mass_gt_pm1 = (curves * near_gt.float()).sum(dim=1)
    legal_candidates = candidates <= x.view(-1, 1)
    invalid_mass = (curves * (~legal_candidates).float()).sum(dim=1)
    rounded_gt = gt.round().long().clamp(0, depth - 1)
    rows = torch.arange(len(gt), device=prob.device)
    gt_discrete = curves[rows, rounded_gt]
    left_value = curves[rows, (rounded_gt - 1).clamp(0, depth - 1)]
    right_value = curves[rows, (rounded_gt + 1).clamp(0, depth - 1)]
    gt_local_peak = (gt_discrete >= left_value) & (gt_discrete >= right_value)

    gwc_group_curves = gwc_volume[b, :, :, y, x]
    gwc_curves = gwc_group_curves.mean(dim=1)
    masked_gwc_curves = gwc_curves.masked_fill(~legal_candidates, float("-inf"))
    gwc_top2 = torch.topk(masked_gwc_curves, k=2, dim=1).values
    gwc_argmax = masked_gwc_curves.argmax(dim=1).float()
    gwc_at_gt = _sample_disparity_curves(gwc_curves, gt)
    masked_group_curves = gwc_group_curves.masked_fill(
        ~legal_candidates.unsqueeze(1), float("-inf")
    )
    group_argmax = masked_group_curves.argmax(dim=2).float()
    group_errors = (group_argmax - gt.view(-1, 1)).abs()

    values = {
        "prob_max": top1_prob,
        "prob_entropy": entropy,
        "entropy_normalized": entropy / math.log(depth),
        "top1_prob": top1_prob,
        "top2_prob": top2_prob,
        "top1_top2_margin": top1_prob - top2_prob,
        "prob_at_gt": prob_at_gt,
        "prob_mass_gt_pm1": mass_gt_pm1,
        "prob_invalid_mass": invalid_mass,
        "gt_is_local_prob_peak": gt_local_peak,
        "argmax_disparity": argmax,
        "softargmin_disparity": soft,
        "argmax_error": (argmax - gt).abs(),
        "softargmin_error": (soft - gt).abs(),
        "argmax_is_geometrically_invalid": argmax > x.float(),
        "gwc_argmax_disparity": gwc_argmax,
        "gwc_argmax_error": (gwc_argmax - gt).abs(),
        "gwc_at_gt": gwc_at_gt,
        "gwc_top1_margin": gwc_top2[:, 0] - gwc_top2[:, 1],
        "gwc_best_group_argmax_error": group_errors.min(dim=1).values,
        "gwc_group_argmax_within1_ratio": (group_errors <= 1).float().mean(dim=1),
    }
    result = {key: value.detach().cpu().numpy() for key, value in values.items()}
    result.update({
        "batch": b.detach().cpu().numpy(),
        "y": y.detach().cpu().numpy(),
        "x": x.detach().cpu().numpy(),
        "disp_gt_low": gt.detach().cpu().numpy(),
        "prob_curves": curves.detach().cpu().numpy(),
        "gwc_curves": gwc_curves.detach().cpu().numpy(),
    })
    return result


def summarize_peakiness(metrics):
    summary = {
        key: summarize_values(metrics[key])
        for key in PEAK_KEYS if key != "gt_is_local_prob_peak" and key in metrics
    }
    argmax_error = np.asarray(metrics["argmax_error"])
    soft_error = np.asarray(metrics["softargmin_error"])
    gwc_error = np.asarray(metrics["gwc_argmax_error"])
    local_peak = np.asarray(metrics["gt_is_local_prob_peak"])
    argmax_invalid = np.asarray(metrics.get("argmax_is_geometrically_invalid", []))
    summary.update({
        "valid_points": int(argmax_error.size),
        "argmax_within_1px_ratio": float((argmax_error <= 1).mean()) if argmax_error.size else None,
        "argmax_within_2px_ratio": float((argmax_error <= 2).mean()) if argmax_error.size else None,
        "softargmin_within_1px_ratio": float((soft_error <= 1).mean()) if soft_error.size else None,
        "softargmin_within_2px_ratio": float((soft_error <= 2).mean()) if soft_error.size else None,
        "gwc_argmax_within_1px_ratio": float((gwc_error <= 1).mean()) if gwc_error.size else None,
        "gt_local_peak_ratio": float(local_peak.mean()) if local_peak.size else None,
        "argmax_geometrically_invalid_ratio": (
            float(argmax_invalid.mean()) if argmax_invalid.size else None
        ),
        "softargmin_better_than_argmax_ratio": (
            float((soft_error < argmax_error).mean()) if argmax_error.size else None
        ),
    })
    return summary


class MetricAccumulator:
    def __init__(self):
        self.values = defaultdict(list)

    def update(self, metrics, mask=None):
        count = len(metrics["argmax_error"])
        selection = np.ones(count, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        for key in PEAK_KEYS:
            self.values[key].extend(np.asarray(metrics[key])[selection].tolist())

    def summary(self):
        return summarize_peakiness(self.values)


def disparity_bin(disparity_full):
    for lower, upper in ((0, 16), (16, 32), (32, 64), (64, 128), (128, float("inf"))):
        if lower <= disparity_full < upper:
            return f"[{lower},{'inf' if np.isinf(upper) else upper})"
    return "invalid"


def _low_texture_labels(left_rgb, height, width, y, x):
    gray = cv2.cvtColor(
        (left_rgb.permute(1, 2, 0).numpy() * 255).astype(np.uint8),
        cv2.COLOR_RGB2GRAY,
    ).astype(np.float32)
    gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
    gradient = gradient_magnitude(gray)
    selected = gradient[y, x]
    threshold = float(np.median(selected)) if len(selected) else 0.0
    return np.where(selected >= threshold, "edge", "low_texture"), gradient, threshold


def _save_map(path, array):
    save_scalar_image(path, np.asarray(array, dtype=np.float32))


def save_sample_visualizations(output_dir, sample_id, output, gt_low, valid_low, metrics, gradient, curve_count):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target = os.path.join(output_dir, "visualizations", sample_id.replace("/", "__"))
    os.makedirs(target, exist_ok=True)
    argmax_map = output["prob"][0].argmax(dim=0).cpu().numpy()
    confidence = output["prob"][0].max(dim=0).values.cpu().numpy()
    entropy = -(output["prob"][0] * torch.log(output["prob"][0] + 1e-8)).sum(dim=0).cpu().numpy()
    soft_error = np.abs(output["disp_low"][0].cpu().numpy() - gt_low[0].cpu().numpy())
    soft_error[~valid_low[0].cpu().numpy()] = 0
    _save_map(os.path.join(target, "argmax_disparity.png"), argmax_map)
    _save_map(os.path.join(target, "confidence_max_prob.png"), confidence)
    _save_map(os.path.join(target, "confidence_negative_entropy.png"), -entropy)
    _save_map(os.path.join(target, "softargmin_error.png"), soft_error)
    _save_map(os.path.join(target, "left_gradient_low.png"), gradient)

    if len(metrics["argmax_error"]) == 0:
        return
    sharp = np.argsort(metrics["top1_top2_margin"])[-max(1, curve_count // 2):]
    poor = np.argsort(metrics["argmax_error"])[-max(1, curve_count - len(sharp)):]
    chosen = np.unique(np.concatenate([sharp, poor]))[:curve_count]
    for rank, index in enumerate(chosen):
        curve = metrics["prob_curves"][index]
        plt.figure(figsize=(8, 4))
        plt.plot(np.arange(len(curve)), curve, label="prob")
        plt.axvline(metrics["disp_gt_low"][index], color="green", label="GT")
        plt.axvline(metrics["argmax_disparity"][index], color="red", linestyle="--", label="argmax")
        plt.axvline(metrics["softargmin_disparity"][index], color="blue", linestyle=":", label="softargmin")
        plt.xlabel("feature-scale disparity")
        plt.ylabel("probability")
        plt.title(f"y={metrics['y'][index]}, x={metrics['x'][index]}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(target, f"prob_curve_{rank:02d}.png"), dpi=160)
        plt.close()


def judgment(summary):
    if summary["valid_points"] == 0:
        return "INCONCLUSIVE_NO_VALID_POINTS"
    aggregated_reliable = (
        summary["argmax_within_1px_ratio"] >= 0.70
        and summary["softargmin_within_1px_ratio"] >= 0.70
        and summary["gt_local_peak_ratio"] >= 0.65
    )
    raw_reliable = (
        summary["gwc_argmax_within_1px_ratio"] >= 0.50
        and summary["gwc_group_argmax_within1_ratio"]["mean"] >= 0.40
    )
    if aggregated_reliable and raw_reliable:
        return "RELIABLE_RAW_GWC_AND_AGGREGATED_STEREO_EVIDENCE"
    if aggregated_reliable and not raw_reliable:
        return "AGGREGATION_RECOVERS_GOOD_SPARSE_GT_PEAKS_FROM_WEAK_RAW_GWC"
    if summary["argmax_within_1px_ratio"] <= 0.40 or summary["gt_local_peak_ratio"] <= 0.50:
        return "UNRELIABLE_RAW_AND_AGGREGATED_STEREO_EVIDENCE"
    return "WEAK_OR_MIXED_STEREO_EVIDENCE"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/baseline_hourglass.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val",
                        choices=["train", "val", "diagnostic_all"])
    parser.add_argument("--output_dir", default="outputs/cost_volume_peakiness")
    parser.add_argument("--num_samples", type=int, default=0)
    parser.add_argument("--num_visualizations", type=int, default=3)
    parser.add_argument("--curves_per_sample", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def main():
    args = parse_args()
    config_path = os.path.abspath(args.config)
    checkpoint_path = os.path.abspath(args.checkpoint)
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device
    ))
    cfg, samples, ids, model, checkpoint = load_context(
        config_path, checkpoint_path, args.split, args.num_samples, args.seed
    )
    model = model.to(device)
    scale = int(cfg.geometry.feature_scale)
    min_valid_ratio = float(cfg.get("residual_target", {}).get("min_valid_ratio", 0.25))
    global_acc = MetricAccumulator()
    scene_acc = defaultdict(MetricAccumulator)
    disparity_acc = defaultdict(MetricAccumulator)
    texture_acc = defaultdict(MetricAccumulator)
    sample_summaries = []

    with torch.no_grad():
        for index, (sample, sample_id) in enumerate(zip(samples, ids)):
            output = model(
                sample["left_rgb"].unsqueeze(0).to(device),
                sample["right_nir"].unsqueeze(0).to(device),
            )
            gt_low, valid_low = mask_aware_downsample_disparity(
                sample["disp_filtered"].unsqueeze(0).to(device),
                sample["valid_filtered"].unsqueeze(0).to(device),
                feature_scale=scale, min_valid_ratio=min_valid_ratio,
            )
            metrics = gather_peakiness_metrics(
                output["prob"], output["disp_low"], gt_low, valid_low, output["gwc_volume"]
            )
            global_acc.update(metrics)
            scene_acc[sample_id.split("/")[0]].update(metrics)
            full_disparities = metrics["disp_gt_low"] * scale
            for name in sorted(set(disparity_bin(value) for value in full_disparities)):
                disparity_acc[name].update(
                    metrics, [disparity_bin(value) == name for value in full_disparities]
                )
            labels, gradient, threshold = _low_texture_labels(
                sample["left_rgb"], output["prob"].shape[2], output["prob"].shape[3],
                metrics["y"], metrics["x"],
            )
            for name in ("edge", "low_texture"):
                texture_acc[name].update(metrics, labels == name)
            item_summary = summarize_peakiness(metrics)
            item_summary.update({"sample_id": sample_id, "texture_threshold": threshold})
            sample_summaries.append(item_summary)
            if index < args.num_visualizations:
                output_cpu = {
                    key: value.cpu()
                    for key, value in output.items()
                    if torch.is_tensor(value)
                }
                save_sample_visualizations(
                    output_dir, sample_id, output_cpu,
                    gt_low.cpu(), valid_low.cpu(), metrics, gradient, args.curves_per_sample,
                )

    overall = global_acc.summary()
    classification = judgment(overall)
    summary = {
        "config": config_path,
        "checkpoint": checkpoint_path,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "split": args.split,
        "samples": len(samples),
        "feature_scale": scale,
        "global": overall,
        "per_scene": {key: value.summary() for key, value in scene_acc.items()},
        "per_disparity_range": {key: value.summary() for key, value in disparity_acc.items()},
        "per_texture": {key: value.summary() for key, value in texture_acc.items()},
        "per_sample": sample_summaries,
        "judgment": classification,
        "notes": [
            "prob=softmax(-aggregated_cost), so high prob and low aggregated cost are favorable.",
            "Raw GWC is averaged across groups; high raw GWC is favorable.",
            "All disparity errors are reported in feature-scale pixels.",
            "GT probability uses linear interpolation along disparity; GT-neighborhood mass uses |d-d_gt|<=1.",
        ],
    }
    save_json(os.path.join(output_dir, "summary.json"), summary)
    with open(os.path.join(output_dir, "report.md"), "w", encoding="utf-8") as handle:
        handle.write("# Cost Volume Peakiness Diagnosis\n\n")
        handle.write(f"- Judgment: **{classification}**\n")
        handle.write(f"- Valid points: {overall['valid_points']}\n")
        handle.write(f"- Argmax within 1 feature px: {overall['argmax_within_1px_ratio']}\n")
        handle.write(f"- Soft-argmin within 1 feature px: {overall['softargmin_within_1px_ratio']}\n")
        handle.write(f"- Raw GWC argmax within 1 feature px: {overall['gwc_argmax_within_1px_ratio']}\n")
        handle.write(f"- Mean fraction of GWC groups within 1 feature px: {overall['gwc_group_argmax_within1_ratio']['mean']}\n")
        handle.write(f"- GT local probability peak ratio: {overall['gt_local_peak_ratio']}\n")
        handle.write(f"- Max probability mean: {overall['prob_max']['mean']}\n")
        handle.write(f"- Normalized entropy mean: {overall['entropy_normalized']['mean']}\n")
    print(f"Judgment: {classification}")
    print(f"Summary: {os.path.join(output_dir, 'summary.json')}")


if __name__ == "__main__":
    main()
