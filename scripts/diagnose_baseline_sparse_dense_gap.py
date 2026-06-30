"""Diagnose why sparse baseline EPE can be low while dense disparity looks poor."""

import argparse
import os
import sys
from collections import defaultdict

import cv2
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.feature_diagnostics_common import (
    load_context,
    save_histogram,
    save_json,
)


def summarize_errors(errors):
    values = np.asarray(errors, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {
            "count": 0, "mean": None, "median": None, "p90": None,
            "p95": None, "p99": None, "bad1": None, "bad2": None, "bad3": None,
        }
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "bad1": float((values > 1).mean()),
        "bad2": float((values > 2).mean()),
        "bad3": float((values > 3).mean()),
    }


def fit_prediction_line(gt, pred):
    gt = np.asarray(gt, dtype=np.float64).reshape(-1)
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    mask = np.isfinite(gt) & np.isfinite(pred)
    gt, pred = gt[mask], pred[mask]
    if gt.size < 2:
        return {"scale": None, "offset": None, "corrcoef": None, "bias_mean": None}
    scale, offset = np.polyfit(gt, pred, 1)
    corrcoef = np.corrcoef(gt, pred)[0, 1] if np.std(gt) > 0 and np.std(pred) > 0 else 0.0
    return {
        "scale": float(scale),
        "offset": float(offset),
        "corrcoef": float(corrcoef),
        "bias_mean": float((pred - gt).mean()),
    }


class ErrorAccumulator:
    def __init__(self):
        self.gt = []
        self.pred = []
        self.errors = []
        self.groups = defaultdict(lambda: defaultdict(list))

    def update(self, gt, pred, groups):
        gt = np.asarray(gt).reshape(-1)
        pred = np.asarray(pred).reshape(-1)
        error = np.abs(pred - gt)
        self.gt.extend(gt.tolist())
        self.pred.extend(pred.tolist())
        self.errors.extend(error.tolist())
        for group_name, labels in groups.items():
            labels = np.asarray(labels).reshape(-1)
            for label in sorted(set(labels.tolist())):
                self.groups[group_name][str(label)].extend(error[labels == label].tolist())

    def summary(self):
        result = {
            "global": summarize_errors(self.errors),
            "prediction_fit": fit_prediction_line(self.gt, self.pred),
        }
        for group_name, values in self.groups.items():
            result[f"by_{group_name}"] = {
                label: summarize_errors(errors)
                for label, errors in sorted(values.items())
            }
        return result


def disparity_bin(disparity):
    for lower, upper in ((0, 16), (16, 32), (32, 64), (64, 128), (128, float("inf"))):
        if lower <= disparity < upper:
            return f"[{lower},{'inf' if np.isinf(upper) else upper})"
    return "invalid"


def region_labels(y, height):
    y = np.asarray(y)
    labels = np.full(y.shape, "middle", dtype=object)
    labels[y < height / 3] = "top"
    labels[y >= 2 * height / 3] = "bottom"
    return labels


def edge_mask_from_rgb(left_rgb):
    image = (left_rgb.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 60, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    return edges > 0


def _to_rgb_uint8(tensor):
    return (np.clip(tensor.permute(1, 2, 0).numpy(), 0, 1) * 255).astype(np.uint8)


def _to_gray_uint8(tensor):
    return (np.clip(tensor[0].numpy(), 0, 1) * 255).astype(np.uint8)


def _sparse_overlay(left_rgb, gt, valid, max_disp):
    color = cv2.applyColorMap(
        (np.clip(gt, 0, max_disp) / max(max_disp, 1e-8) * 255).astype(np.uint8),
        cv2.COLORMAP_TURBO,
    )
    left_bgr = cv2.cvtColor(left_rgb, cv2.COLOR_RGB2BGR)
    overlay = left_bgr.copy()
    overlay[valid] = cv2.addWeighted(left_bgr, 0.35, color, 0.65, 0)[valid]
    return overlay


def _save_colormap(path, array, vmin=None, vmax=None):
    array = np.asarray(array, dtype=np.float32)
    if vmin is None:
        vmin = float(np.nanpercentile(array, 1))
    if vmax is None:
        vmax = float(np.nanpercentile(array, 99))
    scaled = np.clip((array - vmin) / max(vmax - vmin, 1e-8), 0, 1)
    color = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    cv2.imwrite(path, color)


def save_sample_visualization(output_dir, sample_id, sample, output, max_disp):
    target = os.path.join(output_dir, "visualizations", sample_id.replace("/", "__"))
    os.makedirs(target, exist_ok=True)
    left = _to_rgb_uint8(sample["left_rgb"])
    right = _to_gray_uint8(sample["right_nir"])
    pred = output["disp_pred"][0].detach().cpu().numpy()
    gt = sample["disp_filtered"].numpy()
    valid = sample["valid_filtered"].numpy().astype(bool)
    error = np.abs(pred - gt)
    error_masked = error.copy()
    error_masked[~valid] = 0
    prob_max_low = output["prob"][0].max(dim=0).values.detach().cpu().numpy()
    entropy_low = -(output["prob"][0] * torch.log(output["prob"][0] + 1e-8)).sum(dim=0)
    entropy_low = entropy_low.detach().cpu().numpy()
    confidence = cv2.resize(prob_max_low, (pred.shape[1], pred.shape[0]), interpolation=cv2.INTER_LINEAR)
    neg_entropy = cv2.resize(-entropy_low, (pred.shape[1], pred.shape[0]), interpolation=cv2.INTER_LINEAR)

    cv2.imwrite(os.path.join(target, "left_rgb.png"), cv2.cvtColor(left, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(target, "right_nir.png"), right)
    _save_colormap(os.path.join(target, "d0_pseudocolor.png"), pred, 0, max_disp)
    cv2.imwrite(os.path.join(target, "sparse_gt_overlay.png"), _sparse_overlay(left, gt, valid, max_disp))
    cv2.imwrite(os.path.join(target, "valid_mask.png"), valid.astype(np.uint8) * 255)
    _save_colormap(os.path.join(target, "error_map_valid_only.png"), error_masked, 0, 5)
    _save_colormap(os.path.join(target, "confidence_max_prob.png"), confidence, 0, 1)
    _save_colormap(os.path.join(target, "confidence_negative_entropy.png"), neg_entropy)


def save_plots(output_dir, gt, pred, errors, y_coords):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gt = np.asarray(gt)
    pred = np.asarray(pred)
    errors = np.asarray(errors)
    y_coords = np.asarray(y_coords)
    if gt.size == 0:
        return
    rng = np.random.default_rng(42)
    keep = np.arange(gt.size)
    if gt.size > 50000:
        keep = rng.choice(gt.size, 50000, replace=False)
    plt.figure(figsize=(6, 6))
    plt.scatter(gt[keep], pred[keep], s=2, alpha=0.25)
    lo, hi = float(min(gt.min(), pred.min())), float(max(gt.max(), pred.max()))
    plt.plot([lo, hi], [lo, hi], "r--", linewidth=1)
    plt.xlabel("GT disparity")
    plt.ylabel("Predicted disparity")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "gt_vs_pred_scatter.png"), dpi=160)
    plt.close()

    save_histogram(os.path.join(output_dir, "error_histogram.png"),
                   {"abs_error": errors}, "Sparse valid error histogram", "abs error")

    plt.figure(figsize=(7, 4))
    plt.scatter(gt[keep], errors[keep], s=2, alpha=0.25)
    plt.xlabel("GT disparity")
    plt.ylabel("abs error")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "error_vs_disparity.png"), dpi=160)
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.scatter(y_coords[keep], errors[keep], s=2, alpha=0.25)
    plt.xlabel("y coordinate")
    plt.ylabel("abs error")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "error_vs_y.png"), dpi=160)
    plt.close()


def automatic_findings(summary):
    findings = []
    global_stats = summary["error_summary"]["global"]
    coverage = summary["coverage_summary"]
    fit = summary["error_summary"]["prediction_fit"]
    if global_stats["mean"] is not None and global_stats["mean"] < 1:
        findings.append("Sparse valid-pixel EPE is genuinely low on the measured LiDAR-valid points.")
    if coverage["valid_ratio_mean"] < 0.2:
        findings.append("Sparse valid ratio is low, so the metric samples only a small part of dense image space.")
    if coverage["edge_pixel_supervised_ratio_mean"] < coverage["valid_ratio_mean"]:
        findings.append("Image-edge pixels are less supervised than the average pixel, so object boundaries are weakly constrained.")
    if fit["scale"] is not None and abs(fit["scale"] - 1.0) > 0.05:
        findings.append(f"Prediction-vs-GT fit suggests scale bias: slope={fit['scale']:.3f}.")
    if fit["offset"] is not None and abs(fit["offset"]) > 0.5:
        findings.append(f"Prediction-vs-GT fit suggests offset bias: offset={fit['offset']:.3f}.")
    findings.append("Dense visualization quality cannot be validated numerically without dense GT; report sparse EPE and qualitative dense views separately.")
    return findings


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/baseline_hourglass.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val",
                        choices=["train", "val", "diagnostic_all"])
    parser.add_argument("--output_dir", default="outputs/baseline_sparse_dense_gap")
    parser.add_argument("--num_samples", type=int, default=0)
    parser.add_argument("--num_visualizations", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def main():
    args = parse_args()
    config = os.path.abspath(args.config)
    checkpoint = os.path.abspath(args.checkpoint)
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device
    ))
    cfg, samples, ids, model, checkpoint_meta = load_context(
        config, checkpoint, args.split, args.num_samples, args.seed
    )
    model = model.to(device)
    accumulator = ErrorAccumulator()
    all_gt, all_pred, all_errors, all_y = [], [], [], []
    coverage_rows = []

    with torch.no_grad():
        for index, (sample, sample_id) in enumerate(zip(samples, ids)):
            output = model(
                sample["left_rgb"].unsqueeze(0).to(device),
                sample["right_nir"].unsqueeze(0).to(device),
            )
            pred = output["disp_pred"][0].detach().cpu().numpy()
            gt = sample["disp_filtered"].numpy()
            valid = sample["valid_filtered"].numpy().astype(bool)
            edge = edge_mask_from_rgb(sample["left_rgb"])
            y, x = np.where(valid)
            pred_valid = pred[valid]
            gt_valid = gt[valid]
            errors = np.abs(pred_valid - gt_valid)
            scene = sample_id.split("/")[0]
            groups = {
                "scene": np.array([scene] * len(errors)),
                "disparity_range": np.array([disparity_bin(value) for value in gt_valid]),
                "region": region_labels(y, gt.shape[0]),
                "edge": np.where(edge[valid], "edge", "non_edge"),
            }
            accumulator.update(gt_valid, pred_valid, groups)
            all_gt.extend(gt_valid.tolist())
            all_pred.extend(pred_valid.tolist())
            all_errors.extend(errors.tolist())
            all_y.extend(y.tolist())
            coverage_rows.append({
                "sample_id": sample_id,
                "scene": scene,
                "valid_ratio": float(valid.mean()),
                "edge_pixel_supervised_ratio": float((valid & edge).sum() / max(edge.sum(), 1)),
                "valid_points_on_edges_ratio": float((valid & edge).sum() / max(valid.sum(), 1)),
                "mean_error": float(errors.mean()) if errors.size else None,
            })
            if index < args.num_visualizations:
                save_sample_visualization(output_dir, sample_id, sample, output, float(cfg.geometry.max_disp))

    save_plots(output_dir, all_gt, all_pred, all_errors, all_y)
    error_summary = accumulator.summary()
    valid_ratios = [row["valid_ratio"] for row in coverage_rows]
    edge_cov = [row["edge_pixel_supervised_ratio"] for row in coverage_rows]
    valid_on_edges = [row["valid_points_on_edges_ratio"] for row in coverage_rows]
    summary = {
        "config": config,
        "checkpoint": checkpoint,
        "checkpoint_epoch": checkpoint_meta.get("epoch"),
        "split": args.split,
        "samples": len(samples),
        "error_summary": error_summary,
        "coverage_summary": {
            "valid_ratio_mean": float(np.mean(valid_ratios)) if valid_ratios else None,
            "valid_ratio_median": float(np.median(valid_ratios)) if valid_ratios else None,
            "edge_pixel_supervised_ratio_mean": float(np.mean(edge_cov)) if edge_cov else None,
            "valid_points_on_edges_ratio_mean": float(np.mean(valid_on_edges)) if valid_on_edges else None,
        },
        "per_sample": coverage_rows,
        "interpretation_boundary": [
            "Sparse EPE is computed only on valid LiDAR pixels.",
            "Dense disparity quality cannot be numerically certified without dense GT.",
            "Confidence maps come from aggregated probability volume, not from an external uncertainty model.",
        ],
    }
    summary["automatic_findings"] = automatic_findings(summary)
    save_json(os.path.join(output_dir, "summary.json"), summary)
    with open(os.path.join(output_dir, "report.md"), "w", encoding="utf-8") as handle:
        handle.write("# Baseline Sparse-Dense Gap Diagnosis\n\n")
        handle.write(f"- Sparse EPE mean: {error_summary['global']['mean']}\n")
        handle.write(f"- Sparse EPE median/p95/p99: {error_summary['global']['median']} / {error_summary['global']['p95']} / {error_summary['global']['p99']}\n")
        handle.write(f"- Valid ratio mean: {summary['coverage_summary']['valid_ratio_mean']}\n")
        handle.write(f"- Edge-pixel supervised ratio mean: {summary['coverage_summary']['edge_pixel_supervised_ratio_mean']}\n")
        handle.write(f"- Prediction fit scale/offset: {error_summary['prediction_fit']['scale']} / {error_summary['prediction_fit']['offset']}\n\n")
        handle.write("## Findings\n\n")
        for finding in summary["automatic_findings"]:
            handle.write(f"- {finding}\n")
    print(f"Summary: {os.path.join(output_dir, 'summary.json')}")


if __name__ == "__main__":
    main()
