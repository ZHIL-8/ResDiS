"""Audit sparse disparity supervision coverage and spatial distribution.

This script does not load a model. It reads full-resolution labels from the
configured manifest/split, reports per-sample and per-scene statistics, compares
train/val coverage, and saves best/worst supervision visualisations.
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

try:
    from scripts.diagnose_gt_correspondence import (
        PROJECT_ROOT,
        _absolute,
        load_config,
        load_manifest,
        load_split_ids,
    )
except ModuleNotFoundError:
    from diagnose_gt_correspondence import (
        PROJECT_ROOT,
        _absolute,
        load_config,
        load_manifest,
        load_split_ids,
    )

from utils.diagnostic_dataset import inspect_diagnostic_index


def summarize_ratios(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": None, "median": None, "p10": None, "p90": None}
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p10": float(np.percentile(arr, 10)),
        "p90": float(np.percentile(arr, 90)),
    }


def mask_spatial_stats(valid_mask, edge_mask):
    valid = valid_mask.astype(bool)
    edges = edge_mask.astype(bool)
    h = valid.shape[0]
    y1, y2 = h // 3, 2 * h // 3

    def ratio(mask):
        return float(mask.mean()) if mask.size else 0.0

    valid_count = int(valid.sum())
    edge_count = int(edges.sum())
    return {
        "upper_ratio": ratio(valid[:y1]),
        "middle_ratio": ratio(valid[y1:y2]),
        "lower_ratio": ratio(valid[y2:]),
        "edge_pixel_supervised_ratio": float(
            (valid & edges).sum() / max(edge_count, 1)
        ),
        "non_edge_pixel_supervised_ratio": float(
            (valid & ~edges).sum() / max((~edges).sum(), 1)
        ),
        "valid_points_on_edges_ratio": float(
            (valid & edges).sum() / max(valid_count, 1)
        ),
    }


def disparity_stats(disparity, valid_mask):
    values = disparity[valid_mask.astype(bool) & np.isfinite(disparity)]
    if values.size == 0:
        return {
            "disp_min": None, "disp_max": None, "disp_mean": None,
            "disp_p95": None, "disp_p99": None,
        }
    return {
        "disp_min": float(values.min()),
        "disp_max": float(values.max()),
        "disp_mean": float(values.mean()),
        "disp_p95": float(np.percentile(values, 95)),
        "disp_p99": float(np.percentile(values, 99)),
    }


def _edge_mask(left_bgr):
    gray = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 150)
    return cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1) > 0


def analyze_sample(row):
    left = cv2.imread(_absolute(row["left_rgb_path"]), cv2.IMREAD_COLOR)
    right = cv2.imread(_absolute(row["right_nir_path"]), cv2.IMREAD_GRAYSCALE)
    if left is None or right is None:
        raise FileNotFoundError(f"Cannot read image pair for {row['sample_id']}")
    with np.load(_absolute(row["label_path"])) as label:
        disp_f = label["disp_filtered_rect"].copy()
        valid_f = label["valid_filtered_mask"].copy().astype(bool)
        disp_s = label["disp_single_rect"].copy()
        valid_s = label["valid_single_mask"].copy().astype(bool)

    shapes = {left.shape[:2], right.shape, disp_f.shape, valid_f.shape,
              disp_s.shape, valid_s.shape}
    if len(shapes) != 1:
        raise ValueError(f"Spatial shape mismatch for {row['sample_id']}: {shapes}")

    edges = _edge_mask(left)
    scene = row.get("scene_id") or row["sample_id"].split("/")[0]
    result = {
        "sample_id": row["sample_id"],
        "scene_id": scene,
        "valid_filtered_ratio": float(valid_f.mean()),
        "valid_single_ratio": float(valid_s.mean()),
        **disparity_stats(disp_f, valid_f),
        "filtered_spatial": mask_spatial_stats(valid_f, edges),
        "single_spatial": mask_spatial_stats(valid_s, edges),
        "_left": left,
        "_right": right,
        "_disp_filtered": disp_f,
        "_valid_filtered": valid_f,
        "_disp_single": disp_s,
        "_valid_single": valid_s,
        "_edges": edges,
    }
    return result


def _clean_result(result):
    return {key: value for key, value in result.items() if not key.startswith("_")}


def _aggregate(samples):
    filtered_ratios = [s["valid_filtered_ratio"] for s in samples]
    single_ratios = [s["valid_single_ratio"] for s in samples]
    disparity_values = [
        s["_disp_filtered"][s["_valid_filtered"]] for s in samples
        if s["_valid_filtered"].any()
    ]
    spatial_keys = list(samples[0]["filtered_spatial"]) if samples else []

    result = {
        "samples": len(samples),
        "valid_filtered_ratio": summarize_ratios(filtered_ratios),
        "valid_single_ratio": summarize_ratios(single_ratios),
        "filtered_spatial_mean": {
            key: float(np.mean([s["filtered_spatial"][key] for s in samples]))
            for key in spatial_keys
        } if samples else {},
        "single_spatial_mean": {
            key: float(np.mean([s["single_spatial"][key] for s in samples]))
            for key in spatial_keys
        } if samples else {},
    }
    if disparity_values:
        values = np.concatenate(disparity_values)
        result["filtered_disparity"] = {
            "min": float(values.min()),
            "max": float(values.max()),
            "mean": float(values.mean()),
            "p95": float(np.percentile(values, 95)),
            "p99": float(np.percentile(values, 99)),
        }
    else:
        result["filtered_disparity"] = {
            "min": None, "max": None, "mean": None, "p95": None, "p99": None,
        }
    return result


def _mask_bgr(mask):
    image = np.zeros((*mask.shape, 3), dtype=np.uint8)
    image[mask] = (0, 255, 0)
    return image


def _sparse_colormap(disparity, valid, vmax):
    scaled = np.clip(disparity, 0, vmax) / max(vmax, 1e-6)
    image = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    image[~valid] = 0
    return image


def _overlay(left, disparity, valid, vmax):
    color = _sparse_colormap(disparity, valid, vmax)
    result = left.copy()
    result[valid] = cv2.addWeighted(left, 0.35, color, 0.65, 0)[valid]
    return result


def _label_panel(image, text):
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(result, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return result


def save_visualization(sample, category, output_dir, vmax):
    sample_id = sample["sample_id"]
    safe_id = sample_id.replace("/", "__")
    target = os.path.join(output_dir, "visualizations", category, safe_id)
    os.makedirs(target, exist_ok=True)

    left = sample["_left"]
    right_bgr = cv2.cvtColor(sample["_right"], cv2.COLOR_GRAY2BGR)
    mask = _mask_bgr(sample["_valid_filtered"])
    sparse = _sparse_colormap(
        sample["_disp_filtered"], sample["_valid_filtered"], vmax
    )
    overlay = _overlay(left, sample["_disp_filtered"], sample["_valid_filtered"], vmax)
    edges = _mask_bgr(sample["_edges"])

    cv2.imwrite(os.path.join(target, "left_rgb.png"), left)
    cv2.imwrite(os.path.join(target, "right_nir.png"), right_bgr)
    cv2.imwrite(os.path.join(target, "valid_filtered_mask.png"), mask)
    cv2.imwrite(os.path.join(target, "sparse_disp_filtered.png"), sparse)
    cv2.imwrite(os.path.join(target, "sparse_gt_overlay.png"), overlay)
    cv2.imwrite(os.path.join(target, "left_edge_mask.png"), edges)

    ratio = sample["valid_filtered_ratio"] * 100
    panel = np.vstack([
        np.hstack([
            _label_panel(left, "left RGB"),
            _label_panel(right_bgr, "right NIR"),
        ]),
        np.hstack([
            _label_panel(mask, f"filtered valid mask ({ratio:.2f}%)"),
            _label_panel(overlay, "sparse GT overlay"),
        ]),
    ])
    cv2.imwrite(os.path.join(target, "supervision_panel.png"), panel)
    return os.path.relpath(target, PROJECT_ROOT)


def _write_sample_csv(path, samples):
    columns = [
        "sample_id", "scene_id", "valid_filtered_ratio", "valid_single_ratio",
        "disp_min", "disp_max", "disp_mean", "disp_p95", "disp_p99",
        "upper_ratio", "middle_ratio", "lower_ratio",
        "edge_pixel_supervised_ratio", "valid_points_on_edges_ratio",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for sample in samples:
            row = {key: sample.get(key) for key in columns}
            row.update({
                "upper_ratio": sample["filtered_spatial"]["upper_ratio"],
                "middle_ratio": sample["filtered_spatial"]["middle_ratio"],
                "lower_ratio": sample["filtered_spatial"]["lower_ratio"],
                "edge_pixel_supervised_ratio":
                    sample["filtered_spatial"]["edge_pixel_supervised_ratio"],
                "valid_points_on_edges_ratio":
                    sample["filtered_spatial"]["valid_points_on_edges_ratio"],
            })
            writer.writerow(row)


def _automatic_findings(selected, comparison):
    f = selected["valid_filtered_ratio"]
    s = selected["valid_single_ratio"]
    spatial = selected["filtered_spatial_mean"]
    findings = []
    if f["mean"] is not None and f["mean"] < 0.20:
        findings.append(
            "Filtered supervision is sparse: mean valid ratio is below 20%."
        )
    if s["mean"] is not None and s["mean"] < 0.02:
        findings.append(
            "Single-scan supervision is extremely sparse: mean valid ratio is below 2%."
        )
    if spatial and spatial["lower_ratio"] > max(
            spatial["upper_ratio"], spatial["middle_ratio"]
    ) * 1.5:
        findings.append(
            "Supervision is strongly concentrated in the lower image region, "
            "which is usually dominated by road/near-field content."
        )
    if spatial and spatial["edge_pixel_supervised_ratio"] < f["mean"]:
        findings.append(
            "Image-edge pixels receive less supervision than the image average."
        )
    train = comparison.get("train", {}).get("valid_filtered_ratio", {})
    val = comparison.get("val", {}).get("valid_filtered_ratio", {})
    if train.get("mean") is not None and val.get("mean") is not None:
        delta = abs(train["mean"] - val["mean"])
        if delta > 0.03:
            findings.append(
                f"Train/val filtered valid-ratio means differ by {delta:.3f}."
            )
    findings.append(
        "Sparse EPE only measures valid LiDAR pixels and cannot establish dense "
        "disparity quality in unsupervised regions."
    )
    return findings


def _write_report(path, summary):
    selected = summary["selected_split_summary"]
    f = selected["valid_filtered_ratio"]
    s = selected["valid_single_ratio"]
    sp = selected["filtered_spatial_mean"]
    lines = [
        "# Sparse Supervision Diagnosis",
        "",
        f"- Split: `{summary['split']}`",
        f"- Samples: `{selected['samples']}`",
        f"- Filtered valid ratio mean/median/p10/p90: "
        f"`{f['mean']:.4f} / {f['median']:.4f} / {f['p10']:.4f} / {f['p90']:.4f}`",
        f"- Single valid ratio mean/median/p10/p90: "
        f"`{s['mean']:.4f} / {s['median']:.4f} / {s['p10']:.4f} / {s['p90']:.4f}`",
        f"- Filtered upper/middle/lower coverage: "
        f"`{sp['upper_ratio']:.4f} / {sp['middle_ratio']:.4f} / {sp['lower_ratio']:.4f}`",
        f"- Edge-pixel supervised ratio: `{sp['edge_pixel_supervised_ratio']:.4f}`",
        f"- Fraction of valid points on edges: `{sp['valid_points_on_edges_ratio']:.4f}`",
        "",
        "## Automatic Findings",
        "",
    ]
    lines.extend(f"- {finding}" for finding in summary["automatic_findings"])
    lines.extend([
        "",
        "## Interpretation Boundary",
        "",
        "- Edge statistics do not identify vehicles, trees, or buildings semantically.",
        "- Inspect best/worst `supervision_panel.png` files before making semantic claims.",
        "- Low sparse EPE is credible only on the sampled valid-pixel distribution.",
    ])
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Diagnose sparse GT supervision.")
    parser.add_argument("--config", default="config/baseline_hourglass.yaml")
    parser.add_argument("--split", default="val", choices=["train", "val", "diagnostic_all"])
    parser.add_argument("--output_dir", default="outputs/sparse_supervision")
    parser.add_argument("--num_visualizations", type=int, default=3)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg, config_path = load_config(args.config)
    manifest = load_manifest(cfg["dataset"]["manifest_file"])
    split_path = cfg["dataset"]["split_file"]
    output_dir = _absolute(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    split_results = {}
    raw_by_split = {}
    if args.split == "diagnostic_all":
        _, rows, _ = inspect_diagnostic_index(
            args.config,
            split="diagnostic_all",
            use_all_available=True,
            max_samples=0,
        )
        samples = [analyze_sample(row) for row in rows]
        raw_by_split["diagnostic_all"] = samples
        split_results["diagnostic_all"] = _aggregate(samples)
    else:
        for split_name in ("train", "val"):
            ids = load_split_ids(split_path, split_name)
            missing = [sample_id for sample_id in ids if sample_id not in manifest]
            if missing:
                raise KeyError(f"{len(missing)} {split_name} IDs missing from manifest")
            samples = [analyze_sample(manifest[sample_id]) for sample_id in ids]
            raw_by_split[split_name] = samples
            split_results[split_name] = _aggregate(samples)

    samples = raw_by_split[args.split]
    per_scene_samples = defaultdict(list)
    for sample in samples:
        per_scene_samples[sample["scene_id"]].append(sample)
    per_scene = {
        scene: _aggregate(scene_samples)
        for scene, scene_samples in sorted(per_scene_samples.items())
    }

    ranked = sorted(samples, key=lambda sample: sample["valid_filtered_ratio"])
    count = min(args.num_visualizations, len(ranked))
    selected_visualizations = {"lowest": [], "highest": []}
    vmax = float(cfg.get("geometry", {}).get("max_disp", 192))
    for category, chosen in (
        ("lowest", ranked[:count]),
        ("highest", list(reversed(ranked[-count:]))),
    ):
        for sample in chosen:
            selected_visualizations[category].append({
                "sample_id": sample["sample_id"],
                "valid_filtered_ratio": sample["valid_filtered_ratio"],
                "path": save_visualization(sample, category, output_dir, vmax),
            })

    sample_csv = os.path.join(output_dir, f"{args.split}_per_sample.csv")
    _write_sample_csv(sample_csv, samples)
    summary = {
        "config": os.path.relpath(config_path, PROJECT_ROOT),
        "split_file": split_path,
        "split": args.split,
        "selected_split_summary": split_results[args.split],
        "train_val_comparison": split_results if args.split != "diagnostic_all" else None,
        "per_scene": per_scene,
        "selected_visualizations": selected_visualizations,
        "samples": [_clean_result(sample) for sample in samples],
    }
    summary["automatic_findings"] = _automatic_findings(
        summary["selected_split_summary"], split_results
    )

    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    report_path = os.path.join(output_dir, "report.md")
    _write_report(report_path, summary)

    selected = summary["selected_split_summary"]
    print("=" * 70)
    print("Sparse Supervision Diagnosis")
    print("=" * 70)
    print(f"Split:                    {args.split}")
    print(f"Samples:                  {selected['samples']}")
    print(f"Filtered valid mean:      {selected['valid_filtered_ratio']['mean']:.3%}")
    print(f"Single valid mean:        {selected['valid_single_ratio']['mean']:.3%}")
    print(
        "Upper/middle/lower:       "
        f"{selected['filtered_spatial_mean']['upper_ratio']:.3%} / "
        f"{selected['filtered_spatial_mean']['middle_ratio']:.3%} / "
        f"{selected['filtered_spatial_mean']['lower_ratio']:.3%}"
    )
    print(
        "Edge pixels supervised:  "
        f"{selected['filtered_spatial_mean']['edge_pixel_supervised_ratio']:.3%}"
    )
    print(f"Summary:                  {summary_path}")
    print(f"Report:                   {report_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
