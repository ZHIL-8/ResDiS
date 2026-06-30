"""Audit RGB-NIR GT disparity correspondence without loading a model.

The script reads samples from the configured manifest/split, reproduces the
dataset crop policy, checks x_right = x_left - disparity, saves correspondence
visualisations, and writes global/per-scene/per-sample statistics.

Example:
    python scripts/diagnose_gt_correspondence.py \
        --config config/baseline_hourglass.yaml \
        --split val --num_samples 3 \
        --output_dir outputs/gt_correspondence_val
"""

import argparse
import csv
import json
import os
import random
import sys
from collections import defaultdict

import cv2
import numpy as np
import torch
import yaml


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.stereo_geometry import build_stereo_valid_mask
from utils.diagnostic_dataset import inspect_diagnostic_index


def _deep_merge(base, override):
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path):
    path = _absolute(path)
    default_path = os.path.join(os.path.dirname(path), "default.yaml")
    with open(default_path, "r", encoding="utf-8") as f:
        base = yaml.safe_load(f) or {}
    with open(path, "r", encoding="utf-8") as f:
        experiment = yaml.safe_load(f) or {}
    return _deep_merge(base, experiment), path


def _absolute(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def load_manifest(path):
    with open(_absolute(path), "r", encoding="utf-8") as f:
        return {row["sample_id"]: row for row in csv.DictReader(f)}


def load_split_ids(path, split_name):
    with open(_absolute(path), "r", encoding="utf-8") as f:
        payload = json.load(f)
    if split_name not in payload:
        raise KeyError(
            f"Split '{split_name}' not found. Available: {list(payload.keys())}"
        )
    return [item["sample_id"] for item in payload[split_name]]


def crop_sample(left_rgb, right_nir, disp_filtered, valid_filtered,
                disp_single, valid_single, top, left, crop_height, crop_width):
    ys = slice(top, top + crop_height)
    xs = slice(left, left + crop_width)
    return {
        "left_rgb": left_rgb[ys, xs],
        "right_nir": right_nir[ys, xs],
        "disp_filtered": disp_filtered[ys, xs],
        "valid_filtered": valid_filtered[ys, xs],
        "disp_single": disp_single[ys, xs],
        "valid_single": valid_single[ys, xs],
    }


def _right_bound_filtered_mask(disparity, valid_mask, max_disp=None):
    disp_t = torch.from_numpy(disparity).float()
    valid_t = torch.from_numpy(valid_mask.astype(bool))
    filtered = build_stereo_valid_mask(
        disp_t, valid_t, max_disp=max_disp, width=disparity.shape[1],
        scale=1.0, min_disp=0.0,
    )
    return filtered.cpu().numpy().astype(bool)


def geometry_stats(disparity, valid_mask):
    valid = valid_mask.astype(bool) & np.isfinite(disparity)
    ys, xs = np.where(valid)
    values = disparity[valid].astype(np.float64)
    x_right = xs.astype(np.float64) - values
    right_oob = (x_right < 0) | (x_right >= disparity.shape[1])
    if values.size == 0:
        return {
            "valid_points": 0,
            "right_oob_points": 0,
            "right_oob_ratio": 0.0,
            "disp_min": None,
            "disp_max": None,
            "disp_mean": None,
            "disp_p95": None,
            "disp_p99": None,
        }
    return {
        "valid_points": int(values.size),
        "right_oob_points": int(right_oob.sum()),
        "right_oob_ratio": float(right_oob.mean()),
        "disp_min": float(values.min()),
        "disp_max": float(values.max()),
        "disp_mean": float(values.mean()),
        "disp_p95": float(np.percentile(values, 95)),
        "disp_p99": float(np.percentile(values, 99)),
    }


def _sample_points(disparity, valid_mask, count, rng):
    ys, xs = np.where(valid_mask.astype(bool) & np.isfinite(disparity))
    if len(ys) == 0:
        return []
    indices = rng.sample(range(len(ys)), min(count, len(ys)))
    points = []
    for idx in indices:
        y, x = int(ys[idx]), int(xs[idx])
        d = float(disparity[y, x])
        xr_float = x - d
        points.append({
            "x_left": x,
            "y": y,
            "disparity": d,
            "x_right_float": xr_float,
            "x_right": int(round(xr_float)),
            "right_in_bounds": bool(0 <= xr_float < disparity.shape[1]),
        })
    return points


def _edge_ncc(left_rgb, right_nir, points, radius=5):
    left_gray = cv2.cvtColor(left_rgb, cv2.COLOR_BGR2GRAY)
    left_edge = cv2.magnitude(
        cv2.Sobel(left_gray, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(left_gray, cv2.CV_32F, 0, 1, ksize=3),
    )
    right_edge = cv2.magnitude(
        cv2.Sobel(right_nir, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(right_nir, cv2.CV_32F, 0, 1, ksize=3),
    )
    scores = []
    h, w = right_nir.shape
    for point in points:
        x, y, xr = point["x_left"], point["y"], point["x_right"]
        if (x - radius < 0 or x + radius >= w or
                xr - radius < 0 or xr + radius >= w or
                y - radius < 0 or y + radius >= h):
            continue
        a = left_edge[y - radius:y + radius + 1, x - radius:x + radius + 1]
        b = right_edge[y - radius:y + radius + 1, xr - radius:xr + radius + 1]
        a = a.reshape(-1).astype(np.float64)
        b = b.reshape(-1).astype(np.float64)
        a -= a.mean()
        b -= b.mean()
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom > 1e-8:
            score = float(np.dot(a, b) / denom)
            point["edge_patch_ncc"] = score
            scores.append(score)
    if not scores:
        return {"count": 0, "mean": None, "median": None}
    return {
        "count": len(scores),
        "mean": float(np.mean(scores)),
        "median": float(np.median(scores)),
    }


def _heatmap(disparity, valid_mask, vmax):
    scaled = np.clip(disparity, 0, vmax) / max(vmax, 1e-6)
    image = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    image[~valid_mask.astype(bool)] = 0
    return image


def _mask_image(mask):
    image = np.zeros((*mask.shape, 3), dtype=np.uint8)
    image[mask.astype(bool)] = (0, 255, 0)
    return image


def _removed_mask_image(mask):
    image = np.zeros((*mask.shape, 3), dtype=np.uint8)
    image[mask.astype(bool)] = (0, 0, 255)
    return image


def _draw_correspondence(left_rgb, right_nir, points):
    left = left_rgb.copy()
    right = cv2.cvtColor(right_nir, cv2.COLOR_GRAY2BGR)
    panel = np.hstack([left.copy(), right.copy()])
    offset = left.shape[1]
    palette = [
        (255, 80, 80), (80, 255, 80), (80, 80, 255), (255, 255, 80),
        (255, 80, 255), (80, 255, 255), (180, 100, 255), (255, 180, 100),
    ]
    for i, point in enumerate(points):
        color = palette[i % len(palette)]
        lp = (point["x_left"], point["y"])
        rp = (point["x_right"], point["y"])
        cv2.circle(left, lp, 4, color, -1)
        cv2.circle(panel, lp, 4, color, -1)
        if point["right_in_bounds"]:
            cv2.circle(right, rp, 4, color, -1)
            cv2.circle(panel, (rp[0] + offset, rp[1]), 4, color, -1)
            cv2.line(panel, lp, (rp[0] + offset, rp[1]), color, 1)
        else:
            cv2.circle(left, lp, 7, (0, 0, 255), 2)
    return left, right, panel


def timestamp_pair_audit(left_ts, right_ts, frame_id):
    nominal_offset = float(np.median(right_ts - left_ts))
    target_right_ts = float(left_ts[frame_id]) + nominal_offset
    insertion = int(np.searchsorted(right_ts, target_right_ts))
    candidates = [
        index for index in (insertion - 1, insertion)
        if 0 <= index < len(right_ts)
    ]
    nearest = min(
        candidates,
        key=lambda index: abs(float(right_ts[index]) - target_right_ts),
    )
    return {
        "index_pair_right_frame_id": int(frame_id),
        "nearest_right_frame_id": int(nearest),
        "index_matches_nearest": bool(nearest == frame_id),
        "nearest_residual_ms": float(
            (float(right_ts[nearest]) - target_right_ts) / 1e6
        ),
    }


def _load_timestamp_audit(scene, stem, timestamp_root):
    if not timestamp_root:
        return {"available": False, "reason": "timestamp_root_not_found"}
    scene_dir = os.path.join(timestamp_root, scene)
    left_path = os.path.join(scene_dir, "rgb", "img_left_timestamp.txt")
    right_path = os.path.join(scene_dir, "nir", "img_right_timestamp.txt")
    if not os.path.exists(left_path) or not os.path.exists(right_path):
        return {"available": False, "reason": "timestamp_files_not_found"}
    frame_id = int(stem)
    left_ts = np.loadtxt(left_path, dtype=np.int64)
    right_ts = np.loadtxt(right_path, dtype=np.int64)
    if frame_id >= len(left_ts) or frame_id >= len(right_ts):
        return {"available": False, "reason": "frame_id_out_of_timestamp_range"}
    diff_ms = float((right_ts[frame_id] - left_ts[frame_id]) / 1e6)
    nominal_ms = float(np.median(right_ts - left_ts) / 1e6)
    result = {
        "available": True,
        "left_ts": int(left_ts[frame_id]),
        "right_ts": int(right_ts[frame_id]),
        "timestamp_diff_ms": diff_ms,
        "nominal_offset_ms": nominal_ms,
        "deviation_from_nominal_ms": abs(diff_ms - nominal_ms),
        "pairing_method": "same_original_frame_index",
    }
    result.update(timestamp_pair_audit(left_ts, right_ts, frame_id))
    return result


def _infer_timestamp_root():
    candidate = os.path.join(
        os.path.dirname(PROJECT_ROOT), "dataprocessing",
        "datasets_original", "sync_data",
    )
    return candidate if os.path.isdir(candidate) else None


def _combine_stats(sample_stats, label_key):
    valid = sum(item[label_key]["valid_points"] for item in sample_stats)
    oob = sum(item[label_key]["right_oob_points"] for item in sample_stats)
    arrays = [item[f"_{label_key}_values"] for item in sample_stats
              if item[f"_{label_key}_values"].size]
    if not arrays:
        return {
            "valid_points": 0, "right_oob_points": 0, "right_oob_ratio": 0.0,
            "disp_min": None, "disp_max": None, "disp_mean": None,
            "disp_p95": None, "disp_p99": None,
        }
    values = np.concatenate(arrays)
    return {
        "valid_points": int(valid),
        "right_oob_points": int(oob),
        "right_oob_ratio": float(oob / max(valid, 1)),
        "disp_min": float(values.min()),
        "disp_max": float(values.max()),
        "disp_mean": float(values.mean()),
        "disp_p95": float(np.percentile(values, 95)),
        "disp_p99": float(np.percentile(values, 99)),
    }


def _mask_filter_summary(sample_stats):
    before = sum(
        item["right_bound_filter"]["filtered_valid_before"]
        for item in sample_stats
    )
    after = sum(
        item["right_bound_filter"]["filtered_valid_after"]
        for item in sample_stats
    )
    total = sum(
        item["crop"]["height"] * item["crop"]["width"]
        for item in sample_stats
    )
    removed = before - after
    before_oob = sum(
        item["filtered_before_right_bound"]["right_oob_points"]
        for item in sample_stats
    )
    after_oob = sum(
        item["filtered_after_right_bound"]["right_oob_points"]
        for item in sample_stats
    )
    return {
        "num_samples": len(sample_stats),
        "valid_before": int(before),
        "valid_after": int(after),
        "removed_by_right_bound": int(removed),
        "valid_ratio_before": before / max(total, 1),
        "valid_ratio_after": after / max(total, 1),
        "right_oob_points_before": int(before_oob),
        "right_oob_points_after": int(after_oob),
        "right_oob_ratio": before_oob / max(before, 1),
    }


def _clean_sample_stats(stats):
    return {k: v for k, v in stats.items() if not k.startswith("_")}


def _select_crop(split_name, height, width, crop_height, crop_width, rng):
    if crop_height is None or crop_width is None:
        return 0, 0, height, width, "full"
    if height < crop_height or width < crop_width:
        raise ValueError(
            f"Image {height}x{width} smaller than crop {crop_height}x{crop_width}"
        )
    if split_name == "train":
        top = rng.randint(0, height - crop_height)
        left = rng.randint(0, width - crop_width)
        return top, left, crop_height, crop_width, "random"
    top = (height - crop_height) // 2
    left = (width - crop_width) // 2
    return top, left, crop_height, crop_width, "center"


def diagnose_sample(row, split_name, crop_height, crop_width, points_per_sample,
                    output_dir, rng, timestamp_root, disparity_vmax,
                    apply_right_bound_filter=False):
    left_rgb = cv2.imread(_absolute(row["left_rgb_path"]), cv2.IMREAD_COLOR)
    right_nir = cv2.imread(_absolute(row["right_nir_path"]), cv2.IMREAD_GRAYSCALE)
    if left_rgb is None or right_nir is None:
        raise FileNotFoundError(f"Cannot read image pair for {row['sample_id']}")
    with np.load(_absolute(row["label_path"])) as label:
        disp_f = label["disp_filtered_rect"].copy()
        valid_f = label["valid_filtered_mask"].copy().astype(bool)
        disp_s = label["disp_single_rect"].copy()
        valid_s = label["valid_single_mask"].copy().astype(bool)

    shapes = {left_rgb.shape[:2], right_nir.shape, disp_f.shape, valid_f.shape,
              disp_s.shape, valid_s.shape}
    if len(shapes) != 1:
        raise ValueError(f"Spatial shape mismatch for {row['sample_id']}: {shapes}")

    h, w = right_nir.shape
    top, left, ch, cw, crop_mode = _select_crop(
        split_name, h, w, crop_height, crop_width, rng
    )
    data = crop_sample(
        left_rgb, right_nir, disp_f, valid_f, disp_s, valid_s,
        top, left, ch, cw,
    )

    valid_f_before = data["valid_filtered"].copy()
    valid_s_before = data["valid_single"].copy()
    valid_f_after = _right_bound_filtered_mask(
        data["disp_filtered"], valid_f_before, max_disp=disparity_vmax
    )
    valid_s_after = _right_bound_filtered_mask(
        data["disp_single"], valid_s_before, max_disp=disparity_vmax
    )
    removed_f = valid_f_before & ~valid_f_after
    removed_s = valid_s_before & ~valid_s_after

    filtered_before_stats = geometry_stats(data["disp_filtered"], valid_f_before)
    single_before_stats = geometry_stats(data["disp_single"], valid_s_before)
    filtered_after_stats = geometry_stats(data["disp_filtered"], valid_f_after)
    single_after_stats = geometry_stats(data["disp_single"], valid_s_after)

    if apply_right_bound_filter:
        data["valid_filtered"] = valid_f_after
        data["valid_single"] = valid_s_after

    filtered_stats = geometry_stats(data["disp_filtered"], data["valid_filtered"])
    single_stats = geometry_stats(data["disp_single"], data["valid_single"])
    points = _sample_points(
        data["disp_filtered"], data["valid_filtered"], points_per_sample, rng
    )
    edge_ncc = _edge_ncc(data["left_rgb"], data["right_nir"], points)

    scene = row.get("scene_id") or row["sample_id"].split("/")[0]
    stem = row.get("stem") or row["sample_id"].split("/")[-1]
    sample_dir = os.path.join(output_dir, scene, stem)
    os.makedirs(sample_dir, exist_ok=True)
    left_points, right_points, panel = _draw_correspondence(
        data["left_rgb"], data["right_nir"], points
    )
    cv2.imwrite(os.path.join(sample_dir, "left_sampled_points.png"), left_points)
    cv2.imwrite(os.path.join(sample_dir, "right_corresponding_points.png"), right_points)
    cv2.imwrite(os.path.join(sample_dir, "correspondence_panel.png"), panel)
    cv2.imwrite(os.path.join(sample_dir, "valid_filtered_mask.png"),
                _mask_image(data["valid_filtered"]))
    cv2.imwrite(os.path.join(sample_dir, "valid_filtered_mask_raw.png"),
                _mask_image(valid_f_before))
    cv2.imwrite(os.path.join(sample_dir, "right_oob_filtered_points.png"),
                _removed_mask_image(removed_f))
    cv2.imwrite(os.path.join(sample_dir, "valid_single_mask.png"),
                _mask_image(data["valid_single"]))
    cv2.imwrite(os.path.join(sample_dir, "sparse_gt_filtered.png"),
                _heatmap(data["disp_filtered"], data["valid_filtered"], disparity_vmax))
    cv2.imwrite(os.path.join(sample_dir, "sparse_gt_single.png"),
                _heatmap(data["disp_single"], data["valid_single"], disparity_vmax))

    timestamp = _load_timestamp_audit(scene, stem, timestamp_root)
    stats = {
        "sample_id": row["sample_id"],
        "scene_id": scene,
        "stem": stem,
        "source_shape": [h, w],
        "crop": {
            "mode": crop_mode, "top": top, "left": left,
            "height": ch, "width": cw,
        },
        "filtered": filtered_stats,
        "single": single_stats,
        "filtered_before_right_bound": filtered_before_stats,
        "single_before_right_bound": single_before_stats,
        "filtered_after_right_bound": filtered_after_stats,
        "single_after_right_bound": single_after_stats,
        "right_bound_filter": {
            "applied_to_sample_masks": bool(apply_right_bound_filter),
            "filtered_removed_points": int(removed_f.sum()),
            "single_removed_points": int(removed_s.sum()),
            "filtered_valid_before": int(valid_f_before.sum()),
            "filtered_valid_after": int(valid_f_after.sum()),
            "single_valid_before": int(valid_s_before.sum()),
            "single_valid_after": int(valid_s_after.sum()),
        },
        "sampled_points": points,
        "edge_patch_ncc": edge_ncc,
        "timestamp": timestamp,
        "visualization_dir": os.path.relpath(sample_dir, PROJECT_ROOT),
        "_filtered_values": data["disp_filtered"][data["valid_filtered"]],
        "_single_values": data["disp_single"][data["valid_single"]],
        "_filtered_before_right_bound_values": data["disp_filtered"][valid_f_before],
        "_single_before_right_bound_values": data["disp_single"][valid_s_before],
        "_filtered_after_right_bound_values": data["disp_filtered"][valid_f_after],
        "_single_after_right_bound_values": data["disp_single"][valid_s_after],
    }
    return stats


def parse_args():
    parser = argparse.ArgumentParser(
        description="Diagnose GT disparity correspondence geometry."
    )
    parser.add_argument("--config", default="config/baseline_hourglass.yaml")
    parser.add_argument("--split", default="val")
    parser.add_argument("--num_samples", type=int, default=5,
                        help="0 means all samples in the selected split.")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Alias cap for selected samples; overrides --num_samples when set.")
    parser.add_argument("--use-all-available", action="store_true",
                        help="Use all samples from the selected split.")
    parser.add_argument("--points_per_sample", type=int, default=30)
    parser.add_argument("--output_dir", default="outputs/gt_correspondence")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--full_image", action="store_true",
                        help="Audit full images instead of configured crop policy.")
    parser.add_argument("--apply_right_bound_filter", action="store_true",
                        help="Apply the new right-bound-valid mask before reporting final stats.")
    parser.add_argument("--timestamp_root", default=None,
                        help="Directory containing <scene>/rgb|nir timestamp files.")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg, config_path = load_config(args.config)
    dataset_cfg = cfg["dataset"]
    manifest_path = dataset_cfg["manifest_file"]
    split_path = dataset_cfg["split_file"]
    if args.split == "diagnostic_all" or args.use_all_available:
        _, matched_rows, index_summary = inspect_diagnostic_index(
            args.config,
            split=args.split,
            use_all_available=True,
            max_samples=0,
        )
        manifest = {row["sample_id"]: row for row in matched_rows}
        split_ids = list(manifest)
        split_available = index_summary["num_matched_samples"]
    else:
        manifest = load_manifest(manifest_path)
        split_ids = load_split_ids(split_path, args.split)
        missing = [sid for sid in split_ids if sid not in manifest]
        if missing:
            raise KeyError(f"{len(missing)} split samples missing from manifest")
        split_available = len(split_ids)

    rng = random.Random(args.seed)
    selected_ids = list(split_ids)
    if not args.use_all_available:
        sample_cap = args.max_samples if args.max_samples is not None else args.num_samples
        if sample_cap > 0 and sample_cap < len(selected_ids):
            selected_ids = rng.sample(selected_ids, sample_cap)

    output_dir = _absolute(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    timestamp_root = _absolute(args.timestamp_root) if args.timestamp_root else _infer_timestamp_root()
    crop_height = None if args.full_image else dataset_cfg.get("crop_height")
    crop_width = None if args.full_image else dataset_cfg.get("crop_width")
    disparity_vmax = float(cfg.get("geometry", {}).get("max_disp", 192))

    print("=" * 70)
    print("GT Correspondence Geometry Diagnosis")
    print("=" * 70)
    print(f"Config:         {config_path}")
    crop_split = "val" if args.split == "diagnostic_all" else args.split
    print(f"Split:          {args.split} ({split_available} available)")
    print(f"Selected:       {len(selected_ids)}")
    print(f"Crop policy:    {'full image' if args.full_image else crop_split}")
    print(f"Timestamp root: {timestamp_root or 'not found'}")
    print(f"Output:         {output_dir}")

    sample_stats = []
    for index, sid in enumerate(selected_ids, 1):
        stats = diagnose_sample(
            manifest[sid], crop_split, crop_height, crop_width,
            args.points_per_sample, output_dir, rng, timestamp_root,
            disparity_vmax, apply_right_bound_filter=args.apply_right_bound_filter,
        )
        sample_stats.append(stats)
        print(
            f"[{index:03d}/{len(selected_ids):03d}] {sid}  "
            f"filtered_valid={stats['filtered']['valid_points']:,}  "
            f"right_oob={stats['filtered']['right_oob_ratio']:.3%}"
        )

    per_scene_samples = defaultdict(list)
    for stats in sample_stats:
        per_scene_samples[stats["scene_id"]].append(stats)
    per_scene = {}
    for scene, items in sorted(per_scene_samples.items()):
        per_scene[scene] = {
            "samples": len(items),
            "mask_filtering": _mask_filter_summary(items),
            "filtered": _combine_stats(items, "filtered"),
            "single": _combine_stats(items, "single"),
            "filtered_before_right_bound": _combine_stats(
                items, "filtered_before_right_bound"
            ),
            "filtered_after_right_bound": _combine_stats(
                items, "filtered_after_right_bound"
            ),
            "timestamp_available_samples": sum(
                item["timestamp"].get("available", False) for item in items
            ),
            "timestamp_diff_ms": [
                item["timestamp"]["timestamp_diff_ms"] for item in items
                if item["timestamp"].get("available", False)
            ],
        }

    global_filtered = _combine_stats(sample_stats, "filtered")
    global_single = _combine_stats(sample_stats, "single")
    global_filtered_before = _combine_stats(sample_stats, "filtered_before_right_bound")
    global_filtered_after = _combine_stats(sample_stats, "filtered_after_right_bound")
    global_mask_filtering = _mask_filter_summary(sample_stats)
    verdict = {
        "right_oob_check": (
            "PASS" if global_filtered["right_oob_points"] == 0 else "FAIL"
        ),
        "visual_correspondence_check": "REQUIRES_MANUAL_REVIEW",
        "feature_cost_volume_review_allowed": False,
        "feature_cost_volume_review_gate": (
            "BLOCKED_BY_RIGHT_OOB" if global_filtered["right_oob_points"] > 0
            else "CONDITIONAL_AFTER_MANUAL_VISUAL_REVIEW"
        ),
        "note": (
            "Edge patch NCC is only an auxiliary cross-modal structure metric; "
            "inspect correspondence_panel.png before accepting geometry."
        ),
    }
    summary = {
        "config": os.path.relpath(config_path, PROJECT_ROOT),
        "manifest": manifest_path,
        "split_file": split_path,
        "split": args.split,
        "selected_samples": len(sample_stats),
        "points_per_sample": args.points_per_sample,
        "crop_policy": "full" if args.full_image else (
            "random" if args.split == "train" else "center"
        ),
        "timestamp_root": timestamp_root,
        "global": {"filtered": global_filtered, "single": global_single},
        "mask_filtering": {
            **global_mask_filtering,
            "valid_ratio_before_right_bound_filter": (
                global_mask_filtering["valid_ratio_before"]
            ),
            "valid_ratio_after_right_bound_filter": (
                global_mask_filtering["valid_ratio_after"]
            ),
            "right_oob_ratio_before_filter": (
                global_filtered_before["right_oob_ratio"]
            ),
            "right_oob_ratio_after_filter": (
                global_filtered_after["right_oob_ratio"]
            ),
        },
        "per_scene": per_scene,
        "samples": [_clean_sample_stats(item) for item in sample_stats],
        "verdict": verdict,
    }
    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("-" * 70)
    print(f"Filtered valid points: {global_filtered['valid_points']:,}")
    print(
        f"Filtered right OOB:    {global_filtered['right_oob_points']:,} "
        f"({global_filtered['right_oob_ratio']:.3%})"
    )
    print(
        "Filtered disparity:    "
        f"min={global_filtered['disp_min']:.3f}, "
        f"max={global_filtered['disp_max']:.3f}, "
        f"mean={global_filtered['disp_mean']:.3f}, "
        f"p95={global_filtered['disp_p95']:.3f}, "
        f"p99={global_filtered['disp_p99']:.3f}"
    )
    print(f"Summary:                {summary_path}")
    print("Manual review required: correspondence_panel.png")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
