"""Build a clean manifest of all usable stereo samples.

Scans the dataset directory tree, validates every sample, records
per-sample statistics, and writes a unified manifest.

Usage:
    python split/build_clean_manifest.py
    python split/build_clean_manifest.py --dataset_root datasets
    python split/build_clean_manifest.py --output metadata/clean_manifest.csv
    python split/build_clean_manifest.py --min_valid_filtered_ratio 0.001
    python split/build_clean_manifest.py --format json
"""

import sys
import os
import json
import csv
import argparse
import fnmatch
from collections import defaultdict

import numpy as np

# ── Project root ────────────────────────────────────────────
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)


# ════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════

REQUIRED_LABEL_KEYS = [
    "disp_filtered_rect",
    "valid_filtered_mask",
    "disp_single_rect",
    "valid_single_mask",
]

SKIP_REASONS = defaultdict(int)


def _record_skip(reason):
    SKIP_REASONS[reason] += 1


def parse_frame_id(filename):
    """Extract frame ID from a filename like '000042.png' or '000042_label.npz'.

    Returns the bare integer frame ID, or None if parsing fails.
    """
    base = os.path.splitext(os.path.basename(filename))[0]
    base = base.replace("_label", "")
    try:
        return int(base)
    except (ValueError, TypeError):
        return None


def validate_label(npz_path, min_valid_filtered_ratio=0.001):
    """Validate a label NPZ file.  Returns (ok, stats_dict, reason).

    stats_dict contains per-sample statistics if ok=True.
    """
    try:
        data = np.load(npz_path, allow_pickle=False)
    except Exception as e:
        return False, {}, f"np.load failed: {e}"

    # Check required keys
    missing = [k for k in REQUIRED_LABEL_KEYS if k not in data]
    if missing:
        return False, {}, f"missing keys: {missing}"

    disp_f = data["disp_filtered_rect"]
    valid_f = data["valid_filtered_mask"]
    disp_s = data["disp_single_rect"]
    valid_s = data["valid_single_mask"]

    # Shape consistency
    H, W = disp_f.shape
    if valid_f.shape != (H, W):
        return False, {}, (
            f"valid_filtered_mask shape {valid_f.shape} != "
            f"disp_filtered shape ({H},{W})"
        )
    if disp_s.shape != (H, W):
        return False, {}, f"disp_single shape {disp_s.shape} != ({H},{W})"
    if valid_s.shape != (H, W):
        return False, {}, f"valid_single shape {valid_s.shape} != ({H},{W})"

    # Finite check
    disp_f_fin = np.isfinite(disp_f).all()
    disp_s_fin = np.isfinite(disp_s).all()
    if not disp_f_fin:
        return False, {}, "disp_filtered contains NaN/Inf"
    if not disp_s_fin:
        return False, {}, "disp_single contains NaN/Inf"

    # Valid ratio
    n_total = valid_f.size
    n_valid_f = int(valid_f.sum())
    n_valid_s = int(valid_s.sum())
    ratio_f = n_valid_f / n_total if n_total > 0 else 0.0
    ratio_s = n_valid_s / n_total if n_total > 0 else 0.0

    if ratio_f < min_valid_filtered_ratio:
        return False, {}, (
            f"valid_filtered_ratio={ratio_f:.6f} < "
            f"min={min_valid_filtered_ratio}"
        )

    # Disparity statistics (over valid pixels only)
    disp_f_valid = disp_f[valid_f]
    if n_valid_f == 0:
        disp_f_min = disp_f_max = disp_f_mean = disp_f_p95 = 0.0
    else:
        disp_f_min = float(disp_f_valid.min())
        disp_f_max = float(disp_f_valid.max())
        disp_f_mean = float(disp_f_valid.mean())
        disp_f_p95 = float(np.percentile(disp_f_valid, 95))

    stats = {
        "disp_filtered_exists":       True,
        "disp_single_exists":         True,
        "valid_filtered_mask_exists": True,
        "valid_single_mask_exists":   True,
        "valid_filtered_ratio":       round(ratio_f, 6),
        "valid_single_ratio":         round(ratio_s, 6),
        "disp_filtered_min":          round(disp_f_min, 4),
        "disp_filtered_max":          round(disp_f_max, 4),
        "disp_filtered_mean":         round(disp_f_mean, 4),
        "disp_filtered_p95":          round(disp_f_p95, 4),
        "image_height":               H,
        "image_width":                W,
    }
    return True, stats, ""


# ════════════════════════════════════════════════════════════
# Scene discovery
# ════════════════════════════════════════════════════════════

def discover_scenes(dataset_root):
    """Find all scene directories under sync_data/ and proj_data/.

    Returns a sorted list of scene names that exist in both trees.
    """
    sync_dir = os.path.join(dataset_root, "sync_data")
    proj_dir = os.path.join(dataset_root, "proj_data")

    if not os.path.isdir(sync_dir):
        print(f"[WARNING] sync_data not found at {sync_dir}")
        return []
    if not os.path.isdir(proj_dir):
        print(f"[WARNING] proj_data not found at {proj_dir}")
        return []

    sync_scenes = set(
        d for d in os.listdir(sync_dir)
        if os.path.isdir(os.path.join(sync_dir, d))
    )
    proj_scenes = set(
        d for d in os.listdir(proj_dir)
        if os.path.isdir(os.path.join(proj_dir, d))
    )

    common = sorted(sync_scenes & proj_scenes)
    only_sync = sync_scenes - proj_scenes
    only_proj = proj_scenes - sync_scenes

    if only_sync:
        print(f"[WARNING] Scenes in sync_data only (no labels): {sorted(only_sync)}")
    if only_proj:
        print(f"[WARNING] Scenes in proj_data only (no images): {sorted(only_proj)}")

    return common


def collect_scene_samples(dataset_root, scene_id):
    """Collect (left_path, right_path, label_path, frame_id) for a scene.

    Only returns samples where all three files exist.
    """
    sync_dir = os.path.join(dataset_root, "sync_data", scene_id)
    proj_dir = os.path.join(dataset_root, "proj_data", scene_id)

    left_dir = os.path.join(sync_dir, "rgb", "img_left")
    right_dir = os.path.join(sync_dir, "nir", "img_right")
    label_dir = os.path.join(proj_dir, "rgb", "label_rect_npz")

    if not os.path.isdir(left_dir):
        print(f"  [WARNING] left_dir missing: {left_dir}")
        return []
    if not os.path.isdir(right_dir):
        print(f"  [WARNING] right_dir missing: {right_dir}")
        return []
    if not os.path.isdir(label_dir):
        print(f"  [WARNING] label_dir missing: {label_dir}")
        return []

    # Collect stems
    left_files = set(f for f in os.listdir(left_dir) if f.endswith(".png"))
    right_files = set(f for f in os.listdir(right_dir) if f.endswith(".png"))
    label_files = set(f for f in os.listdir(label_dir) if f.endswith("_label.npz"))

    left_stems = {f.replace(".png", "") for f in left_files}
    right_stems = {f.replace(".png", "") for f in right_files}
    label_stems = {f.replace("_label.npz", "") for f in label_files}

    common_stems = sorted(left_stems & right_stems & label_stems,
                          key=lambda s: parse_frame_id(s) or 0)

    # Report orphans
    only_left = left_stems - right_stems - label_stems
    only_right = right_stems - left_stems - label_stems
    only_label = label_stems - left_stems - right_stems
    missing_right = (left_stems & label_stems) - right_stems
    missing_label = (left_stems & right_stems) - label_stems

    for stem in only_left:
        _record_skip(f"orphan_left:{stem}")
    for stem in only_right:
        _record_skip(f"orphan_right:{stem}")
    for stem in only_label:
        _record_skip(f"orphan_label:{stem}")
    for stem in missing_right:
        _record_skip(f"missing_right:{stem}")
    for stem in missing_label:
        _record_skip(f"missing_label:{stem}")

    samples = []
    for stem in common_stems:
        frame_id = parse_frame_id(stem)
        samples.append((
            os.path.join(left_dir, f"{stem}.png"),
            os.path.join(right_dir, f"{stem}.png"),
            os.path.join(label_dir, f"{stem}_label.npz"),
            frame_id,
            stem,
        ))

    return samples


# ════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Build clean manifest of usable stereo samples."
    )
    parser.add_argument(
        "--dataset_root", default=os.path.join(_project_root, "datasets"),
        help="Root directory containing sync_data/ and proj_data/."
    )
    parser.add_argument(
        "--output",
        default=os.path.join(_project_root, "metadata", "clean_manifest.csv"),
        help="Output file path (.csv or .json)."
    )
    parser.add_argument(
        "--format", default="csv", choices=["csv", "json"],
        help="Output format (default: csv)."
    )
    parser.add_argument(
        "--min_valid_filtered_ratio", type=float, default=0.001,
        help="Minimum valid_filtered_ratio to accept a sample."
    )
    args = parser.parse_args()

    # Determine format from extension if not explicit
    fmt = args.format
    out_path = args.output
    if out_path.endswith(".json"):
        fmt = "json"
    elif out_path.endswith(".csv"):
        fmt = "csv"

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    print("=" * 55)
    print("Clean Manifest Builder")
    print("=" * 55)
    print(f"Dataset root:     {args.dataset_root}")
    print(f"Min valid ratio:  {args.min_valid_filtered_ratio}")
    print(f"Output:           {out_path}  (format={fmt})")

    # ── 1. Discover scenes ──────────────────────────────────
    print(f"\n[1] Discovering scenes ...")
    scenes = discover_scenes(args.dataset_root)
    print(f"  Found {len(scenes)} scene(s): {scenes}")
    if not scenes:
        print("  No scenes found. Exiting.")
        sys.exit(1)

    # ── 2. Collect & validate samples ──────────────────────
    print(f"\n[2] Validating samples ...")
    all_rows = []
    scene_stats = {}

    for scene_id in scenes:
        print(f"\n  Scene: {scene_id}")
        samples = collect_scene_samples(args.dataset_root, scene_id)
        print(f"    candidate stems: {len(samples)}")

        n_accepted = 0
        n_skipped = 0
        scene_disp_mins = []
        scene_disp_maxs = []
        scene_valid_ratios = []

        for left_path, right_path, label_path, frame_id, stem in samples:
            ok, stats, reason = validate_label(
                label_path, min_valid_filtered_ratio=args.min_valid_filtered_ratio
            )

            if not ok:
                _record_skip(f"{scene_id}:{stem}:{reason}")
                n_skipped += 1
                continue

            sample_id = f"{scene_id}/{stem}"
            row = {
                "sample_id":          sample_id,
                "scene_id":           scene_id,
                "frame_id":           frame_id,
                "stem":               stem,
                "left_rgb_path":      left_path,
                "right_nir_path":     right_path,
                "label_path":         label_path,
                **stats,
            }
            all_rows.append(row)
            n_accepted += 1

            scene_disp_mins.append(stats["disp_filtered_min"])
            scene_disp_maxs.append(stats["disp_filtered_max"])
            scene_valid_ratios.append(stats["valid_filtered_ratio"])

        scene_stats[scene_id] = {
            "accepted": n_accepted,
            "skipped":  n_skipped,
            "disp_min": round(min(scene_disp_mins), 2) if scene_disp_mins else 0,
            "disp_max": round(max(scene_disp_maxs), 2) if scene_disp_maxs else 0,
            "valid_ratio_mean": (
                round(np.mean(scene_valid_ratios), 4)
                if scene_valid_ratios else 0
            ),
        }
        print(f"    accepted: {n_accepted}  skipped: {n_skipped}")

    # ── 3. Sort ─────────────────────────────────────────────
    all_rows.sort(key=lambda r: (r["scene_id"],
                                 r["frame_id"] if r["frame_id"] is not None else 0,
                                 r["stem"]))

    # ── 4. Write output ────────────────────────────────────
    print(f"\n[3] Writing manifest ...")
    if fmt == "csv":
        _write_csv(out_path, all_rows)
    else:
        _write_json(out_path, all_rows, scene_stats, args, SKIP_REASONS)
    print(f"  {len(all_rows)} samples -> {out_path}")

    # ── 5. Summary ─────────────────────────────────────────
    print(f"\n[4] Summary")
    print("=" * 55)
    total_accepted = sum(s["accepted"] for s in scene_stats.values())
    total_skipped = sum(s["skipped"] for s in scene_stats.values())
    print(f"  Total accepted:   {total_accepted}")
    print(f"  Total skipped:    {total_skipped}")
    print(f"  Total scenes:     {len(scenes)}")
    print()

    for scene_id, st in scene_stats.items():
        print(f"  [{scene_id}]")
        print(f"    accepted:          {st['accepted']}")
        print(f"    disp_filtered:     [{st['disp_min']:.1f}, "
              f"{st['disp_max']:.1f}] px")
        print(f"    mean valid_ratio:  {st['valid_ratio_mean']:.4f}")

    if SKIP_REASONS:
        print(f"\n  Skip reasons (top 10):")
        sorted_reasons = sorted(SKIP_REASONS.items(), key=lambda x: -x[1])
        for reason, count in sorted_reasons[:10]:
            print(f"    [{count:5d}]  {reason[:80]}")
        if len(sorted_reasons) > 10:
            print(f"    ... and {len(sorted_reasons) - 10} more reason types.")

    print(f"\n{'=' * 55}")
    print("Done.")
    print("=" * 55)


# ════════════════════════════════════════════════════════════
# Output writers
# ════════════════════════════════════════════════════════════

CSV_COLUMNS = [
    "sample_id", "scene_id", "frame_id", "stem",
    "left_rgb_path", "right_nir_path", "label_path",
    "disp_filtered_exists", "disp_single_exists",
    "valid_filtered_mask_exists", "valid_single_mask_exists",
    "valid_filtered_ratio", "valid_single_ratio",
    "disp_filtered_min", "disp_filtered_max",
    "disp_filtered_mean", "disp_filtered_p95",
    "image_height", "image_width",
]


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_json(path, rows, scene_stats, args, skip_reasons):
    payload = {
        "version": 1,
        "dataset_root": os.path.abspath(args.dataset_root),
        "min_valid_filtered_ratio": args.min_valid_filtered_ratio,
        "summary": {
            "total_accepted": len(rows),
            "total_skipped": sum(s["skipped"] for s in scene_stats.values()),
            "num_scenes": len(scene_stats),
        },
        "scene_stats": {
            sid: {k: v for k, v in st.items()}
            for sid, st in scene_stats.items()
        },
        "skip_reasons": dict(skip_reasons),
        "samples": rows,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)


# ════════════════════════════════════════════════════════════
# Entry point
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    main()
