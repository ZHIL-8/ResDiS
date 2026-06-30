"""Generate scene-aware temporal validation windows split from a clean manifest.

Usage:
    python split/generate_train_val_split.py
    python split/generate_train_val_split.py --manifest metadata/clean_manifest.csv
    python split/generate_train_val_split.py --val_ratio 0.10 --gap_frames 64
    python split/generate_train_val_split.py --output splits/my_split.json
"""

import sys
import os
import json
import csv
import argparse
import math
from collections import defaultdict

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)


# ════════════════════════════════════════════════════════════
# Window configuration per scene size
# ════════════════════════════════════════════════════════════

def get_val_window_count(num_samples):
    """Return the recommended number of validation windows for a scene.

    Fewer than 200 samples: 1 window
    200 – 1000:             2 windows
    1000 – 3000:            2 windows
    over 3000:              3 windows
    """
    if num_samples < 200:
        return 1
    elif num_samples <= 3000:
        return 2
    else:
        return 3


def compute_window_positions(num_samples, num_windows, window_size):
    """Return centre indices for validation windows, evenly spaced.

    Args:
        num_samples:  total frames in the scene (sorted).
        num_windows:  number of val windows.
        window_size:  frames per window.

    Returns:
        list of (start_idx, end_idx) in frame-index space (0-based).
    """
    if num_windows == 1:
        centre = num_samples // 2
    else:
        # Evenly spaced centres in [window_size//2, N - window_size//2]
        margin = window_size // 2
        low = margin
        high = num_samples - margin - 1
        if high <= low:
            centre = num_samples // 2
        else:
            centres = [low + i * (high - low) / (num_windows - 1)
                       for i in range(num_windows)]
            centre = int(round(centres[num_windows // 2]))  # use mid as template
            centres = [int(round(low + i * (high - low) / (num_windows - 1)))
                       for i in range(num_windows)]
            pass

    # Rebuild: space evenly
    margin = window_size // 2
    low = margin
    high = num_samples - margin - 1
    if high <= low:
        # Degenerate: put one window in the middle
        start = max(0, (num_samples - window_size) // 2)
        return [(start, start + window_size - 1)]

    centres = [int(round(low + i * (high - low) / max(num_windows - 1, 1)))
               for i in range(num_windows)]

    windows = []
    for c in centres:
        start = max(0, c - window_size // 2)
        end = min(num_samples - 1, start + window_size - 1)
        start = max(0, end - window_size + 1)
        windows.append((start, end))
    return windows


# ════════════════════════════════════════════════════════════
# Split builder
# ════════════════════════════════════════════════════════════

def build_split(manifest_rows, val_ratio=0.10, gap_frames=64):
    """Build train/val/ignored split from manifest rows.

    Args:
        manifest_rows:  list of dicts with scene_id, frame_id, sample_id, ...
        val_ratio:      target validation ratio.
        gap_frames:     number of frames to ignore before and after each
                        val window.

    Returns:
        (split_dict, summary_dict)
    """
    # ── Group by scene ────────────────────────────────────
    scenes = defaultdict(list)
    for row in manifest_rows:
        scenes[row["scene_id"]].append(row)

    for sid in scenes:
        scenes[sid].sort(key=lambda r: (r["frame_id"] if r["frame_id"] is not None
                                         else int(r.get("stem", "0"))))

    all_train = []
    all_val = []
    all_ignored = []
    scene_info = {}

    # ── Process each scene ─────────────────────────────────
    for scene_id in sorted(scenes.keys()):
        frames = scenes[scene_id]
        N = len(frames)
        target_val_count = max(1, int(round(N * val_ratio)))
        num_windows = get_val_window_count(N)

        window_size = max(1, target_val_count // num_windows)

        # Recalculate target to stay close to val_ratio
        actual_val_approx = window_size * num_windows
        if actual_val_approx > target_val_count * 1.3:
            window_size = max(1, target_val_count // num_windows)
        if window_size * num_windows > N * 0.25:
            window_size = max(1, int(N * val_ratio / num_windows))

        # Safety: ensure window doesn't exceed scene
        max_window = max(1, (N - 2 * gap_frames * num_windows) // num_windows)
        if window_size > max_window:
            print(f"  [WARNING] {scene_id}: window_size {window_size} > "
                  f"max {max_window}; clamping.")
            window_size = max(1, max_window)

        pos = compute_window_positions(N, num_windows, window_size)

        # Build sets for fast lookup
        val_indices = set()
        gap_indices = set()

        for start, end in pos:
            for i in range(start, end + 1):
                val_indices.add(i)

        # Gap before and after each window
        for start, end in pos:
            for i in range(max(0, start - gap_frames), start):
                if i not in val_indices:
                    gap_indices.add(i)
            for i in range(end + 1, min(N, end + 1 + gap_frames)):
                if i not in val_indices:
                    gap_indices.add(i)

        # Train = everything else
        train_indices = set(range(N)) - val_indices - gap_indices

        # ── Collect per-index assignments ──────────────────
        scene_train = []
        scene_val = []
        scene_ignored = []

        for i, row in enumerate(frames):
            entry = {
                "scene_id":  scene_id,
                "sample_id": row["sample_id"],
                "frame_id":  row["frame_id"],
            }
            if i in val_indices:
                all_val.append(entry)
                scene_val.append(row["sample_id"])
            elif i in gap_indices:
                all_ignored.append(entry)
                scene_ignored.append(row["sample_id"])
            else:
                all_train.append(entry)
                scene_train.append(row["sample_id"])

        # ── Build window descriptions ──────────────────────
        val_windows = []
        for start, end in pos:
            val_windows.append({
                "start_frame": frames[start]["frame_id"],
                "end_frame":   frames[end]["frame_id"],
                "start_idx":   start,
                "end_idx":     end,
                "num_samples": end - start + 1,
            })

        scene_info[scene_id] = {
            "total":        N,
            "train":        len(scene_train),
            "val":          len(scene_val),
            "ignored_gap":  len(scene_ignored),
            "val_windows":  val_windows,
        }

        print(f"  [{scene_id}]  total={N}  train={len(scene_train)}  "
              f"val={len(scene_val)}  ignored_gap={len(scene_ignored)}  "
              f"windows={num_windows}×{window_size}")

    # ── Build full split dict ──────────────────────────────
    split_dict = {
        "split_name": "main_train_val_scene_temporal_gap64",
        "strategy":    "scene_aware_temporal_validation_windows",
        "val_ratio":   val_ratio,
        "gap_frames":  gap_frames,
        "scenes":      scene_info,
        "train":       all_train,
        "val":         all_val,
        "ignored":     all_ignored,
    }

    # Summary
    total_train = len(all_train)
    total_val = len(all_val)
    total_ignored = len(all_ignored)
    total_all = total_train + total_val + total_ignored

    summary = {
        "split_name":       split_dict["split_name"],
        "total_samples":    total_all,
        "train_samples":    total_train,
        "train_pct":        round(total_train / total_all * 100, 2),
        "val_samples":      total_val,
        "val_pct":          round(total_val / total_all * 100, 2),
        "ignored_samples":  total_ignored,
        "ignored_pct":      round(total_ignored / total_all * 100, 2),
        "num_scenes":       len(scene_info),
        "per_scene":        scene_info,
    }

    return split_dict, summary


# ════════════════════════════════════════════════════════════
# Validation
# ════════════════════════════════════════════════════════════

def validate_split(split_dict, summary):
    """Check the split for correctness.  Prints warnings / errors."""
    errors = []
    train_ids = {s["sample_id"] for s in split_dict["train"]}
    val_ids = {s["sample_id"] for s in split_dict["val"]}
    ignored_ids = {s["sample_id"] for s in split_dict["ignored"]}

    # No overlap
    if train_ids & val_ids:
        errors.append(f"Overlap train/val: {train_ids & val_ids}")
    if train_ids & ignored_ids:
        errors.append(f"Overlap train/ignored: {len(train_ids & ignored_ids)}")
    if val_ids & ignored_ids:
        errors.append(f"Overlap val/ignored: {len(val_ids & ignored_ids)}")

    # Each scene has train and val
    for sid, info in split_dict["scenes"].items():
        if info["train"] == 0:
            errors.append(f"Scene '{sid}' has 0 train samples")
        if info["val"] == 0:
            errors.append(f"Scene '{sid}' has 0 val samples")

    # Total consistency
    total = (split_dict["scenes"][sid]["total"] for sid in split_dict["scenes"])
    total_expected = sum(total)
    total_actual = len(train_ids) + len(val_ids) + len(ignored_ids)
    if total_expected != total_actual:
        errors.append(f"Total mismatch: expected {total_expected}, "
                      f"got {total_actual}")

    if errors:
        print(f"\n[VALIDATION ERRORS]")
        for e in errors:
            print(f"  !! {e}")
        return False

    print(f"\n[VALIDATION] All checks passed. "
          f"(train={len(train_ids)}, val={len(val_ids)}, "
          f"ignored={len(ignored_ids)})")
    return True


# ════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Generate scene-aware temporal validation windows split."
    )
    parser.add_argument(
        "--manifest",
        default=os.path.join(_project_root, "metadata", "clean_manifest.csv"),
        help="Path to clean_manifest.csv."
    )
    parser.add_argument(
        "--output",
        default=os.path.join(_project_root, "splits",
                             "main_train_val_scene_temporal_gap64.json"),
        help="Output split JSON path."
    )
    parser.add_argument(
        "--val_ratio", type=float, default=0.10,
        help="Target validation ratio (default 0.10)."
    )
    parser.add_argument(
        "--gap_frames", type=int, default=64,
        help="Gap frames before/after each val window (default 64)."
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (reserved for future shuffle; currently unused)."
    )
    args = parser.parse_args()

    out_dir = os.path.dirname(args.output)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 55)
    print("Train / Val Split Generator")
    print("=" * 55)
    print(f"Manifest:    {args.manifest}")
    print(f"Val ratio:   {args.val_ratio}")
    print(f"Gap frames:  {args.gap_frames}")
    print(f"Output:      {args.output}")

    # ── 1. Load manifest ───────────────────────────────────
    print(f"\n[1] Loading manifest ...")
    if not os.path.exists(args.manifest):
        print(f"ERROR: manifest not found: {args.manifest}")
        sys.exit(1)

    rows = []
    with open(args.manifest, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["frame_id"] = int(row["frame_id"]) if row.get("frame_id") else None
            rows.append(row)

    print(f"  {len(rows)} samples loaded.")

    # ── 2. Build split ────────────────────────────────────
    print(f"\n[2] Building split ...")
    split_dict, summary = build_split(rows, args.val_ratio, args.gap_frames)

    # ── 3. Validate ────────────────────────────────────────
    print(f"\n[3] Validating ...")
    if not validate_split(split_dict, summary):
        print("Split validation FAILED. Aborting.")
        sys.exit(1)

    # ── 4. Write outputs ───────────────────────────────────
    print(f"\n[4] Writing outputs ...")
    # Add seed to split dict
    split_dict["seed"] = args.seed

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(split_dict, f, indent=2, ensure_ascii=False, default=str)
    print(f"  Split:  {args.output}")

    summary_path = args.output.replace(".json", "_summary.json")
    summary["manifest_path"] = os.path.abspath(args.manifest)
    summary["output_path"] = os.path.abspath(args.output)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"  Summary: {summary_path}")

    # ── 5. Print summary ───────────────────────────────────
    print(f"\n[5] Summary")
    print("=" * 55)
    print(f"  Total:     {summary['total_samples']}")
    print(f"  Train:     {summary['train_samples']}  "
          f"({summary['train_pct']}%)")
    print(f"  Val:       {summary['val_samples']}  "
          f"({summary['val_pct']}%)")
    print(f"  Ignored:   {summary['ignored_samples']}  "
          f"({summary['ignored_pct']}%)")
    print(f"  Scenes:    {summary['num_scenes']}")

    print(f"\n{'=' * 55}")
    print("Done.")
    print("=" * 55)


if __name__ == "__main__":
    main()
