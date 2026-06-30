"""Sanity check for train/val split against the clean manifest.

Validates:
  1. Completeness: no overlap, all samples accounted, paths exist, per-scene coverage.
  2. Counts: per-set and per-scene totals + val ratios.
  3. Label distribution: disparity & valid_ratio stats for train vs val.
  4. Temporal leakage: frame-id distance from val to nearest train.

Usage:
    python scripts/sanity_check_split.py
    python scripts/sanity_check_split.py --manifest metadata/clean_manifest.csv --split splits/main_train_val_scene_temporal_gap64.json
"""

import sys
import os
import json
import csv
import argparse
import math
import numpy as np
from collections import defaultdict
from datetime import datetime

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)


# ════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════

def _load_manifest(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row["frame_id"] = (int(row["frame_id"])
                               if row.get("frame_id") else None)
            for fkey in ("valid_filtered_ratio", "valid_single_ratio",
                         "disp_filtered_min", "disp_filtered_max",
                         "disp_filtered_mean", "disp_filtered_p95",
                         "image_height", "image_width"):
                if row.get(fkey):
                    row[fkey] = float(row[fkey])
            rows.append(row)
    return rows


def _load_split(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _make_lookup(manifest_rows):
    """Build sample_id -> row dict from manifest."""
    return {r["sample_id"]: r for r in manifest_rows}


def _stats_str(values):
    """Pretty-print a list of floats."""
    a = np.array(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return "n=0"
    return (f"n={len(a)}  mean={a.mean():.4f}  median={np.median(a):.4f}  "
            f"p10={np.percentile(a, 10):.4f}  p90={np.percentile(a, 90):.4f}  "
            f"min={a.min():.2f}  max={a.max():.2f}")


# ════════════════════════════════════════════════════════════
# Checks
# ════════════════════════════════════════════════════════════

class CheckReport:
    def __init__(self):
        self.errors = []
        self.warnings = []
        self.passes = []
        self.stats = {}

    def error(self, msg):
        self.errors.append(msg)

    def warn(self, msg):
        self.warnings.append(msg)

    def ok(self, msg):
        self.passes.append(msg)


def check_completeness(report, manifest_lookup, split_dict):
    """Check 1: no overlaps, full coverage, paths exist, per-scene coverage."""
    print("\n[1] Completeness")

    train_set = {s["sample_id"] for s in split_dict["train"]}
    val_set = {s["sample_id"] for s in split_dict["val"]}
    ignored_set = {s["sample_id"] for s in split_dict["ignored"]}
    manifest_set = set(manifest_lookup.keys())

    # No overlap
    tv = train_set & val_set
    ti = train_set & ignored_set
    vi = val_set & ignored_set
    if tv:
        report.error(f"train/val overlap: {len(tv)} samples")
    else:
        report.ok("train & val: 0 overlap")
    if ti:
        report.error(f"train/ignored overlap: {len(ti)} samples")
    else:
        report.ok("train & ignored: 0 overlap")
    if vi:
        report.error(f"val/ignored overlap: {len(vi)} samples")
    else:
        report.ok("val & ignored: 0 overlap")

    # All in manifest
    split_all = train_set | val_set | ignored_set
    not_in_manifest = split_all - manifest_set
    if not_in_manifest:
        report.error(f"{len(not_in_manifest)} samples in split but not manifest")
    else:
        report.ok("all split samples found in manifest")

    # Nothing missing from manifest
    missing_from_split = manifest_set - split_all
    if missing_from_split:
        report.error(f"{len(missing_from_split)} manifest samples missing from split")
    else:
        report.ok("all manifest samples accounted in split")

    # Path existence (spot-check first 5 per split)
    for label, sids in [("train", list(train_set)[:5]),
                         ("val", list(val_set)[:5])]:
        for sid in sids:
            row = manifest_lookup.get(sid)
            if row:
                for pf in ["left_rgb_path", "right_nir_path", "label_path"]:
                    p = row.get(pf, "")
                    if not os.path.exists(p):
                        report.warn(f"{label} {sid}: {pf} missing: {p}")

    # Per-scene coverage
    scenes_in_split = set()
    for s in split_dict["train"] + split_dict["val"] + split_dict["ignored"]:
        scenes_in_split.add(s["scene_id"])

    for sid in sorted(scenes_in_split):
        scene_train = sum(1 for s in split_dict["train"] if s["scene_id"] == sid)
        scene_val = sum(1 for s in split_dict["val"] if s["scene_id"] == sid)
        if scene_train == 0:
            report.error(f"Scene '{sid}' has 0 train samples")
        if scene_val == 0:
            report.error(f"Scene '{sid}' has 0 val samples")
    report.ok("all scenes have train and val samples")


def check_counts(report, manifest_lookup, split_dict):
    """Check 2: per-set and per-scene counts."""
    print("\n[2] Counts")

    train_set = {s["sample_id"] for s in split_dict["train"]}
    val_set = {s["sample_id"] for s in split_dict["val"]}
    ignored_set = {s["sample_id"] for s in split_dict["ignored"]}

    total = len(train_set) + len(val_set) + len(ignored_set)

    report.stats["counts"] = {
        "total":    total,
        "train":    len(train_set),
        "train_pct": round(len(train_set) / total * 100, 2),
        "val":      len(val_set),
        "val_pct":  round(len(val_set) / total * 100, 2),
        "ignored":  len(ignored_set),
        "ignored_pct": round(len(ignored_set) / total * 100, 2),
        "gap_frames": split_dict.get("gap_frames", "?"),
    }

    # Per-scene
    per_scene = {}
    scenes_in_split = set()
    for s in split_dict["train"] + split_dict["val"] + split_dict["ignored"]:
        scenes_in_split.add(s["scene_id"])

    for sid in sorted(scenes_in_split):
        st = sum(1 for s in split_dict["train"] if s["scene_id"] == sid)
        sv = sum(1 for s in split_dict["val"] if s["scene_id"] == sid)
        si = sum(1 for s in split_dict["ignored"] if s["scene_id"] == sid)
        scene_total = st + sv + si
        vr = round(sv / scene_total * 100, 2) if scene_total else 0
        per_scene[sid] = {
            "total": scene_total, "train": st, "val": sv,
            "ignored": si, "val_ratio_pct": vr,
        }
        print(f"  [{sid}]  total={scene_total}  train={st}  "
              f"val={sv}  ignored={si}  val_ratio={vr}%")

    report.stats["per_scene_counts"] = per_scene

    # Val ratio check
    for sid, info in per_scene.items():
        if info["val_ratio_pct"] < 1.0:
            report.warn(f"{sid}: val_ratio={info['val_ratio_pct']}% < 1%")
        elif info["val_ratio_pct"] > 20.0:
            report.warn(f"{sid}: val_ratio={info['val_ratio_pct']}% > 20%")

    report.ok(f"total: {total}  train={len(train_set)}  "
              f"val={len(val_set)}  ignored={len(ignored_set)}")


def check_label_distribution(report, manifest_lookup, split_dict):
    """Check 3: label statistics for train vs val."""
    print("\n[3] Label distribution")

    train_sids = {s["sample_id"] for s in split_dict["train"]}
    val_sids = {s["sample_id"] for s in split_dict["val"]}

    metrics = [
        "valid_filtered_ratio",
        "valid_single_ratio",
        "disp_filtered_mean",
        "disp_filtered_p95",
    ]

    dist_stats = {}

    for label, sids in [("train", train_sids), ("val", val_sids)]:
        print(f"\n  ---- {label} ----")
        dist_stats[label] = {}
        for m in metrics:
            vals = []
            for sid in sids:
                row = manifest_lookup.get(sid, {})
                v = row.get(m)
                if v is not None:
                    vals.append(float(v))
            dist_stats[label][m] = _stats_str(vals)
            print(f"  {m:30s}  {dist_stats[label][m]}")

    report.stats["label_distribution"] = dist_stats
    report.ok("label distributions computed")


def check_temporal_leakage(report, manifest_lookup, split_dict):
    """Check 4: temporal distance from val samples to nearest train sample."""
    print("\n[4] Temporal leakage")

    gap_frames = split_dict.get("gap_frames", 64)

    # Build per-scene {frame_id -> set_label}
    scenes = defaultdict(lambda: {"train": set(), "val": set(), "ignored": set()})
    for s in split_dict["train"]:
        fid = s.get("frame_id")
        if fid is not None:
            scenes[s["scene_id"]]["train"].add(fid)
    for s in split_dict["val"]:
        fid = s.get("frame_id")
        if fid is not None:
            scenes[s["scene_id"]]["val"].add(fid)

    leakage_count = 0
    total_val = 0
    worst_leak = 0

    for sid in sorted(scenes.keys()):
        train_fids = scenes[sid]["train"]
        val_fids = scenes[sid]["val"]
        if not train_fids or not val_fids:
            continue

        train_sorted = sorted(train_fids)
        scene_leaks = 0

        for vf in sorted(val_fids):
            total_val += 1
            # Find nearest train frame
            min_dist = min(abs(vf - tf) for tf in train_sorted)
            if min_dist < gap_frames:
                scene_leaks += 1
                leakage_count += 1
                if min_dist > worst_leak:
                    worst_leak = min_dist

        if scene_leaks > 0:
            report.warn(
                f"{sid}: {scene_leaks}/{len(val_fids)} val samples "
                f"within {gap_frames} frames of train "
                f"(min gap violation = {worst_leak} frames)"
            )

    if leakage_count == 0:
        report.ok(f"0 val samples within {gap_frames} frames of train "
                  f"(total val={total_val})")
    else:
        report.warn(f"{leakage_count}/{total_val} val samples within "
                    f"{gap_frames} frames of train")

    report.stats["temporal_leakage"] = {
        "gap_frames": gap_frames,
        "total_val_frames": total_val,
        "leakage_count": leakage_count,
        "leakage_pct": round(leakage_count / max(total_val, 1) * 100, 2),
    }


# ════════════════════════════════════════════════════════════
# Report output
# ════════════════════════════════════════════════════════════

def write_report(report, json_path, md_path):
    """Write JSON and Markdown reports."""
    # ── JSON ──
    payload = {
        "timestamp": datetime.now().isoformat(),
        "passed": len(report.errors) == 0,
        "num_errors": len(report.errors),
        "num_warnings": len(report.warnings),
        "num_checks": len(report.passes),
        "errors": report.errors,
        "warnings": report.warnings,
        "checks": report.passes,
        "stats": report.stats,
    }
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  JSON report: {json_path}")

    # ── Markdown ──
    lines = []
    lines.append("# Split Sanity Check Report")
    lines.append(f"")
    lines.append(f"**Generated:** {payload['timestamp']}")
    lines.append(f"")
    lines.append(f"| Metric | Value |")
    lines.append(f"|--------|-------|")
    lines.append(f"| Passed | {payload['passed']} |")
    lines.append(f"| Errors | {payload['num_errors']} |")
    lines.append(f"| Warnings | {payload['num_warnings']} |")
    lines.append(f"| Checks | {payload['num_checks']} |")
    lines.append(f"")

    if report.errors:
        lines.append("## Errors (must fix)")
        for e in report.errors:
            lines.append(f"- [ ] {e}")
        lines.append("")

    if report.warnings:
        lines.append("## Warnings (review)")
        for w in report.warnings:
            lines.append(f"- [ ] {w}")
        lines.append("")

    lines.append("## Passed Checks")
    for p in report.passes:
        lines.append(f"- [x] {p}")
    lines.append("")

    # Count table
    cs = report.stats.get("counts", {})
    if cs:
        lines.append("## Counts")
        lines.append(f"")
        lines.append(f"| Set | Samples | % |")
        lines.append(f"|-----|---------|---|")
        lines.append(f"| Train | {cs.get('train')} | {cs.get('train_pct')}% |")
        lines.append(f"| Val | {cs.get('val')} | {cs.get('val_pct')}% |")
        lines.append(f"| Ignored | {cs.get('ignored')} | {cs.get('ignored_pct')}% |")
        lines.append(f"| **Total** | **{cs.get('total')}** | 100% |")
        lines.append(f"")

    # Per-scene
    psc = report.stats.get("per_scene_counts", {})
    if psc:
        lines.append("## Per-Scene Counts")
        lines.append(f"")
        lines.append(f"| Scene | Total | Train | Val | Ignored | Val% |")
        lines.append(f"|-------|-------|-------|-----|---------|------|")
        for sid, info in psc.items():
            lines.append(f"| {sid} | {info['total']} | {info['train']} | "
                         f"{info['val']} | {info['ignored']} | "
                         f"{info['val_ratio_pct']}% |")
        lines.append(f"")

    # Temporal
    tl = report.stats.get("temporal_leakage", {})
    if tl:
        lines.append("## Temporal Leakage")
        lines.append(f"")
        lines.append(f"- Gap frames: {tl.get('gap_frames')}")
        lines.append(f"- Val frames checked: {tl.get('total_val_frames')}")
        lines.append(f"- Within gap of train: {tl.get('leakage_count')} "
                     f"({tl.get('leakage_pct')}%)")
        lines.append(f"")

    # Label dist
    ld = report.stats.get("label_distribution", {})
    if ld:
        lines.append("## Label Distribution")
        lines.append(f"")
        for label in ["train", "val"]:
            lines.append(f"### {label}")
            lines.append(f"")
            lines.append(f"| Metric | Stats |")
            lines.append(f"|--------|-------|")
            for m, s in ld.get(label, {}).items():
                lines.append(f"| {m} | {s} |")
            lines.append(f"")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  Markdown report: {md_path}")


# ════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Sanity check a train/val split against its manifest."
    )
    parser.add_argument(
        "--manifest",
        default=os.path.join(_project_root, "metadata", "clean_manifest.csv"),
    )
    parser.add_argument(
        "--split",
        default=os.path.join(_project_root, "splits",
                             "main_train_val_scene_temporal_gap64.json"),
    )
    parser.add_argument(
        "--output_json",
        default=None,
        help="Override JSON report path."
    )
    parser.add_argument(
        "--output_md",
        default=None,
        help="Override Markdown report path."
    )
    args = parser.parse_args()

    report = CheckReport()

    print("=" * 55)
    print("Split Sanity Check")
    print("=" * 55)
    print(f"Manifest:  {args.manifest}")
    print(f"Split:     {args.split}")

    # Load
    manifest_rows = _load_manifest(args.manifest)
    manifest_lookup = _make_lookup(manifest_rows)
    split_dict = _load_split(args.split)

    print(f"  manifest: {len(manifest_rows)} samples")
    print(f"  split:    {len(split_dict['train'])} train / "
          f"{len(split_dict['val'])} val / "
          f"{len(split_dict['ignored'])} ignored")

    # Run checks
    check_completeness(report, manifest_lookup, split_dict)
    check_counts(report, manifest_lookup, split_dict)
    check_label_distribution(report, manifest_lookup, split_dict)
    check_temporal_leakage(report, manifest_lookup, split_dict)

    # Write reports
    json_path = args.output_json or args.split.replace(".json", "_check.json")
    md_path = args.output_md or args.split.replace(".json", "_check.md")

    print(f"\n[5] Report")
    write_report(report, json_path, md_path)

    # Final verdict
    print(f"\n{'=' * 55}")
    if report.errors:
        print(f"RESULT: {len(report.errors)} ERROR(S) — MUST FIX")
        for e in report.errors:
            print(f"  !! {e}")
    else:
        print(f"RESULT: PASSED  ({len(report.passes)} checks, "
              f"{len(report.warnings)} warnings)")
    print("=" * 55)

    sys.exit(1 if report.errors else 0)


if __name__ == "__main__":
    main()
