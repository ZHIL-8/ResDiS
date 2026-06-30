"""Create reproducible scene-aware train/val/test splits from a manifest."""

import argparse
import csv
import json
import os
import random
import sys
from collections import defaultdict


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.config import build_config


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def _load_manifest(path):
    rows = []
    with open(_abs(path), "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = row["sample_id"]
            scene = row.get("scene_id") or sid.split("/")[0]
            stem = row.get("stem") or sid.split("/")[-1]
            item = dict(row)
            item["scene_id"] = scene
            item["stem"] = stem
            rows.append(item)
    return rows


def _exists(row):
    return all(os.path.exists(_abs(row[key])) for key in ("left_rgb_path", "right_nir_path", "label_path"))


def _sort_key(row):
    stem = row.get("stem", row["sample_id"].split("/")[-1])
    try:
        return (0, int(stem))
    except ValueError:
        return (1, stem)


def _entry(row):
    return {"sample_id": row["sample_id"]}


def _write(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def per_scene_temporal(rows, train_ratio, val_ratio, test_ratio):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["scene_id"]].append(row)
    split = {"train": [], "val": [], "test": []}
    per_scene = {}
    for scene, items in sorted(grouped.items()):
        items = sorted(items, key=_sort_key)
        n = len(items)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        if n_train + n_val > n:
            n_val = max(0, n - n_train)
        n_test = max(0, n - n_train - n_val)
        scene_train = items[:n_train]
        scene_val = items[n_train:n_train + n_val]
        scene_test = items[n_train + n_val:n_train + n_val + n_test]
        split["train"].extend(_entry(row) for row in scene_train)
        split["val"].extend(_entry(row) for row in scene_val)
        split["test"].extend(_entry(row) for row in scene_test)
        per_scene[scene] = {
            "total": n,
            "train": len(scene_train),
            "val": len(scene_val),
            "test": len(scene_test),
        }
    return split, per_scene


def scene_holdout(rows, val_scenes):
    val_scenes = set(val_scenes)
    split = {"train": [], "val": [], "test": []}
    per_scene = defaultdict(lambda: {"total": 0, "train": 0, "val": 0, "test": 0})
    for row in sorted(rows, key=lambda item: (item["scene_id"], _sort_key(item))):
        scene = row["scene_id"]
        target = "val" if scene in val_scenes else "train"
        split[target].append(_entry(row))
        per_scene[scene]["total"] += 1
        per_scene[scene][target] += 1
    return split, dict(per_scene)


def parse_args():
    parser = argparse.ArgumentParser(description="Create scene-aware splits.")
    parser.add_argument("--config", default="configs/baseline_cross_modal_resnet34_fpn_train.yaml")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--output-dir", default="outputs/splits_cross_modal_v2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["per_scene_temporal", "scene_holdout"], default="per_scene_temporal")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--val-scenes", default="")
    parser.add_argument("--include-missing", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    cli = []
    if args.dataset_root:
        cli += ["--dataset.root", args.dataset_root]
    cfg = build_config(args.config, cli_args=cli)
    random.seed(args.seed)
    rows_all = _load_manifest(cfg.dataset.manifest_file)
    rows = rows_all if args.include_missing else [row for row in rows_all if _exists(row)]
    missing = [row["sample_id"] for row in rows_all if row not in rows]
    if args.mode == "per_scene_temporal":
        total = args.train_ratio + args.val_ratio + args.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"train/val/test ratios must sum to 1.0, got {total}")
        split, per_scene = per_scene_temporal(
            rows, args.train_ratio, args.val_ratio, args.test_ratio
        )
    else:
        val_scenes = [item.strip() for item in args.val_scenes.split(",") if item.strip()]
        if not val_scenes:
            raise ValueError("--val-scenes is required for scene_holdout")
        split, per_scene = scene_holdout(rows, val_scenes)
    out = _abs(args.output_dir)
    paths = {
        "train": os.path.join(out, "train.json"),
        "val": os.path.join(out, "val.json"),
        "test": os.path.join(out, "test.json"),
        "combined": os.path.join(out, "split.json"),
    }
    _write(paths["train"], {"train": split["train"]})
    _write(paths["val"], {"val": split["val"]})
    _write(paths["test"], {"test": split["test"]})
    _write(paths["combined"], split)
    summary = {
        "status": "PASS" if rows else "FAIL",
        "mode": args.mode,
        "seed": args.seed,
        "dataset_root": cfg.dataset.root,
        "num_scenes": len(per_scene),
        "scene_names": sorted(per_scene.keys()),
        "manifest_samples": len(rows_all),
        "matched_samples": len(rows),
        "skipped_missing_samples": len(missing),
        "missing_sample_ids_first_20": missing[:20],
        "train_samples": len(split["train"]),
        "val_samples": len(split["val"]),
        "test_samples": len(split["test"]),
        "per_scene": per_scene,
        "split_files": paths,
    }
    _write(os.path.join(out, "summary.json"), summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
