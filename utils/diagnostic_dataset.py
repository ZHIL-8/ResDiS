"""Diagnostic-only dataset indexing utilities.

These helpers deliberately bypass the train/val split when requested.  They
are for audits, visualisation, and smoke tests only; normal training dataloaders
continue to use data/build_dataloader.py unchanged.
"""

import csv
import json
import os
from collections import Counter

from data.dataset import StereoDataset
from utils.config import build_config


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def abs_project_path(path):
    if path is None:
        return None
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def build_diagnostic_config(config_path):
    """Build config while constraining dataset.scenes to manifest scenes."""
    rows = load_manifest_rows_from_config_path(config_path)
    scenes = sorted({row["sample_id"].split("/")[0] for row in rows})
    return build_config(
        config_path,
        cli_args=["--dataset.scenes", ",".join(scenes)] if scenes else None,
    )


def load_manifest_rows_from_config_path(config_path):
    """Load manifest rows using the YAML config without validating scenes."""
    import yaml

    config_path = abs_project_path(config_path)
    default_path = os.path.join(os.path.dirname(config_path), "default.yaml")
    if not os.path.exists(default_path):
        default_path = os.path.join(PROJECT_ROOT, "config", "default.yaml")
    with open(default_path, "r", encoding="utf-8") as f:
        base = yaml.safe_load(f) or {}
    with open(config_path, "r", encoding="utf-8") as f:
        override = yaml.safe_load(f) or {}
    cfg = _deep_merge(base, override)
    manifest_path = abs_project_path(cfg["dataset"]["manifest_file"])
    return load_manifest_rows(manifest_path)


def _deep_merge(base, override):
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_manifest_rows(manifest_path):
    manifest_path = abs_project_path(manifest_path)
    if manifest_path.endswith(".csv"):
        with open(manifest_path, "r", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    if manifest_path.endswith(".json"):
        with open(manifest_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload.get("samples", payload)
    raise ValueError(f"Unsupported manifest format: {manifest_path}")


def inspect_diagnostic_index(config_path, split="diagnostic_all",
                             use_all_available=False, max_samples=0):
    cfg = build_diagnostic_config(config_path)
    rows = load_manifest_rows(abs_project_path(cfg.dataset.manifest_file))
    if split != "diagnostic_all" and not use_all_available:
        ids = _load_split_ids(abs_project_path(cfg.dataset.split_file), split)
        rows = [row for row in rows if row["sample_id"] in set(ids)]

    summary, matched, skipped = _match_rows(rows)
    if max_samples and max_samples > 0:
        matched = matched[:max_samples]
    summary.update({
        "mode": "diagnostic_all" if split == "diagnostic_all" or use_all_available else split,
        "num_matched_samples": len(matched),
        "num_skipped_samples": len(skipped),
        "missing_files": skipped[:200],
        "first_10_samples": [row["sample_id"] for row in matched[:10]],
        "per_scene": dict(Counter(row["sample_id"].split("/")[0] for row in matched)),
    })
    return cfg, matched, summary


def build_diagnostic_dataset(config_path, split="diagnostic_all",
                             use_all_available=False, max_samples=0,
                             crop_mode="center"):
    cfg, rows, summary = inspect_diagnostic_index(
        config_path, split=split, use_all_available=use_all_available,
        max_samples=max_samples,
    )
    manifest = {
        row["sample_id"]: {
            "left_rgb_path": abs_project_path(row["left_rgb_path"]),
            "right_nir_path": abs_project_path(row["right_nir_path"]),
            "label_path": abs_project_path(row["label_path"]),
        }
        for row in rows
    }
    ids = [row["sample_id"] for row in rows]
    crop_size = (
        (cfg.dataset.crop_height, cfg.dataset.crop_width)
        if cfg.dataset.get("use_random_crop", True) else None
    )
    use_random = crop_mode == "random"
    use_center = crop_mode != "random"
    dataset = StereoDataset(
        ids=ids,
        manifest_lookup=manifest,
        crop_size=crop_size,
        use_random_crop=use_random,
        use_center_crop=use_center,
        max_disp=cfg.geometry.get("max_disp", None),
    )
    return cfg, dataset, ids, manifest, summary


def _load_split_ids(split_path, split):
    with open(split_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return [item["sample_id"] for item in payload[split]]


def _match_rows(rows):
    counts = {
        "num_rgb_files": 0,
        "num_nir_files": 0,
        "num_depth_or_disp_files": 0,
        "num_mask_files": 0,
    }
    matched = []
    skipped = []
    for row in rows:
        missing = []
        left = abs_project_path(row.get("left_rgb_path"))
        right = abs_project_path(row.get("right_nir_path"))
        label = abs_project_path(row.get("label_path"))
        if left and os.path.exists(left):
            counts["num_rgb_files"] += 1
        else:
            missing.append("left_rgb_path")
        if right and os.path.exists(right):
            counts["num_nir_files"] += 1
        else:
            missing.append("right_nir_path")
        if label and os.path.exists(label):
            counts["num_depth_or_disp_files"] += 1
            counts["num_mask_files"] += 1
        else:
            missing.append("label_path")
        if missing:
            skipped.append({
                "sample_id": row.get("sample_id"),
                "missing": missing,
            })
        else:
            matched.append(row)
    return counts, matched, skipped
