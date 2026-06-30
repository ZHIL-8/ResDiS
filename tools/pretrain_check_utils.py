"""Shared helpers for pre-training baseline V2 checks."""

import json
import os
import sys

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data.build_dataloader import _load_manifest_lookup
from data.dataset import StereoDataset, collate_fn
from training.utils import move_batch_to_device
from utils.config import build_config


def abs_project_path(path):
    if path is None:
        return None
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, payload):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def split_ids(split_file, preferred="train", max_samples=None):
    payload = load_json(abs_project_path(split_file))
    split_name = preferred if preferred in payload else None
    if split_name is None:
        for candidate in ("train", "val", "test"):
            if candidate in payload:
                split_name = candidate
                break
    if split_name is None:
        raise KeyError(
            f"No train/val/test split found in {split_file}; "
            f"available keys={list(payload.keys())}"
        )
    ids = [item["sample_id"] for item in payload[split_name]]
    if max_samples and max_samples > 0:
        ids = ids[:max_samples]
    return split_name, ids


def build_pretrain_loader(config_path, split_file, batch_size=1,
                          preferred_split="train", max_samples=None,
                          crop_mode="center"):
    cfg = build_config(abs_project_path(config_path))
    if split_file:
        cfg.dataset.split_file = abs_project_path(split_file)
    split_name, ids = split_ids(cfg.dataset.split_file, preferred_split,
                                max_samples=max_samples)
    manifest = _load_manifest_lookup(abs_project_path(cfg.dataset.manifest_file))
    manifest = {
        sid: {
            "left_rgb_path": abs_project_path(row["left_rgb_path"]),
            "right_nir_path": abs_project_path(row["right_nir_path"]),
            "label_path": abs_project_path(row["label_path"]),
        }
        for sid, row in manifest.items()
        if sid in set(ids)
    }
    missing = [sid for sid in ids if sid not in manifest]
    if missing:
        raise KeyError(f"{len(missing)} split IDs missing from manifest: {missing[:5]}")
    crop_size = (
        (cfg.dataset.crop_height, cfg.dataset.crop_width)
        if cfg.dataset.get("use_random_crop", True) else None
    )
    ds = StereoDataset(
        ids=ids,
        manifest_lookup=manifest,
        crop_size=crop_size,
        use_random_crop=(crop_mode == "random"),
        use_center_crop=(crop_mode != "random"),
        max_disp=cfg.geometry.get("max_disp", None),
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=collate_fn,
    )
    return cfg, loader, {
        "split_file": abs_project_path(cfg.dataset.split_file),
        "split_name": split_name,
        "num_samples": len(ds),
        "sample_ids_first_10": ids[:10],
    }


def first_batch(config_path, split_file, batch_size=1, device="cpu",
                preferred_split="train", max_samples=None,
                crop_mode="center"):
    cfg, loader, meta = build_pretrain_loader(
        config_path,
        split_file,
        batch_size=batch_size,
        preferred_split=preferred_split,
        max_samples=max_samples,
        crop_mode=crop_mode,
    )
    batch = next(iter(loader))
    batch = move_batch_to_device(batch, torch.device(device))
    return cfg, loader, batch, meta


def shape(tensor):
    return list(tensor.shape) if hasattr(tensor, "shape") else None


def all_finite(items):
    for value in items:
        if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
            return False
    return True


def scalar(value):
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())
    if isinstance(value, (int, float)):
        return float(value)
    return value
