"""DataLoader builder driven by unified config.

    from data.build_dataloader import build_dataloaders

    train_loader, val_loader = build_dataloaders(cfg)
"""

import sys
import os
import json
import csv
import random

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch
from torch.utils.data import DataLoader

from data.dataset import StereoDataset, collate_fn


def _collect_scene_samples(scene, cfg):
    """Return list of (stem, left_dir, right_dir, label_dir) for one scene."""
    d = cfg.dataset
    root = d.root
    sync_sub = d.sync_subdir
    proj_sub = d.proj_subdir
    left_rel = d.left_relpath.replace("\\", "/")
    right_rel = d.right_relpath.replace("\\", "/")
    label_rel = d.label_relpath.replace("\\", "/")

    left_dir = os.path.join(root, sync_sub, scene, *left_rel.split("/"))
    right_dir = os.path.join(root, sync_sub, scene, *right_rel.split("/"))
    label_dir = os.path.join(root, proj_sub, scene, *label_rel.split("/"))

    left_files = sorted(os.listdir(left_dir))
    right_files = sorted(os.listdir(right_dir))
    label_files = sorted([f for f in os.listdir(label_dir)
                          if f.endswith('_label.npz')])

    left_stems = {f.replace('.png', '') for f in left_files}
    right_stems = {f.replace('.png', '') for f in right_files}
    label_stems = {f.replace('_label.npz', '') for f in label_files}

    stems = sorted(left_stems & right_stems & label_stems)
    sample_id_to_dirs = {}
    for stem in stems:
        sample_id_to_dirs[stem] = (left_dir, right_dir, label_dir)
    return sample_id_to_dirs


def _load_manifest_lookup(manifest_path):
    """Build a sample_id → {left_rgb_path, right_nir_path, label_path} dict.

    Args:
        manifest_path:  path to clean_manifest.csv or .json.

    Returns:
        dict:  sample_id -> {"left_rgb_path": ..., "right_nir_path": ..., "label_path": ...}
    """
    if manifest_path.endswith(".csv"):
        lookup = {}
        with open(manifest_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                sid = row["sample_id"]
                lookup[sid] = {
                    "left_rgb_path":  row["left_rgb_path"],
                    "right_nir_path": row["right_nir_path"],
                    "label_path":     row["label_path"],
                }
        return lookup
    elif manifest_path.endswith(".json"):
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        samples = data.get("samples", data)
        lookup = {}
        for row in samples:
            sid = row["sample_id"]
            lookup[sid] = {
                "left_rgb_path":  row["left_rgb_path"],
                "right_nir_path": row["right_nir_path"],
                "label_path":     row["label_path"],
            }
        return lookup
    else:
        raise ValueError(f"Unsupported manifest format: {manifest_path}")


def _load_split_file(split_path, split_name="train"):
    """Load sample IDs from a split JSON.

    Args:
        split_path:  path to split JSON.
        split_name:  "train", "val", or "ignored".

    Returns:
        list of sample_id strings.
    """
    with open(split_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if split_name not in data:
        raise KeyError(
            f"Split file '{split_path}' has no key '{split_name}'. "
            f"Available: {list(data.keys())}"
        )
    return [s["sample_id"] for s in data[split_name]]


def _load_split_file_or_none(split_path, split_name="val"):
    with open(split_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if split_name not in data:
        return None
    return [s["sample_id"] for s in data[split_name]]


def build_dataloaders(cfg):
    """Build train and validation DataLoaders from config.

    If cfg.dataset.split_file is set, reads the fixed split JSON.
    Otherwise falls back to the legacy auto_split behaviour.

    Args:
        cfg:  ConfigDict.

    Returns:
        train_loader, val_loader  (val_loader may be None if val_ratio=0).
    """
    d = cfg.dataset
    t = cfg.train
    e = cfg.eval

    # ── 0. Split-file mode vs legacy auto-split ────────────
    split_file = d.get("split_file", None)
    manifest_file = d.get("manifest_file", None)

    use_split_file = split_file is not None and os.path.exists(split_file)

    if use_split_file:
        print(f"[build_dataloader] Using split file: {split_file}")
        return _build_from_split(cfg, split_file, manifest_file)
    else:
        if split_file is not None:
            print(f"[build_dataloader] WARNING: split_file '{split_file}' "
                  f"not found — falling back to auto_split.")
        return _build_legacy_auto_split(cfg)


def _build_from_split(cfg, split_file, manifest_file):
    """Build dataloaders from a fixed split JSON + manifest."""
    d = cfg.dataset
    t = cfg.train
    e = cfg.eval
    dl = cfg.get("dataloader", {})

    crop_size = (d.crop_height, d.crop_width) if d.get("use_random_crop", True) else None
    train_bs = dl.get("train_batch_size", t.batch_size)
    val_bs = dl.get("val_batch_size", e.get("batch_size", train_bs))
    num_workers = dl.get("num_workers", d.get("num_workers", 0))
    pin_memory = dl.get("pin_memory", d.get("pin_memory", False))
    persistent_workers = bool(dl.get("persistent_workers", False)) and num_workers > 0
    drop_last = bool(dl.get("drop_last", False))
    max_disp = cfg.geometry.get("max_disp", None)

    # Load manifest
    if manifest_file is None:
        raise ValueError(
            "dataset.manifest_file is required when using split_file."
        )
    if not os.path.exists(manifest_file):
        raise FileNotFoundError(f"Manifest not found: {manifest_file}")

    print(f"[build_dataloader] Manifest: {manifest_file}")
    manifest = _load_manifest_lookup(manifest_file)
    print(f"[build_dataloader] Manifest: {len(manifest)} samples")

    # Load train / val IDs from split
    train_ids = _load_split_file(split_file, "train")
    val_ids = _load_split_file_or_none(split_file, "val")
    if val_ids is None:
        print(f"[build_dataloader] WARNING: split file has no 'val' key; "
              f"using train IDs for val smoke checks.")
        val_ids = list(train_ids)
    print(f"[build_dataloader] Split: train={len(train_ids)}, "
          f"val={len(val_ids)}")

    # Verify all IDs exist in manifest
    missing_train = [sid for sid in train_ids if sid not in manifest]
    missing_val = [sid for sid in val_ids if sid not in manifest]
    if missing_train:
        raise KeyError(f"{len(missing_train)} train IDs not in manifest: "
                       f"{missing_train[:5]}...")
    if missing_val:
        raise KeyError(f"{len(missing_val)} val IDs not in manifest: "
                       f"{missing_val[:5]}...")

    # Train: random crop
    train_ds = StereoDataset(
        crop_size=crop_size,
        debug=cfg.experiment.get("debug", False),
        ids=train_ids,
        manifest_lookup=manifest,
        use_random_crop=True,
        use_center_crop=False,
        max_disp=max_disp,
    )

    # Val: center crop
    val_ds = StereoDataset(
        crop_size=crop_size,
        debug=False,
        ids=val_ids,
        manifest_lookup=manifest,
        use_random_crop=False,
        use_center_crop=True,
        max_disp=max_disp,
    )

    train_loader = DataLoader(
        train_ds, batch_size=train_bs, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_last=drop_last,
        collate_fn=collate_fn,
    )

    val_loader = DataLoader(
        val_ds, batch_size=val_bs, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        collate_fn=collate_fn,
    )

    return train_loader, val_loader


def _build_legacy_auto_split(cfg):
    """Legacy auto-split (unchanged from original)."""
    d = cfg.dataset
    t = cfg.train
    e = cfg.eval
    dl = cfg.get("dataloader", {})

    crop_size = (d.crop_height, d.crop_width) if d.get("use_random_crop", True) else None
    train_bs = dl.get("train_batch_size", t.batch_size)
    val_bs = dl.get("val_batch_size", e.get("batch_size", train_bs))
    num_workers = dl.get("num_workers", d.get("num_workers", 0))
    pin_memory = dl.get("pin_memory", d.get("pin_memory", False))
    persistent_workers = bool(dl.get("persistent_workers", False)) and num_workers > 0
    drop_last = bool(dl.get("drop_last", False))
    max_disp = cfg.geometry.get("max_disp", None)

    # ── 1. Collect all samples across all scenes ──────────
    all_samples = {}  # stem → (left_dir, right_dir, label_dir)
    scenes = d.get("scenes", [])

    if not scenes:
        raise ValueError("dataset.scenes is empty — at least one scene required.")

    for scene in scenes:
        scene_samples = _collect_scene_samples(scene, cfg)
        for stem, dirs in scene_samples.items():
            full_id = f"{scene}/{stem}"
            all_samples[full_id] = dirs

    all_ids = sorted(all_samples.keys())
    print(f"[build_dataloader] Total samples across "
          f"{len(scenes)} scene(s): {len(all_ids)}")

    # ── 2. Train / val split ─────────────────────────────
    if not d.get("auto_split", True) or d.get("val_ratio", 0) <= 0:
        train_ids = all_ids
        val_ids = []
    else:
        random.seed(cfg.experiment.get("seed", 42))
        random.shuffle(all_ids)
        n_val = max(1, int(len(all_ids) * d.val_ratio))
        val_ids = sorted(all_ids[:n_val])
        train_ids = sorted(all_ids[n_val:])

    print(f"[build_dataloader] Train: {len(train_ids)}, "
          f"Val: {len(val_ids)}  [auto_split]")

    # ── 3. Build datasets ────────────────────────────────

    train_ds = StereoDataset(
        crop_size=crop_size,
        debug=cfg.experiment.get("debug", False),
        ids=train_ids,
        id_to_dirs=all_samples,
        max_disp=max_disp,
    )

    val_ds = None
    if val_ids:
        val_ds = StereoDataset(
            crop_size=crop_size,
            debug=False,
            ids=val_ids,
            id_to_dirs=all_samples,
            max_disp=max_disp,
        )

    # ── 4. Build loaders ─────────────────────────────────

    train_loader = DataLoader(
        train_ds, batch_size=train_bs, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_last=drop_last,
        collate_fn=collate_fn,
    )

    val_loader = None
    if val_ds is not None:
        val_loader = DataLoader(
            val_ds, batch_size=val_bs, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            collate_fn=collate_fn,
        )

    return train_loader, val_loader


# ═══════════════════════════════════════════════════════════════════════
# Self-test
# ═══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import sys

    _proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _proj_root not in sys.path:
        sys.path.insert(0, _proj_root)

    from utils.config import build_config

    print("=" * 55)
    print("build_dataloader — Self Test")
    print("=" * 55)

    cfg_path = os.path.join(_proj_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)

    print("\n[1] Building dataloaders ...")
    train_loader, val_loader = build_dataloaders(cfg)

    print(f"\n[2] Train loader: {len(train_loader)} batches")
    batch = next(iter(train_loader))
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            if v.dtype == torch.bool:
                print(f"  {k:20s}  shape={tuple(v.shape)}  dtype={v.dtype}  "
                      f"valid={v.sum().item():,}")
            else:
                print(f"  {k:20s}  shape={tuple(v.shape)}  dtype={v.dtype}  "
                      f"range=[{v.min():.3f}, {v.max():.3f}]")
        else:
            print(f"  {k:20s}  = {v}")

    if val_loader is not None:
        print(f"\n[3] Val loader: {len(val_loader)} batches")
        vbatch = next(iter(val_loader))
        for k, v in vbatch.items():
            if isinstance(v, torch.Tensor) and v.dtype == torch.bool:
                print(f"  {k:20s}  shape={tuple(v.shape)}  valid={v.sum().item():,}")

    print(f"\n{'=' * 55}")
    print("Self test passed.")
    print("=" * 55)
