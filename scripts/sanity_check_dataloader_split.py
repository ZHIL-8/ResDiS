"""Sanity check: dataloader with real manifest + split file.

Verifies train/val loaders produce correct shapes, no ID leakage,
per-scene coverage, and saves visualizations.

Usage:
    python scripts/sanity_check_dataloader_split.py
    python scripts/sanity_check_dataloader_split.py --config config/baseline_hourglass.yaml
"""

import sys
import os
import json

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import cv2
import numpy as np
import torch

from utils.config import build_config
from data.build_dataloader import (
    build_dataloaders,
    _load_manifest_lookup,
    _load_split_file,
)


# ============================================================
# Visualisation helpers
# ============================================================

def save_heatmap(arr_2d, path, vmin=None, vmax=None):
    if vmin is None:
        vmin, vmax = arr_2d.min(), arr_2d.max()
    if vmax - vmin < 1e-8:
        norm = np.zeros_like(arr_2d, dtype=np.uint8)
    else:
        clamped = np.clip(arr_2d, vmin, vmax)
        norm = ((clamped - vmin) / (vmax - vmin) * 255).astype(np.uint8)
    cv2.imwrite(path, cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO))


def save_image(arr_3ch_hwc, path):
    if arr_3ch_hwc.dtype != np.uint8:
        arr_3ch_hwc = (np.clip(arr_3ch_hwc, 0, 1) * 255).astype(np.uint8)
    if arr_3ch_hwc.shape[2] == 3:
        arr_3ch_hwc = cv2.cvtColor(arr_3ch_hwc, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, arr_3ch_hwc)


def save_mask(arr_bool, path):
    bgr = np.zeros((*arr_bool.shape, 3), dtype=np.uint8)
    bgr[arr_bool] = (0, 255, 0)
    cv2.imwrite(path, bgr)


def _to_np(t):
    return t.detach().cpu().numpy()


# ============================================================
# Main
# ============================================================

def main():
    config_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cli_args = []

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--config" and i + 1 < len(args):
            config_path = args[i + 1]; i += 2
        else:
            cli_args.append(args[i]); i += 1

    if not os.path.isabs(config_path):
        config_path = os.path.join(_project_root, config_path)

    cfg = build_config(config_path, cli_args=cli_args or None)

    # Force split-file mode
    manifest_path = cfg.dataset.get("manifest_file")
    split_path = cfg.dataset.get("split_file")
    if not manifest_path or not os.path.exists(manifest_path):
        print("ERROR: manifest_file not configured or missing")
        sys.exit(1)
    if not split_path or not os.path.exists(split_path):
        print("ERROR: split_file not configured or missing")
        sys.exit(1)

    cfg.dataset.manifest_file = manifest_path
    cfg.dataset.split_file = split_path

    out_dir = os.path.join(_project_root, "outputs", "split_sanity")
    train_viz = os.path.join(out_dir, "train_batch_visualization")
    val_viz = os.path.join(out_dir, "val_batch_visualization")
    os.makedirs(train_viz, exist_ok=True)
    os.makedirs(val_viz, exist_ok=True)

    print("=" * 55)
    print("Dataloader Split — Sanity Check")
    print("=" * 55)
    print(f"Manifest:  {manifest_path}")
    print(f"Split:     {split_path}")

    # ── 1. Load manifest + split stats ────────────────────
    print("\n[1] Loading manifest & split ...")
    manifest = _load_manifest_lookup(manifest_path)
    train_ids = _load_split_file(split_path, "train")
    val_ids = _load_split_file(split_path, "val")
    ignored_ids = _load_split_file(split_path, "ignored")

    print(f"  Manifest:  {len(manifest)} samples")
    print(f"  Train:     {len(train_ids)}")
    print(f"  Val:       {len(val_ids)}")
    print(f"  Ignored:   {len(ignored_ids)}")

    # Per-scene counts
    from collections import defaultdict
    scene_counts = defaultdict(lambda: {"train": 0, "val": 0, "ignored": 0})
    for sid in train_ids:
        sc = sid.split("/")[0]
        scene_counts[sc]["train"] += 1
    for sid in val_ids:
        sc = sid.split("/")[0]
        scene_counts[sc]["val"] += 1
    for sid in ignored_ids:
        sc = sid.split("/")[0]
        scene_counts[sc]["ignored"] += 1

    print(f"\n  Per-scene:")
    for sc in sorted(scene_counts):
        info = scene_counts[sc]
        print(f"    [{sc}]  train={info['train']}  val={info['val']}  "
              f"ignored={info['ignored']}")

    # ── 2. Build dataloaders ──────────────────────────────
    print("\n[2] Building dataloaders ...")
    train_loader, val_loader = build_dataloaders(cfg)

    # ── 3. Train batch ────────────────────────────────────
    print("\n[3] Train batch ...")
    tb = next(iter(train_loader))

    print(f"  left_rgb:        {tuple(tb['left_rgb'].shape)}  "
          f"[{tb['left_rgb'].min():.3f}, {tb['left_rgb'].max():.3f}]")
    print(f"  right_nir:       {tuple(tb['right_nir'].shape)}  "
          f"[{tb['right_nir'].min():.3f}, {tb['right_nir'].max():.3f}]")
    print(f"  disp_filtered:   {tuple(tb['disp_filtered'].shape)}")
    print(f"  valid_filtered:  {tb['valid_filtered'].sum().item():,} px  "
          f"({tb['valid_filtered'].float().mean():.4f})")

    disp_f = tb["disp_filtered"]
    valid_f = tb["valid_filtered"]
    if valid_f.any():
        dv = disp_f[valid_f]
        print(f"  disp_filtered valid:  min={dv.min():.1f}  max={dv.max():.1f}  "
              f"mean={dv.mean():.1f}")

    single_v = tb["valid_single"].sum().item()
    print(f"  valid_single:    {single_v:,} px  "
          f"({tb['valid_single'].float().mean():.4f})")

    # Check: random crop (should vary across epochs)
    tb2 = next(iter(train_loader))
    crop_same = torch.allclose(tb["left_rgb"], tb2["left_rgb"], atol=0.01)
    print(f"  random_crop:     {'YES (batches differ)' if not crop_same else 'NO (batches identical — check config)'}")

    # ── 4. Val batch ──────────────────────────────────────
    print("\n[4] Val batch ...")
    vb = next(iter(val_loader))

    print(f"  left_rgb:        {tuple(vb['left_rgb'].shape)}  "
          f"[{vb['left_rgb'].min():.3f}, {vb['left_rgb'].max():.3f}]")
    print(f"  right_nir:       {tuple(vb['right_nir'].shape)}  "
          f"[{vb['right_nir'].min():.3f}, {vb['right_nir'].max():.3f}]")
    print(f"  disp_filtered:   {tuple(vb['disp_filtered'].shape)}")
    print(f"  valid_filtered:  {vb['valid_filtered'].sum().item():,} px")

    disp_fv = vb["disp_filtered"]
    valid_fv = vb["valid_filtered"]
    if valid_fv.any():
        dvv = disp_fv[valid_fv]
        print(f"  disp_filtered valid:  min={dvv.min():.1f}  max={dvv.max():.1f}  "
              f"mean={dvv.mean():.1f}")

    # Check: val center crop (should be deterministic)
    vb2 = next(iter(val_loader))
    val_crop_same = torch.allclose(vb["left_rgb"], vb2["left_rgb"], atol=0.01)
    print(f"  center_crop:     {'YES (batches identical)' if val_crop_same else 'NO (batches differ — check config)'}")

    # ── 5. Sanity checks ──────────────────────────────────
    print(f"\n[5] Sanity checks")
    print("=" * 55)

    passed = 0
    failed = 0

    def check(cond, msg):
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"  [PASS] {msg}")
        else:
            failed += 1
            print(f"  [FAIL] {msg}")

    B_train = len(tb["sample_id"])
    B_val = len(vb["sample_id"])
    H, W = tb["left_rgb"].shape[2], tb["left_rgb"].shape[3]
    fs = cfg.geometry.feature_scale

    # No overlap
    train_stems = set(tb["sample_id"])
    val_stems = set(vb["sample_id"])
    check(len(train_stems & val_stems) == 0,
          f"train/val stems 0 overlap (n_train={len(train_stems)}, "
          f"n_val={len(val_stems)})")

    # All train/val are from their respective splits
    train_split_stems = {s.split("/")[-1] for s in train_ids}
    val_split_stems = {s.split("/")[-1] for s in val_ids}
    check(train_stems.issubset(train_split_stems),
          "all train stems from split train")
    check(val_stems.issubset(val_split_stems),
          "all val stems from split val")

    # No ignored in either
    ignored_stems = {s.split("/")[-1] for s in ignored_ids}
    check(len(train_stems & ignored_stems) == 0,
          "no ignored stems in train batch")
    check(len(val_stems & ignored_stems) == 0,
          "no ignored stems in val batch")

    # Shapes
    check(tb["left_rgb"].shape == (B_train, 3, H, W),
          f"train left_rgb: ({B_train},3,{H},{W})")
    check(tb["right_nir"].shape == (B_train, 1, H, W),
          f"train right_nir: ({B_train},1,{H},{W})")
    check(vb["left_rgb"].shape == (B_val, 3, H, W),
          f"val left_rgb: ({B_val},3,{H},{W})")
    check(vb["right_nir"].shape == (B_val, 1, H, W),
          f"val right_nir: ({B_val},1,{H},{W})")

    # Divisible by feature_scale
    check(H % fs == 0, f"H={H} % fs={fs} == 0")
    check(W % fs == 0, f"W={W} % fs={fs} == 0")

    # Crops
    check(not crop_same, "train: random crop active (batches differ)")
    check(val_crop_same, "val: center crop / deterministic")

    # Val covers all scenes
    val_scenes = {s.split("/")[0] for s in val_ids}
    split_scenes = {s.split("/")[0] for s in train_ids + val_ids + ignored_ids}
    check(val_scenes == split_scenes,
          f"val covers all scenes (val_scenes={sorted(val_scenes)}, "
          f"total={sorted(split_scenes)})")

    # ── 6. Visualizations ─────────────────────────────────
    print(f"\n[6] Visualizations -> {out_dir}/")
    print("=" * 55)

    for si in range(min(2, B_train)):
        stem = tb["sample_id"][si]
        sub = os.path.join(train_viz, stem)
        os.makedirs(sub, exist_ok=True)
        save_image(_to_np(tb["left_rgb"][si].permute(1, 2, 0)),
                   os.path.join(sub, "left_rgb.png"))
        right_3ch = tb["right_nir"][si].repeat(3, 1, 1)
        save_image(_to_np(right_3ch.permute(1, 2, 0)),
                   os.path.join(sub, "right_nir.png"))
        save_heatmap(_to_np(tb["disp_filtered"][si]),
                     os.path.join(sub, "disp_filtered.png"), vmin=0, vmax=30)
        save_mask(_to_np(tb["valid_filtered"][si]),
                  os.path.join(sub, "valid_filtered.png"))
        print(f"  [train] {stem}")

    for si in range(min(2, B_val)):
        stem = vb["sample_id"][si]
        sub = os.path.join(val_viz, stem)
        os.makedirs(sub, exist_ok=True)
        save_image(_to_np(vb["left_rgb"][si].permute(1, 2, 0)),
                   os.path.join(sub, "left_rgb.png"))
        right_3ch = vb["right_nir"][si].repeat(3, 1, 1)
        save_image(_to_np(right_3ch.permute(1, 2, 0)),
                   os.path.join(sub, "right_nir.png"))
        save_heatmap(_to_np(vb["disp_filtered"][si]),
                     os.path.join(sub, "disp_filtered.png"), vmin=0, vmax=30)
        save_mask(_to_np(vb["valid_filtered"][si]),
                  os.path.join(sub, "valid_filtered.png"))
        print(f"  [val] {stem}")

    # ── 7. Save summary ───────────────────────────────────
    summary = {
        "manifest_samples": len(manifest),
        "train_samples": len(train_ids),
        "val_samples": len(val_ids),
        "ignored_samples": len(ignored_ids),
        "per_scene": {sc: dict(info) for sc, info in scene_counts.items()},
        "batch_shapes": {
            "train": {"B": B_train, "H": H, "W": W},
            "val": {"B": B_val, "H": H, "W": W},
        },
        "train_random_crop": not crop_same,
        "val_deterministic": val_crop_same,
        "checks_passed": passed,
        "checks_failed": failed,
    }
    summary_path = os.path.join(out_dir, "split_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Summary: {summary_path}")

    total = passed + failed
    print(f"\n{'=' * 55}")
    print(f"Results: {passed}/{total} checks passed")
    if failed:
        print(f"         {failed} FAILED")
    else:
        print("Sanity check passed.")
    print("=" * 55)


if __name__ == "__main__":
    main()
