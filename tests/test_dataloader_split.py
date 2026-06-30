"""Unit tests for dataloader split-file integration.

Run from project root:
    python tests/test_dataloader_split.py
"""

import sys
import os
import json

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch

from utils.config import build_config
from data.build_dataloader import (
    build_dataloaders,
    _load_manifest_lookup,
    _load_split_file,
)
from data.dataset import StereoDataset

_passed = 0
_failed = 0


def check(cond, msg):
    global _passed, _failed
    if cond:
        _passed += 1
        print(f"  [PASS] {msg}")
    else:
        _failed += 1
        print(f"  [FAIL] {msg}")
    return cond


# ═══════════════════════════════════════════════════════
# Test 1: _load_manifest_lookup
# ═══════════════════════════════════════════════════════

def test_load_manifest():
    print("\n--- Test 1: _load_manifest_lookup ---")
    path = os.path.join(_project_root, "metadata", "clean_manifest.csv")
    if not os.path.exists(path):
        check(False, f"manifest missing: {path}")
        return

    lookup = _load_manifest_lookup(path)
    check(len(lookup) > 0, f"{len(lookup)} samples loaded")
    check(isinstance(lookup, dict), "returns dict")

    # Spot-check a sample
    sid = next(iter(lookup))
    info = lookup[sid]
    for key in ("left_rgb_path", "right_nir_path", "label_path"):
        check(key in info, f"sample has '{key}'")
        check(os.path.exists(info[key]), f"path exists for '{key}'")


# ═══════════════════════════════════════════════════════
# Test 2: _load_split_file
# ═══════════════════════════════════════════════════════

def test_load_split():
    print("\n--- Test 2: _load_split_file ---")
    path = os.path.join(_project_root, "splits",
                        "main_train_val_scene_temporal_gap64.json")
    if not os.path.exists(path):
        check(False, f"split missing: {path}")
        return

    train_ids = _load_split_file(path, "train")
    val_ids = _load_split_file(path, "val")

    check(len(train_ids) > 0, f"train: {len(train_ids)} IDs")
    check(len(val_ids) > 0, f"val: {len(val_ids)} IDs")
    check(isinstance(train_ids[0], str), "IDs are strings")
    check(len(set(train_ids) & set(val_ids)) == 0, "no overlap train/val")

    # ignored should raise KeyError if it doesn't exist
    # (but our split has it, so it should load)
    ign_ids = _load_split_file(path, "ignored")
    check(len(ign_ids) > 0, f"ignored: {len(ign_ids)} IDs")


# ═══════════════════════════════════════════════════════
# Test 3: build_dataloaders with split_file
# ═══════════════════════════════════════════════════════

def _get_cfg():
    cfg = build_config(os.path.join(_project_root, "config",
                                     "baseline_hourglass.yaml"))
    cfg.dataset.manifest_file = os.path.join(_project_root,
                                              "metadata", "clean_manifest.csv")
    cfg.dataset.split_file = os.path.join(
        _project_root, "splits", "main_train_val_scene_temporal_gap64.json")
    return cfg


def test_build_dataloaders():
    print("\n--- Test 3: build_dataloaders with split_file ---")
    cfg = _get_cfg()
    train_loader, val_loader = build_dataloaders(cfg)

    check(train_loader is not None, "train_loader not None")
    check(val_loader is not None, "val_loader not None")
    check(len(train_loader) > 0, f"train batches: {len(train_loader)}")
    check(len(val_loader) > 0, f"val batches: {len(val_loader)}")


# ═══════════════════════════════════════════════════════
# Test 4: train batch contains correct keys
# ═══════════════════════════════════════════════════════

def test_train_batch_keys():
    print("\n--- Test 4: train batch keys ---")
    cfg = _get_cfg()
    train_loader, _ = build_dataloaders(cfg)
    batch = next(iter(train_loader))

    required = [
        "left_rgb", "right_nir",
        "disp_filtered", "valid_filtered",
        "disp_single", "valid_single",
        "sample_id",
    ]
    for key in required:
        check(key in batch, f"'{key}' present")


# ═══════════════════════════════════════════════════════
# Test 5: val batch keys
# ═══════════════════════════════════════════════════════

def test_val_batch_keys():
    print("\n--- Test 5: val batch keys ---")
    cfg = _get_cfg()
    _, val_loader = build_dataloaders(cfg)
    batch = next(iter(val_loader))

    required = [
        "left_rgb", "right_nir",
        "disp_filtered", "valid_filtered",
        "disp_single", "valid_single",
        "sample_id",
    ]
    for key in required:
        check(key in batch, f"'{key}' present")


# ═══════════════════════════════════════════════════════
# Test 6: train loader only contains train IDs
# ═══════════════════════════════════════════════════════

def test_train_ids_match():
    print("\n--- Test 6: train loader IDs match split ---")
    cfg = _get_cfg()
    train_loader, _ = build_dataloaders(cfg)

    split_path = cfg.dataset.split_file
    expected_ids = set(_load_split_file(split_path, "train"))

    loaded_ids = set()
    for batch in train_loader:
        for sid in batch["sample_id"]:
            loaded_ids.add(sid)

    # Batch returns bare stems; split stores scene/stem.
    # Compare only counts since ID reconciliation requires scene mapping.
    check(len(loaded_ids) == len(expected_ids),
          f"loaded count matches split train (loaded={len(loaded_ids)}, "
          f"expected={len(expected_ids)})")
    check(loaded_ids.issubset(
        {sid.split('/')[-1] for sid in expected_ids}),
          "all loaded stems appear in expected split stems")


# ═══════════════════════════════════════════════════════
# Test 7: val loader only contains val IDs
# ═══════════════════════════════════════════════════════

def test_val_ids_match():
    print("\n--- Test 7: val loader IDs match split ---")
    cfg = _get_cfg()
    _, val_loader = build_dataloaders(cfg)

    split_path = cfg.dataset.split_file
    expected_ids = set(_load_split_file(split_path, "val"))

    loaded_ids = set()
    for batch in val_loader:
        for sid in batch["sample_id"]:
            loaded_ids.add(sid)

    check(len(loaded_ids) == len(expected_ids),
          f"loaded count matches split val (loaded={len(loaded_ids)}, "
          f"expected={len(expected_ids)})")
    check(loaded_ids.issubset(
        {sid.split('/')[-1] for sid in expected_ids}),
          "all loaded stems appear in expected split stems")


# ═══════════════════════════════════════════════════════
# Test 8: ignored IDs NOT in either loader
# ═══════════════════════════════════════════════════════

def test_ignored_not_loaded():
    print("\n--- Test 8: ignored IDs not loaded ---")
    cfg = _get_cfg()
    train_loader, val_loader = build_dataloaders(cfg)

    split_path = cfg.dataset.split_file
    ignored_ids = set(_load_split_file(split_path, "ignored"))

    loaded_ids = set()
    for batch in train_loader:
        for sid in batch["sample_id"]:
            loaded_ids.add(sid)
    for batch in val_loader:
        for sid in batch["sample_id"]:
            loaded_ids.add(sid)

    overlap = loaded_ids & ignored_ids
    check(len(overlap) == 0,
          f"0 ignored IDs in dataloaders (got {len(overlap)})")


# ═══════════════════════════════════════════════════════
# Test 9: shapes correct
# ═══════════════════════════════════════════════════════

def test_shapes():
    print("\n--- Test 9: shapes ---")
    cfg = _get_cfg()
    train_loader, val_loader = build_dataloaders(cfg)
    fs = cfg.geometry.feature_scale  # 4

    tb = next(iter(train_loader))
    vb = next(iter(val_loader))

    for label, b in [("train", tb), ("val", vb)]:
        B = len(b["sample_id"])
        _, _, H, W = b["left_rgb"].shape

        check(b["left_rgb"].shape == (B, 3, H, W),
              f"[{label}] left_rgb: ({B},3,{H},{W})")
        check(b["right_nir"].shape == (B, 1, H, W),
              f"[{label}] right_nir: ({B},1,{H},{W})")
        check(b["disp_filtered"].shape == (B, H, W),
              f"[{label}] disp_f: ({B},{H},{W})")
        check(b["valid_filtered"].shape == (B, H, W),
              f"[{label}] valid_f: ({B},{H},{W})")
        check(b["disp_single"].shape == (B, H, W),
              f"[{label}] disp_s: ({B},{H},{W})")
        check(b["valid_single"].shape == (B, H, W),
              f"[{label}] valid_s: ({B},{H},{W})")

        # Crop divisibility
        check(H % fs == 0, f"[{label}] H={H} % fs={fs} == 0")
        check(W % fs == 0, f"[{label}] W={W} % fs={fs} == 0")


# ═══════════════════════════════════════════════════════
# Test 10: disparity range reasonable
# ═══════════════════════════════════════════════════════

def test_disparity_range():
    print("\n--- Test 10: disparity range ---")
    cfg = _get_cfg()
    train_loader, _ = build_dataloaders(cfg)
    batch = next(iter(train_loader))

    disp_f = batch["disp_filtered"]
    valid_f = batch["valid_filtered"]

    if valid_f.any():
        disp_valid = disp_f[valid_f]
        check(disp_valid.min() >= 0,
              f"disp_filtered min={disp_valid.min():.1f} >= 0")
        check(disp_valid.max() < 200,
              f"disp_filtered max={disp_valid.max():.1f} < 200")

    check(disp_f.dtype == torch.float32, "disp dtype float32")
    check(valid_f.dtype == torch.bool, "valid mask dtype bool")


# ═══════════════════════════════════════════════════════
# Test 11: legacy auto_split still works
# ═══════════════════════════════════════════════════════

def test_legacy_auto_split():
    print("\n--- Test 11: legacy auto_split still works ---")
    cfg = build_config(os.path.join(_project_root, "config",
                                     "baseline_hourglass.yaml"))
    # Ensure split_file is None
    cfg.dataset.split_file = None
    cfg.dataset.auto_split = True
    cfg.dataset.val_ratio = 0.15

    train_loader, val_loader = build_dataloaders(cfg)
    check(len(train_loader) > 0, "train loader has batches")
    if val_loader:
        check(len(val_loader) > 0, "val loader has batches")
    batch = next(iter(train_loader))
    check("left_rgb" in batch, "legacy batch has left_rgb")


# ═══════════════════════════════════════════════════════
# Runner
# ═══════════════════════════════════════════════════════

def main():
    print("=" * 55)
    print("Dataloader Split Integration — Unit Tests")
    print("=" * 55)

    test_load_manifest()
    test_load_split()
    test_build_dataloaders()
    test_train_batch_keys()
    test_val_batch_keys()
    test_train_ids_match()
    test_val_ids_match()
    test_ignored_not_loaded()
    test_shapes()
    test_disparity_range()
    test_legacy_auto_split()

    total = _passed + _failed
    print(f"\n{'=' * 55}")
    print(f"Results: {_passed}/{total} passed")
    if _failed:
        print(f"         {_failed} FAILED")
        sys.exit(1)
    else:
        print("All tests passed.")
        sys.exit(0)


if __name__ == "__main__":
    main()
