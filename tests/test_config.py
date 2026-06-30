"""Unit tests for the unified config system.

Run from project root:
    python tests/test_config.py
"""

import sys
import os
import tempfile

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import yaml
import torch

from utils.config import (
    build_config, save_config, validate_config,
    ConfigDict, ConfigError,
)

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
# Test 1: load default.yaml
# ═══════════════════════════════════════════════════════

def test_load_default():
    print("\n--- Test 1: load default.yaml ---")
    path = os.path.join(_project_root, "config", "default.yaml")
    cfg = build_config(path)
    check("geometry" in cfg, "geometry section exists")
    check("dataset" in cfg, "dataset section exists")
    check("aggregation" in cfg, "aggregation section exists")
    check("experiment" in cfg, "experiment section exists")


# ═══════════════════════════════════════════════════════
# Test 2: merge baseline_hourglass.yaml onto default
# ═══════════════════════════════════════════════════════

def test_merge():
    print("\n--- Test 2: merge baseline_hourglass.yaml ---")
    path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(path)

    # Baseline overrides should take effect
    check(cfg.experiment.name == "baseline_hourglass",
          f"experiment.name == 'baseline_hourglass' (got '{cfg.experiment.name}')")
    check(cfg.aggregation.type == "hourglass",
          f"aggregation.type == 'hourglass' (got '{cfg.aggregation.type}')")

    # Default values should still be present
    check(cfg.geometry.max_disp == 192,
          f"geometry.max_disp == 192 (got {cfg.geometry.max_disp})")
    check(cfg.cost_volume.num_groups == 8,
          f"cost_volume.num_groups == 8 (got {cfg.cost_volume.num_groups})")


# ═══════════════════════════════════════════════════════
# Test 3: dot access
# ═══════════════════════════════════════════════════════

def test_dot_access():
    print("\n--- Test 3: dot access ---")
    path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(path)

    check(cfg.geometry.max_disp == 192,
          f"cfg.geometry.max_disp = {cfg.geometry.max_disp}")
    check(cfg.train.batch_size == 20,
          f"cfg.train.batch_size = {cfg.train.batch_size}")
    check(cfg.aggregation.norm_type == "gn",
          f"cfg.aggregation.norm_type = '{cfg.aggregation.norm_type}'")
    check(cfg.loss.lambda_single == 0.1,
          f"cfg.loss.lambda_single = {cfg.loss.lambda_single}")
    check(cfg.diffusion.enabled == False,
          f"cfg.diffusion.enabled = False")


# ═══════════════════════════════════════════════════════
# Test 4: validate_config passes on valid config
# ═══════════════════════════════════════════════════════

def test_validate_pass():
    print("\n--- Test 4: validate_config on valid config ---")
    path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(path)
    try:
        validate_config(cfg)
        check(True, "validate_config passed on valid config")
    except ConfigError as e:
        check(False, f"validate_config raised: {e}")


# ═══════════════════════════════════════════════════════
# Test 5: validate fails when max_disp % feature_scale != 0
# ═══════════════════════════════════════════════════════

def test_validate_max_disp_divisible():
    print("\n--- Test 5: max_disp %% feature_scale != 0 → error ---")
    cfg = ConfigDict({
        "geometry": {"max_disp": 193, "feature_scale": 4, "disparity_direction": "left_minus_right"},
        "dataset": {"crop_height": 256, "crop_width": 512, "root": _project_root, "scenes": [], "val_ratio": 0},
        "feature": {"feature_channels": 64},
        "cost_volume": {"num_groups": 8},
        "aggregation": {"norm_type": "gn", "base_channels": 16, "in_channels": 8},
        "regression": {"feature_scale": 4},
        "loss": {"lambda_single": 0.1},
        "diffusion": {"enabled": False, "residual_clip_range": 8, "prediction_type": "epsilon"},
    })
    try:
        validate_config(cfg)
        check(False, "should have raised ConfigError for indivisible max_disp")
    except ConfigError as e:
        check("max_disp" in str(e).lower(),
              f"raised expected error: {str(e)[:80]}")


# ═══════════════════════════════════════════════════════
# Test 6: validate fails when crop not divisible by fs
# ═══════════════════════════════════════════════════════

def test_validate_crop_divisible():
    print("\n--- Test 6: crop not divisible by feature_scale → error ---")
    cfg = ConfigDict({
        "geometry": {"max_disp": 192, "feature_scale": 4, "disparity_direction": "left_minus_right"},
        "dataset": {"crop_height": 255, "crop_width": 512, "root": _project_root, "scenes": [], "val_ratio": 0},
        "feature": {"feature_channels": 64},
        "cost_volume": {"num_groups": 8},
        "aggregation": {"norm_type": "gn", "base_channels": 16, "in_channels": 8},
        "regression": {"feature_scale": 4},
        "loss": {"lambda_single": 0.1},
        "diffusion": {"enabled": False, "residual_clip_range": 8, "prediction_type": "epsilon"},
    })
    try:
        validate_config(cfg)
        check(False, "should have raised ConfigError")
    except ConfigError as e:
        check("crop_height" in str(e),
              f"raised expected error: {str(e)[:80]}")


# ═══════════════════════════════════════════════════════
# Test 7: validate fails on unknown norm_type
# ═══════════════════════════════════════════════════════

def test_validate_norm_type():
    print("\n--- Test 7: unknown norm_type → error ---")
    cfg = ConfigDict({
        "geometry": {"max_disp": 192, "feature_scale": 4, "disparity_direction": "left_minus_right"},
        "dataset": {"crop_height": 256, "crop_width": 512, "root": _project_root, "scenes": [], "val_ratio": 0},
        "feature": {"feature_channels": 64},
        "cost_volume": {"num_groups": 8},
        "aggregation": {"norm_type": "in", "base_channels": 16, "in_channels": 8},
        "regression": {"feature_scale": 4},
        "loss": {"lambda_single": 0.1},
        "diffusion": {"enabled": False, "residual_clip_range": 8, "prediction_type": "epsilon"},
    })
    try:
        validate_config(cfg)
        check(False, "should have raised ConfigError for bad norm_type")
    except ConfigError as e:
        check("norm_type" in str(e),
              f"raised expected error: {str(e)[:80]}")


# ═══════════════════════════════════════════════════════
# Test 8: CLI override
# ═══════════════════════════════════════════════════════

def test_cli_override():
    print("\n--- Test 8: CLI override --train.batch_size 8 ---")
    path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(path, cli_args=["--train.batch_size", "8",
                                        "--experiment.name", "cli_test",
                                        "--geometry.max_disp", "64",
                                        "--refiner.max_disp", "64"])
    check(cfg.train.batch_size == 8,
          f"train.batch_size = {cfg.train.batch_size} (expected 8)")
    check(cfg.experiment.name == "cli_test",
          f"experiment.name = '{cfg.experiment.name}' (expected 'cli_test')")
    # max_disp=64 changed but 64 % 4 == 0 still valid
    check(cfg.geometry.max_disp == 64,
          f"geometry.max_disp = {cfg.geometry.max_disp} (expected 64)")


# ═══════════════════════════════════════════════════════
# Test 9: save_config
# ═══════════════════════════════════════════════════════

def test_save_config():
    print("\n--- Test 9: save_config ---")
    path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(path)

    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = os.path.join(tmpdir, "saved_config.yaml")
        save_config(cfg, save_path)
        check(os.path.exists(save_path), f"saved file exists: {save_path}")

        # Reload and verify key values preserved
        with open(save_path, 'r') as f:
            reloaded = yaml.safe_load(f)
        check(reloaded["geometry"]["max_disp"] == 192,
              "reloaded: geometry.max_disp == 192")
        check(reloaded["aggregation"]["norm_type"] == "gn",
              "reloaded: aggregation.norm_type == 'gn'")


# ═══════════════════════════════════════════════════════
# Test 10: build_stereo_baseline from config
# ═══════════════════════════════════════════════════════

def test_build_model_from_config():
    print("\n--- Test 10: build_stereo_baseline from config ---")
    from model.build_model import build_stereo_baseline

    path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(path)

    model = build_stereo_baseline(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    check(n_params > 100_000, f"model has params: {n_params:,}")

    # Dummy forward
    model.eval()
    with torch.no_grad():
        out = model(
            torch.randn(1, 3, 256, 512).clamp(0, 1),
            torch.randn(1, 1, 256, 512).clamp(0, 1),
        )
    check(out["disp_pred"].shape == (1, 256, 512),
          f"disp_pred shape == (1, 256, 512) (got {tuple(out['disp_pred'].shape)})")
    check(out["cost"].shape == (1, 48, 64, 128),
          f"cost shape == (1, 48, 64, 128) (got {tuple(out['cost'].shape)})")
    check(torch.isfinite(out["disp_pred"]).all(), "disp_pred all finite")


# ═══════════════════════════════════════════════════════
# Test 11: build_dataloaders from config
# ═══════════════════════════════════════════════════════

def test_build_dataloaders_from_config():
    print("\n--- Test 11: build_dataloaders from config ---")
    from data.build_dataloader import build_dataloaders

    path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(path)

    # Check data dirs exist
    root = cfg.dataset.root
    if not os.path.isdir(root):
        print("  [SKIP] dataset root not found — cannot test dataloader in this env")
        return

    scene = cfg.dataset.scenes[0]
    sync_sub = cfg.dataset.sync_subdir
    left_dir = os.path.join(root, sync_sub, scene,
                            *cfg.dataset.left_relpath.split("/"))
    if not os.path.isdir(left_dir):
        print("  [SKIP] dataset images not found — cannot test dataloader in this env")
        return

    train_loader, val_loader = build_dataloaders(cfg)
    check(len(train_loader) > 0, f"train_loader has {len(train_loader)} batches")
    batch = next(iter(train_loader))
    check("left_rgb" in batch, "'left_rgb' in batch")
    check("disp_filtered" in batch, "'disp_filtered' in batch")
    check(batch["left_rgb"].shape[1] == 3, "left_rgb has 3 channels")
    check(batch["right_nir"].shape[1] == 1, "right_nir has 1 channel")
    check(batch["valid_filtered"].dtype == torch.bool, "valid_filtered is bool")

    if val_loader is not None:
        check(len(val_loader) > 0, f"val_loader has {len(val_loader)} batches")


# ═══════════════════════════════════════════════════════
# Test 12: build_disparity_loss from config
# ═══════════════════════════════════════════════════════

def test_validate_sample_prediction_type():
    print("\n--- Test 11b: diffusion_encoder prediction_type=sample ---")
    cfg = build_config(os.path.join(_project_root, "config", "default.yaml"))
    cfg.diffusion_encoder.prediction_type = "sample"
    try:
        validate_config(cfg)
        check(True, "sample prediction_type accepted")
    except ConfigError as e:
        check(False, f"sample prediction_type rejected: {e}")


def test_build_loss_from_config():
    print("\n--- Test 12: build_disparity_loss from config ---")
    from loss import build_disparity_loss

    path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(path)

    loss_fn = build_disparity_loss(cfg)
    check(loss_fn.lambda_single == cfg.loss.lambda_single,
          f"lambda_single = {loss_fn.lambda_single}")

    # Compute a dummy loss
    B, H, W = 2, 256, 512
    out = loss_fn(
        torch.randn(B, H, W, requires_grad=True).abs() * 20,
        torch.randn(B, H, W).abs() * 20,
        torch.ones(B, H, W, dtype=torch.bool),
        torch.randn(B, H, W).abs() * 20,
        torch.ones(B, H, W, dtype=torch.bool),
    )
    check(torch.isfinite(out.total_loss).item(), "total_loss finite")
    out.total_loss.backward()
    check(True, "backward OK")


# ═══════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════

def main():
    global _passed, _failed

    print("=" * 55)
    print("Config System — Unit Tests")
    print("=" * 55)

    tests = [
        test_load_default,
        test_merge,
        test_dot_access,
        test_validate_pass,
        test_validate_max_disp_divisible,
        test_validate_crop_divisible,
        test_validate_norm_type,
        test_cli_override,
        test_save_config,
        test_build_model_from_config,
        test_build_dataloaders_from_config,
        test_validate_sample_prediction_type,
        test_build_loss_from_config,
    ]

    for t in tests:
        t()

    total = _passed + _failed
    print(f"\n{'=' * 55}")
    print(f"Results: {_passed}/{total} passed")
    if _failed:
        print(f"         {_failed} FAILED")
        sys.exit(1)
    else:
        print("All tests passed.")
        sys.exit(0)


if __name__ == '__main__':
    main()
