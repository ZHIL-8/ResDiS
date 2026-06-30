"""Unit tests for the checkpoint system.

Run from project root:
    python tests/test_checkpoint.py
"""

import sys
import os
import json
import tempfile

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch
import torch.nn as nn
import torch.optim as optim

from utils.checkpoint import (
    save_checkpoint, load_checkpoint, load_model_weights_only,
    get_checkpoint_metadata, CheckpointManager,
    strip_module_prefix, add_module_prefix,
    validate_checkpoint_schema,
    SUPPORTED_CHECKPOINT_TYPES, CHECKPOINT_VERSION,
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
# Test 1: save_checkpoint 基础
# ═══════════════════════════════════════════════════════

def test_save_checkpoint_basic():
    print("\n--- Test 1: save_checkpoint basic ---")
    model = nn.Linear(4, 2)
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    metrics = {"epe_filtered": 1.85, "epe_single": 3.2}
    cfg = {"train": {"epochs": 200}}

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "test.pt")
        save_checkpoint(path, model, optimizer=optimizer,
                        epoch=3, global_step=96,
                        metrics=metrics, cfg=cfg,
                        checkpoint_type="baseline")

        check(os.path.exists(path), "checkpoint file exists")
        check(not os.path.exists(path + ".tmp"), "no leftover .tmp")

        ckpt = torch.load(path, map_location="cpu")
        check("model_state_dict" in ckpt, "has model_state_dict")
        check(ckpt["epoch"] == 3, "epoch == 3")
        check(ckpt["global_step"] == 96, "global_step == 96")
        check(ckpt["metrics"]["epe_filtered"] == 1.85, "metrics.epe_filtered ok")
        check(ckpt["checkpoint_version"] == CHECKPOINT_VERSION,
              f"version == {CHECKPOINT_VERSION}")
        check(ckpt["checkpoint_type"] == "baseline", "type == baseline")
        # Config embedded
        check(ckpt.get("config", {}).get("train", {}).get("epochs") == 200,
              "config embedded correctly")


# ═══════════════════════════════════════════════════════
# Test 2: load_checkpoint — full resume with corrupt test
# ═══════════════════════════════════════════════════════

def test_load_checkpoint_restore():
    print("\n--- Test 2: load_checkpoint restore ---")
    model = nn.Linear(4, 2)
    # Record initial weights
    w0 = {k: v.clone() for k, v in model.state_dict().items()}
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    optimizer.step()  # create state

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "test.pt")
        save_checkpoint(path, model, optimizer=optimizer,
                        epoch=5, global_step=160,
                        metrics={"epe": 2.5}, cfg={},
                        checkpoint_type="baseline")

        # Corrupt weights
        for p in model.parameters():
            p.data.add_(100.0)

        # Verify corruption
        for k in w0:
            diff = (model.state_dict()[k] - w0[k]).abs().max().item()
            check(diff > 50, f"weight '{k}' corrupted (diff={diff:.1f})")

        # Load back
        optimizer2 = optim.Adam(model.parameters(), lr=0.999)
        ckpt = load_checkpoint(path, model, optimizer2)
        check(ckpt["epoch"] == 5, f"epoch restored: {ckpt['epoch']}")
        check(ckpt["global_step"] == 160, f"step restored: {ckpt['global_step']}")

        # Weights restored
        for k in w0:
            diff = (model.state_dict()[k] - w0[k]).abs().max().item()
            check(diff < 1e-5, f"weight '{k}' restored (diff={diff:.2e})")


# ═══════════════════════════════════════════════════════
# Test 3: optimizer state resume
# ═══════════════════════════════════════════════════════

def test_optimizer_resume():
    print("\n--- Test 3: optimizer state resume ---")
    model = nn.Linear(4, 2)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    x = torch.randn(4, 4)
    y = model(x).sum()
    y.backward()
    optimizer.step()  # step=1

    opt_state_before = optimizer.state_dict()

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "test.pt")
        save_checkpoint(path, model, optimizer=optimizer,
                        epoch=1, global_step=1, cfg={})

        # New optimizer with different lr
        opt2 = optim.Adam(model.parameters(), lr=0.999)
        ckpt = load_checkpoint(path, model, opt2, load_optimizer=True)

        # LR restored
        restored_lr = opt2.param_groups[0]["lr"]
        check(abs(restored_lr - 0.01) < 1e-9,
              f"optimizer lr restored: {restored_lr} (expected 0.01)")

        # Step count restored
        restored_step = opt2.state_dict()["state"][0]["step"].item()
        check(restored_step == 1.0,
              f"optimizer step restored: {restored_step} (expected 1.0)")

        # verify opt state was in checkpoint
        check("optimizer_state_dict" in ckpt, "optimizer_state_dict in ckpt")


# ═══════════════════════════════════════════════════════
# Test 4: weights_only — no optimizer restoration
# ═══════════════════════════════════════════════════════

def test_weights_only():
    print("\n--- Test 4: weights_only ---")
    model = nn.Linear(4, 2)
    w0 = {k: v.clone() for k, v in model.state_dict().items()}
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    optimizer.step()

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "test.pt")
        save_checkpoint(path, model, optimizer=optimizer,
                        epoch=1, global_step=1, cfg={})

        # Load weights only into a fresh model + verify weights restored
        model2 = nn.Linear(4, 2)
        opt2 = optim.Adam(model2.parameters(), lr=0.999)
        # Record opt state before load (should NOT change)
        lr_before = opt2.param_groups[0]["lr"]

        ckpt = load_model_weights_only(path, model2)

        for k in w0:
            diff = (model2.state_dict()[k] - w0[k]).abs().max().item()
            check(diff < 1e-5,
                  f"weights-only: '{k}' restored (diff={diff:.2e})")

        # Optimizer should NOT have been modified (weights-only)
        check(abs(opt2.param_groups[0]["lr"] - lr_before) < 1e-9,
              f"optimizer lr unchanged after weights_only load (lr={opt2.param_groups[0]['lr']})")


# ═══════════════════════════════════════════════════════
# Test 5: strip_module_prefix
# ═══════════════════════════════════════════════════════

def test_strip_module_prefix():
    print("\n--- Test 5: strip_module_prefix ---")
    from collections import OrderedDict
    sd = OrderedDict([
        ("module.conv.weight", torch.zeros(3, 3)),
        ("module.conv.bias", torch.zeros(3)),
        ("bn.weight", torch.ones(3)),
        ("bn.bias", torch.zeros(3)),
    ])
    stripped = strip_module_prefix(sd)
    check("conv.weight" in stripped, "module. removed: conv.weight present")
    check("conv.bias" in stripped, "module. removed: conv.bias present")
    check("bn.weight" in stripped, "non-module key preserved")
    check("bn.bias" in stripped, "non-module key preserved")
    check("module.conv.weight" not in stripped, "no module. prefix left")
    check(len(stripped) == 4, f"4 keys total (got {len(stripped)})")

    # Round-trip
    added = add_module_prefix(stripped)
    check("module.conv.weight" in added, "add_module_prefix: key present")
    check("module.bn.weight" in added, "add: all keys prefixed")


# ═══════════════════════════════════════════════════════
# Test 6: CheckpointManager — save_last
# ═══════════════════════════════════════════════════════

def test_ckpt_manager_last():
    print("\n--- Test 6: CheckpointManager save_last ---")
    model = nn.Linear(4, 2)
    optimizer = optim.SGD(model.parameters(), lr=0.1)

    with tempfile.TemporaryDirectory() as tmp:
        mgr = CheckpointManager(tmp, {}, checkpoint_prefix="test",
                                 monitor_metrics={"epe": "epe"})
        mgr.save_last(model, optimizer=optimizer, epoch=3, global_step=30,
                      metrics={"epe": 5.0})

        last_path = os.path.join(tmp, "test_last.pt")
        check(os.path.exists(last_path), "test_last.pt exists")

        meta = get_checkpoint_metadata(last_path)
        check(meta["epoch"] == 3, "last: epoch == 3")
        check(meta["is_best"] == False, "last: is_best == False")


# ═══════════════════════════════════════════════════════
# Test 7: CheckpointManager — best tracking (mode=min)
# ═══════════════════════════════════════════════════════

def test_ckpt_manager_best_min():
    print("\n--- Test 7: CheckpointManager best (mode=min) ---")
    model = nn.Linear(4, 2)
    optimizer = optim.SGD(model.parameters(), lr=0.1)

    with tempfile.TemporaryDirectory() as tmp:
        mgr = CheckpointManager(tmp, {}, checkpoint_prefix="test",
                                 monitor_metrics={"epe": "epe"},
                                 mode="min")

        # Epoch 1: epe=10 → becomes best (first)
        mgr.save_best_if_needed(model, optimizer=optimizer,
                                epoch=1, global_step=10,
                                metrics={"epe": 10.0})
        best1 = mgr.best_metrics
        check(abs(best1["best_epe"] - 10.0) < 0.01,
              f"epoch1 best=10.0 (got {best1['best_epe']})")

        # Epoch 2: epe=12 → NOT better
        mgr.save_best_if_needed(model, optimizer=optimizer,
                                epoch=2, global_step=20,
                                metrics={"epe": 12.0})
        best2 = mgr.best_metrics
        check(abs(best2["best_epe"] - 10.0) < 0.01,
              f"epoch2 best still 10.0 (got {best2['best_epe']})")

        # Epoch 3: epe=3 → new best
        mgr.save_best_if_needed(model, optimizer=optimizer,
                                epoch=3, global_step=30,
                                metrics={"epe": 3.0})
        best3 = mgr.best_metrics
        check(abs(best3["best_epe"] - 3.0) < 0.01,
              f"epoch3 best=3.0 (got {best3['best_epe']})")
        check(best3["best_epe_epoch"] == 3,
              f"best epoch=3 (got {best3['best_epe_epoch']})")
        check(best3["best_epe_step"] == 30,
              f"best step=30 (got {best3['best_epe_step']})")

        # Files: best should exist
        check(os.path.exists(os.path.join(tmp, "test_best_epe.pt")),
              "test_best_epe.pt exists")


# ═══════════════════════════════════════════════════════
# Test 8: best_metrics.json
# ═══════════════════════════════════════════════════════

def test_best_metrics_json():
    print("\n--- Test 8: best_metrics.json ---")
    model = nn.Linear(4, 2)

    with tempfile.TemporaryDirectory() as tmp:
        mgr = CheckpointManager(tmp, {}, checkpoint_prefix="test",
                                 monitor_metrics={"epe": "epe"})

        mgr.save_best_if_needed(model, epoch=5, global_step=50,
                                metrics={"epe": 2.0})

        json_path = os.path.join(tmp, "best_metrics.json")
        check(os.path.exists(json_path), "best_metrics.json saved")

        with open(json_path) as f:
            data = json.load(f)
        check(abs(data["best_epe"] - 2.0) < 0.01, "json: best_epe correct")
        check(data["best_epe_epoch"] == 5, "json: epoch correct")
        check(data["best_epe_step"] == 50, "json: step correct")


# ═══════════════════════════════════════════════════════
# Test 9: atomic save — no .tmp leftovers
# ═══════════════════════════════════════════════════════

def test_atomic_save():
    print("\n--- Test 9: atomic save — no .tmp leftovers ...")
    model = nn.Linear(4, 2)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ckpt.pt")
        # Save multiple times
        for i in range(5):
            save_checkpoint(path, model, epoch=i, global_step=i * 10, cfg={})

        check(os.path.exists(path), "checkpoint exists")
        check(not os.path.exists(path + ".tmp"), "no .tmp leftover")

        # Also check no other .tmp files in directory
        tmp_files = [f for f in os.listdir(tmp) if f.endswith(".tmp")]
        check(len(tmp_files) == 0,
              f"0 .tmp files in dir (got {len(tmp_files)})")


# ═══════════════════════════════════════════════════════
# Test 10: sanity check — full pipeline with real model
# ═══════════════════════════════════════════════════════

def test_full_pipeline_with_baseline():
    print("\n--- Test 10: full pipeline with real baseline model ---")
    from utils.config import build_config
    from utils.baseline_checkpoint import (
        save_baseline_checkpoint,
        load_baseline_checkpoint,
        load_baseline_for_eval,
    )
    from model.build_model import build_stereo_baseline
    from loss import DisparityLoss, DisparityLossOutput

    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    if not os.path.exists(cfg_path):
        print("  [SKIP] config not found")
        return

    cfg = build_config(cfg_path)
    model = build_stereo_baseline(cfg)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Dummy loss_out
    loss_out = DisparityLossOutput(
        total_loss=torch.tensor(0.856),
        loss_filtered=torch.tensor(0.723),
        loss_single=torch.tensor(1.331),
        epe_filtered=1.69, epe_single=2.51,
        valid_ratio_f=0.135, valid_ratio_s=0.009,
    )

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_dir = os.path.join(tmp, "checkpoints")
        mgr = CheckpointManager(
            ckpt_dir, cfg,
            checkpoint_prefix="baseline",
            monitor_metrics={"filtered": "epe_filtered",
                             "single": "epe_single"},
        )

        # Save
        save_baseline_checkpoint(
            mgr, model, optimizer=optimizer,
            epoch=5, global_step=160, loss_out=loss_out,
        )
        check(os.path.exists(os.path.join(ckpt_dir, "baseline_last.pt")),
              "baseline_last.pt saved")
        check(os.path.exists(os.path.join(ckpt_dir, "baseline_best_filtered.pt")),
              "baseline_best_filtered.pt saved")

        # Load (full resume)
        model2 = build_stereo_baseline(cfg)
        opt2 = optim.Adam(model2.parameters(), lr=0.999)
        ckpt_r = load_baseline_checkpoint(
            os.path.join(ckpt_dir, "baseline_last.pt"),
            model2, opt2,
        )
        check(ckpt_r["epoch"] == 5, f"resume: epoch == 5")
        check("epe_filtered" in ckpt_r.get("metrics", {}),
              "resume: epe_filtered in metrics")

        # Load (eval only)
        model3 = build_stereo_baseline(cfg)
        ckpt_e = load_baseline_for_eval(
            os.path.join(ckpt_dir, "baseline_best_filtered.pt"), model3,
        )
        check(ckpt_e.get("metrics", {}).get("epe_filtered") == 1.69,
              "eval: metrics.epe_filtered == 1.69")

        # Dummy forward after eval load
        model3.eval()
        B, H, W = 1, 256, 512
        with torch.no_grad():
            out = model3(
                torch.randn(B, 3, H, W).clamp(0, 1),
                torch.randn(B, 1, H, W).clamp(0, 1),
            )
        check(out["disp_pred"].shape == (B, H, W),
              f"eval forward: disp_pred {tuple(out['disp_pred'].shape)}")
        check(torch.isfinite(out["disp_pred"]).all(),
              "eval forward: finite")


# ═══════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════

def main():
    global _passed, _failed

    print("=" * 55)
    print("Checkpoint System — Unit Tests")
    print("=" * 55)

    tests = [
        test_save_checkpoint_basic,
        test_load_checkpoint_restore,
        test_optimizer_resume,
        test_weights_only,
        test_strip_module_prefix,
        test_ckpt_manager_last,
        test_ckpt_manager_best_min,
        test_best_metrics_json,
        test_atomic_save,
        test_full_pipeline_with_baseline,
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
