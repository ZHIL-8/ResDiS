"""Unit tests for training pipeline (lightweight, no long training).

Run from project root:
    python tests/test_train_resdis.py
"""

import sys
import os
import json
import tempfile
from types import SimpleNamespace

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch

from utils.config import build_config, save_config, ConfigError
from data.build_dataloader import build_dataloaders
from model.build_model import (
    build_stereo_baseline,
    build_residual_diffusion_stereo,
)
from model.residual_diffusion_stereo import (
    ResidualDiffusionStereo,
    count_parameters,
)
from loss.resdis_loss import build_resdis_loss
from training.optim import (
    build_optimizer,
    build_scheduler,
    set_training_stage,
)
from training.train_epoch import train_one_epoch
from training.val_epoch import validate_one_epoch
from training.train_resdis import _load_weights_for_stage
from training.utils import (
    set_random_seed,
    get_device,
    move_batch_to_device,
)

_passed = 0
_failed = 0


def _demo_split_path():
    return os.path.join(_project_root, "outputs", "splits_demo_74", "split.json")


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
# Test 1: configs load
# ═══════════════════════════════════════════════════════

def test_configs_load():
    print("\n--- Test 1: configs load ---")
    for fname in ["baseline.yaml", "diffusion_refiner.yaml", "joint.yaml"]:
        path = os.path.join(_project_root, "config", fname)
        if not os.path.exists(path):
            check(False, f"{fname} missing")
            continue
        try:
            cfg = build_config(path)
            check(cfg.train.stage is not None,
                  f"{fname}: stage={cfg.train.stage}")
        except Exception as e:
            check(False, f"{fname}: {e}")


# ═══════════════════════════════════════════════════════
# Test 2: build components
# ═══════════════════════════════════════════════════════

def test_build_components():
    print("\n--- Test 2: build train components ---")
    cfg_path = os.path.join(_project_root, "config", "baseline.yaml")
    cfg = build_config(cfg_path)
    cfg.dataloader.train_batch_size = 1
    cfg.dataloader.num_workers = 0

    # Dataloader
    cfg.dataset.split_file = _demo_split_path()
    cfg.dataset.manifest_file = os.path.join(
        _project_root, "metadata", "clean_manifest.csv")

    train_loader, val_loader = build_dataloaders(cfg)
    check(len(train_loader) > 0, f"train_loader: {len(train_loader)} batches")

    # Model
    model = build_residual_diffusion_stereo(cfg)
    check(isinstance(model, ResidualDiffusionStereo), "model built")
    total, _ = count_parameters(model)
    check(total > 1_000_000, f"total params > 1M ({total:,})")

    # Stage setup
    set_training_stage(model, cfg)

    # Loss
    loss_fn = build_resdis_loss(cfg)
    check(loss_fn is not None, "loss built")

    # Optimizer
    opt = build_optimizer(cfg, model)
    check(len(opt.param_groups) > 0, "optimizer has param groups")

    # Scheduler
    sched_info = build_scheduler(cfg, opt, max(1, len(train_loader)))
    check(sched_info is not None, "scheduler built")


# ═══════════════════════════════════════════════════════
# Test 3: train_one_epoch dry-run
# ═══════════════════════════════════════════════════════

def test_train_one_epoch_dryrun():
    print("\n--- Test 3: train_one_epoch dry-run ---")
    cfg_path = os.path.join(_project_root, "config", "baseline.yaml")
    cfg = build_config(cfg_path)
    cfg.train.stage = "baseline"
    cfg.train.epochs = 1
    cfg.train.grad_accum_steps = 1
    cfg.train.amp = False
    cfg.dataloader.train_batch_size = 1
    cfg.dataloader.num_workers = 0
    cfg.dataset.split_file = _demo_split_path()
    cfg.dataset.manifest_file = os.path.join(
        _project_root, "metadata", "clean_manifest.csv")

    device = torch.device("cpu")

    train_loader, _ = build_dataloaders(cfg)
    model = build_residual_diffusion_stereo(cfg)
    model.to(device)
    set_training_stage(model, cfg)
    loss_fn = build_resdis_loss(cfg)
    opt = build_optimizer(cfg, model)
    sched_info = build_scheduler(cfg, opt, 1)
    scaler = torch.cuda.amp.GradScaler(enabled=False)

    metrics = train_one_epoch(
        model, train_loader, loss_fn, opt,
        sched_info, scaler, device, epoch=1, cfg=cfg)

    check("train_loss" in metrics, "train_loss present")
    check(metrics["train_loss"] > 0, f"train_loss > 0 ({metrics['train_loss']:.2f})")
    check("train_grad_norm" in metrics, "train_grad_norm present")
    check(torch.isfinite(torch.tensor(metrics["train_loss"])).item(),
          "train_loss finite")


# ═══════════════════════════════════════════════════════
# Test 4: validate_one_epoch dry-run
# ═══════════════════════════════════════════════════════

def test_validate_one_epoch_dryrun():
    print("\n--- Test 4: validate_one_epoch dry-run ---")
    cfg_path = os.path.join(_project_root, "config", "baseline.yaml")
    cfg = build_config(cfg_path)
    cfg.train.stage = "baseline"
    cfg.dataset.split_file = _demo_split_path()
    cfg.dataset.manifest_file = os.path.join(
        _project_root, "metadata", "clean_manifest.csv")
    cfg.dataloader.train_batch_size = 1
    cfg.dataloader.val_batch_size = 1
    cfg.dataloader.num_workers = 0

    device = torch.device("cpu")

    train_loader, val_loader = build_dataloaders(cfg)
    model = build_residual_diffusion_stereo(cfg)
    model.to(device)
    set_training_stage(model, cfg)
    loss_fn = build_resdis_loss(cfg)

    val_metrics = validate_one_epoch(
        model, val_loader, loss_fn, device, cfg, max_batches=1)

    check(val_metrics is not None, "val_metrics not None")
    check("total_loss" in val_metrics, "total_loss present")
    check(val_metrics.get("base_epe_filtered") is not None
          or val_metrics.get("teacher_forced_final_epe_filtered") is not None
          or val_metrics.get("infer_final_epe_filtered") is not None,
          "at least one EPE metric present")


# ═══════════════════════════════════════════════════════
# Test 5: stage="baseline" dry-run (full mini epoch)
# ═══════════════════════════════════════════════════════

def test_stage_baseline_dryrun():
    print("\n--- Test 5: stage='baseline' full mini epoch ---")
    cfg_path = os.path.join(_project_root, "config", "baseline.yaml")
    cfg = build_config(cfg_path)
    cfg.train.stage = "baseline"
    cfg.dataloader.train_batch_size = 1
    cfg.dataloader.val_batch_size = 1
    cfg.dataloader.num_workers = 0
    cfg.dataset.split_file = _demo_split_path()
    cfg.dataset.manifest_file = os.path.join(
        _project_root, "metadata", "clean_manifest.csv")

    device = torch.device("cpu")
    set_random_seed(42)

    train_loader, val_loader = build_dataloaders(cfg)
    model = build_residual_diffusion_stereo(cfg)
    model.to(device)
    set_training_stage(model, cfg)
    loss_fn = build_resdis_loss(cfg)
    opt = build_optimizer(cfg, model)
    sched_info = build_scheduler(cfg, opt, 1)
    scaler = torch.cuda.amp.GradScaler(enabled=False)

    # Forward + backward on first batch
    batch = next(iter(train_loader))
    batch = move_batch_to_device(batch, device)
    model.train()
    out = model(batch)
    loss_out = loss_fn(out, batch)
    loss = loss_out["total_loss"]
    loss.backward()

    # Check grads BEFORE zero_grad
    check(torch.isfinite(loss).item(), "loss finite")
    check(loss.item() > 0, f"loss > 0 ({loss.item():.2f})")

    bs_grad = any(p.grad is not None for p in model.baseline.parameters())
    rf_grad = any(p.grad is not None for p in model.refiner.parameters())

    opt.step()
    opt.zero_grad()
    check(bs_grad, "baseline has grad")
    check(not rf_grad, "refiner has NO grad in baseline mode")

    # d_final should not be in baseline output
    check("d_final" not in out,
          "no d_final in baseline output (refiner not used)")
    check("d0" in out, "d0 present")


# ═══════════════════════════════════════════════════════
# Test 6: stage="diffusion_frozen" dry-run
# ═══════════════════════════════════════════════════════

def test_stage_diffusion_frozen_dryrun():
    print("\n--- Test 6: stage='diffusion_frozen' dry-run ---")
    cfg_path = os.path.join(_project_root, "config", "baseline.yaml")
    cfg = build_config(cfg_path)
    cfg.train.stage = "diffusion_frozen"
    cfg.dataloader.train_batch_size = 1
    cfg.dataloader.num_workers = 0
    cfg.dataset.split_file = _demo_split_path()
    cfg.dataset.manifest_file = os.path.join(
        _project_root, "metadata", "clean_manifest.csv")

    device = torch.device("cpu")
    set_random_seed(42)

    train_loader, _ = build_dataloaders(cfg)
    model = build_residual_diffusion_stereo(cfg)
    model.to(device)
    set_training_stage(model, cfg)

    # Verify freeze state
    bs_frozen = all(not p.requires_grad for p in model.baseline.parameters())
    rf_trainable = all(p.requires_grad for p in model.refiner.parameters())
    check(bs_frozen, "baseline frozen")
    check(rf_trainable, "refiner trainable")

    loss_fn = build_resdis_loss(cfg)
    opt = build_optimizer(cfg, model)

    # Forward + backward
    batch = next(iter(train_loader))
    batch = move_batch_to_device(batch, device)
    model.train()
    out = model(batch)
    loss_out = loss_fn(out, batch)
    loss = loss_out["total_loss"]
    loss.backward()

    check(torch.isfinite(loss).item(), "loss_diff finite")
    check("d_final" in out, "d_final present")
    check("d0" in out, "d0 present")

    # Baseline should NOT have grad
    bs_grad = any(p.grad is not None for p in model.baseline.parameters())
    check(not bs_grad, "baseline has NO grad in frozen mode")

    # Refiner should have grad
    rf_grad = all(p.grad is not None
                  for p in model.refiner.denoiser.parameters())
    check(rf_grad, "refiner denoiser has grad")


# ═══════════════════════════════════════════════════════
# Test 7: stage="joint" dry-run
# ═══════════════════════════════════════════════════════

def test_stage_joint_dryrun():
    print("\n--- Test 7: stage='joint' dry-run ---")
    cfg_path = os.path.join(_project_root, "config", "baseline.yaml")
    cfg = build_config(cfg_path)
    cfg.train.stage = "joint"
    cfg.dataloader.train_batch_size = 1
    cfg.dataloader.num_workers = 0
    cfg.dataset.split_file = _demo_split_path()
    cfg.dataset.manifest_file = os.path.join(
        _project_root, "metadata", "clean_manifest.csv")

    device = torch.device("cpu")
    set_random_seed(42)

    train_loader, _ = build_dataloaders(cfg)
    model = build_residual_diffusion_stereo(cfg)
    model.to(device)
    set_training_stage(model, cfg)

    # Verify: feature_extractor frozen, hourglass + refiner trainable
    feat_frozen = all(
        not p.requires_grad
        for p in model.baseline.feature_extractor.parameters()
    )
    check(feat_frozen, "feature_extractor frozen in joint")

    hg_trainable = (
        hasattr(model.baseline, 'cost_aggregation') and
        any(p.requires_grad
            for p in model.baseline.cost_aggregation.parameters())
    )
    check(hg_trainable, "hourglass trainable in joint")

    rf_trainable = any(p.requires_grad for p in model.refiner.parameters())
    check(rf_trainable, "refiner trainable in joint")

    loss_fn = build_resdis_loss(cfg)
    opt = build_optimizer(cfg, model)

    # Forward + backward
    batch = next(iter(train_loader))
    batch = move_batch_to_device(batch, device)
    model.train()
    out = model(batch)
    loss_out = loss_fn(out, batch)
    loss = loss_out["total_loss"]
    loss.backward()

    check(torch.isfinite(loss).item(), "loss finite")
    check(out["loss_diff"].item() > 0, "loss_diff > 0")

    # Both baseline (hourglass part) and refiner should have grad
    hg_grad = (
        hasattr(model.baseline, 'cost_aggregation') and
        any(p.grad is not None
            for p in model.baseline.cost_aggregation.parameters())
    )
    rf_grad = all(p.grad is not None
                  for p in model.refiner.denoiser.parameters())
    check(hg_grad, "hourglass has grad in joint")
    check(rf_grad, "refiner denoiser has grad in joint")


# ═══════════════════════════════════════════════════════
# Test 8: checkpoint save/load round-trip
# ═══════════════════════════════════════════════════════

def test_checkpoint_save_load():
    print("\n--- Test 8: checkpoint save/load (stage=baseline) ---")
    from utils.checkpoint import save_checkpoint, load_checkpoint
    from model.residual_diffusion_stereo import freeze_module, unfreeze_module

    cfg_path = os.path.join(_project_root, "config", "baseline.yaml")
    cfg = build_config(cfg_path)
    cfg.train.stage = "baseline"
    cfg.dataloader.train_batch_size = 1
    cfg.dataloader.num_workers = 0
    cfg.dataset.split_file = _demo_split_path()
    cfg.dataset.manifest_file = os.path.join(
        _project_root, "metadata", "clean_manifest.csv")

    train_loader, _ = build_dataloaders(cfg)
    model = build_residual_diffusion_stereo(cfg)
    set_training_stage(model, cfg)
    opt = build_optimizer(cfg, model)

    batch = next(iter(train_loader))
    model.train()
    out = model(batch)
    # Get a loss to build opt state
    loss_fn = build_resdis_loss(cfg)
    lo = loss_fn(out, batch)
    lo["total_loss"].backward()
    opt.step()

    # Sample baseline weight before save
    w_before = next(iter(model.baseline.parameters())).clone()

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "test.pt")
        save_checkpoint(
            path, model.baseline,
            optimizer=opt, epoch=5, global_step=100,
            metrics={"base_epe_filtered": 2.5},
            checkpoint_type="baseline",
        )
        check(os.path.exists(path), "saved")

        # Corrupt
        for p in model.baseline.parameters():
            p.data.add_(torch.randn_like(p) * 100)

        # Load
        ckpt = load_checkpoint(path, model=model.baseline, optimizer=opt)
        w_after = next(iter(model.baseline.parameters()))
        diff = (w_before - w_after).abs().max().item()
        check(diff < 1e-5,
              f"weights restored (diff={diff:.2e})")
        check(ckpt["epoch"] == 5, "epoch = 5")
        check(ckpt["metrics"]["base_epe_filtered"] == 2.5, "metrics ok")


def test_joint_load_prefers_full_refiner_state():
    print("\n--- Test 9: joint load prefers full refiner_state_dict ---")

    class TinyModule(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([float(value)]))

    class TinyRefiner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.context = TinyModule(0.0)
            self.denoiser = TinyModule(0.0)

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.baseline = TinyModule(0.0)
            self.refiner = TinyRefiner()

    model = TinyModel()
    cfg = SimpleNamespace(train={"load_resdis_path": None})

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "diffusion.pt")
        cfg.train["load_resdis_path"] = path
        torch.save({
            "checkpoint_type": "diffusion_refiner",
            "epoch": 3,
            "global_step": 7,
            "baseline_model_state_dict": {
                "weight": torch.tensor([1.0]),
            },
            "denoiser_state_dict": {
                "weight": torch.tensor([2.0]),
            },
            "refiner_state_dict": {
                "context.weight": torch.tensor([3.0]),
                "denoiser.weight": torch.tensor([4.0]),
            },
            "metrics": {"infer_final_epe_filtered": 0.5},
        }, path)

        _load_weights_for_stage(model, cfg, "joint")

    check(torch.allclose(model.baseline.weight, torch.tensor([1.0])),
          "baseline restored")
    check(torch.allclose(model.refiner.context.weight, torch.tensor([3.0])),
          "full refiner context restored")
    check(torch.allclose(model.refiner.denoiser.weight, torch.tensor([4.0])),
          "full refiner denoiser value overrides denoiser fallback")


# ═══════════════════════════════════════════════════════
# Runner
# ═══════════════════════════════════════════════════════

def main():
    print("=" * 55)
    print("Training Pipeline — Unit Tests")
    print("=" * 55)

    test_configs_load()
    test_build_components()
    test_train_one_epoch_dryrun()
    test_validate_one_epoch_dryrun()
    test_stage_baseline_dryrun()
    test_stage_diffusion_frozen_dryrun()
    test_stage_joint_dryrun()
    test_checkpoint_save_load()
    test_joint_load_prefers_full_refiner_state()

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
