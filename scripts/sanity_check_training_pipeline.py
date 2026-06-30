"""Pre-training pipeline sanity check — run before launching full training.

Verifies: config, dataloader, model forward+backward, loss, optimizer step,
gradient states per stage, I/O paths.

Usage:
    python scripts/sanity_check_training_pipeline.py --config config/baseline.yaml
    python scripts/sanity_check_training_pipeline.py --config config/diffusion_refiner.yaml
    python scripts/sanity_check_training_pipeline.py --config config/joint.yaml
"""

import sys
import os
import tempfile

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch
from torch.cuda.amp import GradScaler

from utils.config import build_config, save_config
from data.build_dataloader import build_dataloaders
from model.build_model import build_residual_diffusion_stereo
from model.residual_diffusion_stereo import count_parameters
from loss.resdis_loss import build_resdis_loss
from training.optim import (
    build_optimizer,
    build_scheduler,
    set_training_stage,
)
from training.utils import (
    set_random_seed,
    get_device,
    move_batch_to_device,
    flatten_metrics_dict,
    tensor_to_float,
)


# ════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════

def _params_info(module):
    t, tr = count_parameters(module)
    return f"total={t:,}  trainable={tr:,}"


def _gpu_memory():
    if torch.cuda.is_available():
        alloc = torch.cuda.max_memory_allocated() / 1024**3
        reserv = torch.cuda.max_memory_reserved() / 1024**3
        return f"alloc={alloc:.2f} GB  reserved={reserv:.2f} GB"
    return "N/A (cpu)"


# ════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Pre-training pipeline sanity check.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="auto",
                        choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(_project_root, config_path)

    cfg = build_config(config_path)
    stage = cfg.train.stage

    if args.device == "auto":
        device = get_device()
    else:
        device = torch.device(args.device)

    set_random_seed(cfg.experiment.get("seed", 42))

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

    print("=" * 55)
    print(f"Training Pipeline Sanity Check — stage={stage}")
    print("=" * 55)
    print(f"Config:  {config_path}")
    print(f"Device:  {device}")
    print(f"Stage:   {stage}")

    # ══════════════════════════════════════════════════════
    # 1. Data
    # ══════════════════════════════════════════════════════
    print(f"\n[1] Data ...")
    try:
        train_loader, val_loader = build_dataloaders(cfg)
        check(len(train_loader) > 0,
              f"train_loader: {len(train_loader)} batches")
        check(val_loader is not None and len(val_loader) > 0,
              f"val_loader: {len(val_loader) if val_loader else 0} batches")
    except Exception as e:
        check(False, f"dataloader failed: {e}")
        train_loader, val_loader = None, None

    # ══════════════════════════════════════════════════════
    # 2. Model
    # ══════════════════════════════════════════════════════
    print(f"\n[2] Model ...")
    try:
        model = build_residual_diffusion_stereo(cfg)
        model.to(device)
        total, trainable = count_parameters(model)
        print(f"  Model:       {_params_info(model)}")
        check(total > 1_000_000, f"total params > 1M ({total:,})")
        check(trainable > 0, f"has trainable params ({trainable:,})")
    except Exception as e:
        check(False, f"model build failed: {e}")
        model = None

    # ══════════════════════════════════════════════════════
    # 3. Stage setup
    # ══════════════════════════════════════════════════════
    print(f"\n[3] Stage setup ({stage}) ...")
    try:
        set_training_stage(model, cfg)

        if stage == "baseline":
            bs_ok = all(p.requires_grad for p in model.baseline.parameters())
            rf_ok = all(not p.requires_grad for p in model.refiner.parameters())
            check(bs_ok, "baseline trainable")
            check(rf_ok, "refiner frozen")

        elif stage == "diffusion_frozen":
            bs_ok = all(not p.requires_grad for p in model.baseline.parameters())
            rf_ok = all(p.requires_grad for p in model.refiner.parameters())
            check(bs_ok, "baseline frozen")
            check(rf_ok, "refiner trainable")

        elif stage == "joint":
            feat_ok = all(not p.requires_grad
                          for p in model.baseline.feature_extractor.parameters())
            hg_ok = all(p.requires_grad
                        for p in model.baseline.cost_aggregation.parameters())
            check(feat_ok, "feature_extractor frozen")
            check(hg_ok, "hourglass trainable")
    except Exception as e:
        check(False, f"stage setup failed: {e}")

    # ══════════════════════════════════════════════════════
    # 4. Loss
    # ══════════════════════════════════════════════════════
    print(f"\n[4] Loss ...")
    try:
        loss_fn = build_resdis_loss(cfg)
        check(loss_fn is not None, "loss_fn built")
    except Exception as e:
        check(False, f"loss build failed: {e}")
        loss_fn = None

    # ══════════════════════════════════════════════════════
    # 5. Optimizer / Scheduler
    # ══════════════════════════════════════════════════════
    print(f"\n[5] Optimizer / Scheduler ...")
    try:
        opt = build_optimizer(cfg, model)
        check(len(opt.param_groups) > 0, f"optimizer: {len(opt.param_groups)} groups")
        for g in opt.param_groups:
            n = sum(p.numel() for p in g["params"])
            print(f"    {g['name']:30s} lr={g['lr']:.2e}  params={n:>10,}")

        accum = max(1, cfg.train.get("grad_accum_steps", 1))
        steps = max(1, len(train_loader) // accum) if train_loader else 1
        sched_info = build_scheduler(cfg, opt, steps)
        check(sched_info is not None, "scheduler built")
    except Exception as e:
        check(False, f"optimizer/scheduler failed: {e}")
        opt, sched_info = None, None

    # ══════════════════════════════════════════════════════
    # 6. Train batch: forward + backward + step
    # ══════════════════════════════════════════════════════
    print(f"\n[6] Train batch (forward + backward + step) ...")
    if model and loss_fn and opt and train_loader:
        try:
            model.train()
            batch = next(iter(train_loader))
            batch = move_batch_to_device(batch, device)

            amp_enabled = cfg.train.get("amp", False) and device.type == "cuda"
            scaler = GradScaler(enabled=amp_enabled)

            if amp_enabled:
                with torch.cuda.amp.autocast():
                    out = model(batch)
                    loss_out = loss_fn(out, batch)
                scaler.scale(loss_out["total_loss"]).backward()
            else:
                out = model(batch)
                loss_out = loss_fn(out, batch)
                loss_out["total_loss"].backward()

            # Check grads BEFORE optimizer step / zero_grad
            loss_val = loss_out["total_loss"].item()
            check(torch.isfinite(torch.tensor(loss_val)).item(),
                  f"train loss finite ({loss_val:.4f})")

            if stage == "baseline":
                bs_grad = any(p.grad is not None
                              for p in model.baseline.parameters())
                rf_grad = any(p.grad is not None
                              for p in model.refiner.parameters())
                check(bs_grad, "baseline has grad")
                check(not rf_grad, "refiner has NO grad")

            elif stage == "diffusion_frozen":
                bs_grad = any(p.grad is not None
                              for p in model.baseline.parameters())
                rf_grad = any(p.grad is not None
                              for p in model.refiner.denoiser.parameters())
                check(not bs_grad, "baseline has NO grad")
                check(rf_grad, "refiner denoiser has grad")

            elif stage == "joint":
                hg_grad = any(p.grad is not None
                              for p in model.baseline.cost_aggregation.parameters())
                rf_grad = any(p.grad is not None
                              for p in model.refiner.denoiser.parameters())
                check(hg_grad, "hourglass has grad")
                check(rf_grad, "refiner denoiser has grad")

            # Apply step + zero_grad after grad checks
            if amp_enabled:
                scaler.unscale_(opt)
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            opt.zero_grad()

            # Print metrics
            print(f"  train_loss = {loss_val:.4f}")
            flat = flatten_metrics_dict(loss_out)
            for k in ("base_epe_filtered", "teacher_forced_final_epe_filtered",
                       "diff_loss", "diff_clip_ratio"):
                if k in flat:
                    print(f"  {k} = {flat[k]}")

        except Exception as e:
            check(False, f"train step failed: {e}")

    # ══════════════════════════════════════════════════════
    # 7. Val batch: forward only
    # ══════════════════════════════════════════════════════
    print(f"\n[7] Val batch (forward only) ...")
    if model and loss_fn and val_loader:
        try:
            model.eval()
            with torch.no_grad():
                batch_v = next(iter(val_loader))
                batch_v = move_batch_to_device(batch_v, device)
                out_v = model(batch_v)
                loss_out_v = loss_fn(out_v, batch_v)

            loss_val_v = loss_out_v["total_loss"].item()
            check(torch.isfinite(torch.tensor(loss_val_v)).item(),
                  f"val loss finite ({loss_val_v:.4f})")
            print(f"  val_loss = {loss_val_v:.4f}")
            flat_v = flatten_metrics_dict(loss_out_v)
            for k in ("base_epe_filtered", "teacher_forced_final_epe_filtered"):
                if k in flat_v:
                    print(f"  {k} = {flat_v[k]}")

        except Exception as e:
            check(False, f"val step failed: {e}")

    # ══════════════════════════════════════════════════════
    # 8. I/O paths
    # ══════════════════════════════════════════════════════
    print(f"\n[8] I/O paths ...")
    exp = cfg.experiment
    out_root = os.path.join(_project_root, exp.get("output_dir", "outputs"),
                            exp.name)
    ckpt_dir = os.path.join(out_root, exp.get("checkpoint_dir", "checkpoints"))
    log_dir = os.path.join(out_root, exp.get("log_dir", "logs"))

    for label, d in [("checkpoint_dir", ckpt_dir), ("log_dir", log_dir)]:
        try:
            os.makedirs(d, exist_ok=True)
            check(os.access(d, os.W_OK),
                  f"{label} writable: {d}")
        except Exception as e:
            check(False, f"{label} not writable: {e}")

    # Test actual checkpoint write
    try:
        with tempfile.TemporaryDirectory() as tmp:
            test_path = os.path.join(tmp, "test_write.pt")
            torch.save({"test": 1}, test_path)
            check(os.path.exists(test_path), "checkpoint write verified")
    except Exception as e:
        check(False, f"checkpoint write failed: {e}")

    # ══════════════════════════════════════════════════════
    # 9. GPU memory
    # ══════════════════════════════════════════════════════
    print(f"\n[9] Resources ...")
    print(f"  Device:    {device}")
    print(f"  GPU mem:   {_gpu_memory()}")
    if device.type == "cuda":
        print(f"  CUDA device: {torch.cuda.get_device_name(0)}")
        check(True, "CUDA available")

    # ══════════════════════════════════════════════════════
    # Summary
    # ══════════════════════════════════════════════════════
    total_checks = passed + failed
    print(f"\n{'=' * 55}")
    print(f"Results: {passed}/{total_checks} passed")
    if failed:
        print(f"         {failed} FAILED")
        print(f"\n  Fix the failures above before launching training.")
    else:
        print("Pipeline sanity check passed — ready for training.")
    print("=" * 55)


if __name__ == "__main__":
    main()
