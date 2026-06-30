"""Single-epoch training function for ResDiS.

    from training.train_epoch import train_one_epoch

    metrics = train_one_epoch(model, loader, loss_fn, optimizer,
                              scheduler, scaler, device, epoch, cfg)
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import time
from collections import defaultdict

import torch
from torch.cuda.amp import autocast
from tqdm import tqdm

from training.utils import (
    move_batch_to_device,
    check_finite_loss,
    compute_grad_norm,
    clip_gradients,
    flatten_metrics_dict,
    tensor_to_float,
)


def train_one_epoch(model, train_loader, loss_fn, optimizer,
                    scheduler, scaler, device, epoch, cfg,
                    global_step=0, max_batches=None):
    """Run one training epoch.

    Args:
        model:          ResidualDiffusionStereo.
        train_loader:   DataLoader.
        loss_fn:        ResDiSLoss.
        optimizer:      torch Optimizer.
        scheduler:      dict from build_scheduler, or None.
        scaler:         GradScaler (or None if AMP disabled).
        device:         torch.device.
        epoch:          int, current epoch (1-indexed).
        cfg:            ConfigDict.

    Returns:
        dict of averaged training metrics (flat, all values float).
    """
    stage = cfg.train.stage
    amp_enabled = cfg.train.get("amp", False) and device.type == "cuda"
    grad_clip = cfg.train.get("grad_clip", 0.0)
    accum_steps = max(1, cfg.train.get("grad_accum_steps", 1))
    log_interval = cfg.train.get("log_interval", 20)
    warmup_info = scheduler.get("warmup_steps", 0) if scheduler else 0

    model.train()

    # Accumulators
    total_loss_sum = 0.0
    grad_norm_sum = 0.0
    n_steps = 0
    n_batches = 0
    n_accum = 0  # within current accumulation window
    metrics_sums = defaultdict(float)
    data_time = 0.0
    t0 = time.time()

    pbar = tqdm(train_loader, desc=f"Train epoch {epoch:4d}", unit="batch",
                leave=False)
    for step, batch in enumerate(pbar):
        if max_batches is not None and max_batches > 0 and step >= max_batches:
            break
        data_time += time.time() - t0

        batch = move_batch_to_device(batch, device)

        # ── Forward ───────────────────────────────────────
        if amp_enabled:
            with autocast():
                outputs = model(batch)
                loss_out = loss_fn(outputs, batch)
                loss = loss_out["total_loss"] / accum_steps
        else:
            outputs = model(batch)
            loss_out = loss_fn(outputs, batch)
            loss = loss_out["total_loss"] / accum_steps

        # ── NaN guard ─────────────────────────────────────
        if not torch.isfinite(loss):
            _dump_nan_context(stage, loss_out, step)
            check_finite_loss(loss, f"epoch={epoch} step={step}")
            raise RuntimeError("Loss is NaN/Inf")

        # ── Backward ──────────────────────────────────────
        if amp_enabled:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        n_accum += 1
        n_batches += 1
        # Track original (unscaled) per-batch loss for logging
        total_loss_sum += loss_out["total_loss"].item()

        # Accumulate per-batch metrics (numeric only)
        flat = flatten_metrics_dict(loss_out)
        for k, v in flat.items():
            if isinstance(v, (int, float)):
                metrics_sums[k] += v

        # ── Optimizer step (after grad_accum_steps) ───────
        if n_accum >= accum_steps:
            # Unscale FIRST (AMP: convert FP16 scaled grads → FP32 real grads)
            if amp_enabled:
                scaler.unscale_(optimizer)

            # Compute grad norm AFTER unscale, BEFORE clip
            grad_norm_sum += compute_grad_norm(model)

            # Clip
            if grad_clip > 0:
                clip_gradients(model, grad_clip)

            # Step
            if amp_enabled:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            optimizer.zero_grad()

            # Scheduler: per-step warmup + cosine (use global step counter)
            _step_scheduler(scheduler, global_step, warmup_info)

            n_steps += 1
            global_step += 1
            n_accum = 0

        # ── Log ───────────────────────────────────────────
        lr = optimizer.param_groups[0]["lr"]
        pbar.set_postfix(loss=f"{loss_out['total_loss'].item():.4f}",
                         lr=f"{lr:.2e}")

        t0 = time.time()

    # ── Drain remaining accumulated gradients ─────────────
    if n_accum > 0:
        if amp_enabled:
            scaler.unscale_(optimizer)
        grad_norm_sum += compute_grad_norm(model)
        if grad_clip > 0:
            clip_gradients(model, grad_clip)
        if amp_enabled:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad()
        _step_scheduler(scheduler, global_step, warmup_info)
        n_steps += 1
        global_step += 1

    # ── Average metrics ───────────────────────────────────
    # Per-batch metrics (loss, EPE, badK, etc.) averaged over batches
    n_batches_eff = max(1, n_batches)
    avg_metrics = {
        "train_loss":       total_loss_sum / n_batches_eff,
    }
    for k, v in metrics_sums.items():
        avg_metrics[k] = v / n_batches_eff

    # Per-optimizer-step metrics (grad norm) averaged over steps
    n_steps_eff = max(1, n_steps)
    avg_metrics["train_grad_norm"] = grad_norm_sum / n_steps_eff

    # Flatten any remaining nested values
    avg_metrics = {k: tensor_to_float(v) for k, v in avg_metrics.items()}

    avg_metrics["global_step"] = global_step
    print(f"  epoch {epoch:4d}  train_loss={avg_metrics['train_loss']:.4f}  "
          f"grad_norm={avg_metrics['train_grad_norm']:.4f}  "
          f"steps={n_steps}  global_step={global_step}  data_time={data_time:.1f}s")

    return avg_metrics


# ════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════

def _step_scheduler(scheduler, global_step, warmup_steps):
    """Apply per-step scheduler logic: warmup ramp + cosine decay."""
    if scheduler is None:
        return

    sched = scheduler.get("scheduler")
    if sched is None:
        return

    # Warmup: linear ramp from 0 to base_lr
    ws = warmup_steps
    if ws > 0 and global_step < ws:
        base_lrs = scheduler.get("base_lrs")
        if base_lrs:
            for i, param_group in enumerate(sched.optimizer.param_groups):
                # Each group may have a different base LR
                blr = base_lrs[min(i, len(base_lrs) - 1)]
                scale = (global_step + 1) / ws
                param_group["lr"] = blr * scale
        return

    # After warmup: step the cosine scheduler
    sched.step()


def _dump_nan_context(stage, loss_out, step):
    """Print diagnostic info when loss becomes NaN."""
    print(f"\n[NAN GUARD] stage={stage} step={step}")
    for key in ("total_loss", "loss_base", "loss_diff", "loss_final",
                "base_epe_filtered", "teacher_forced_final_epe_filtered",
                "infer_final_epe_filtered",
                "diff_loss", "diff_clip_ratio", "diff_abs_residual_mean"):
        val = loss_out.get(key)
        if val is not None:
            print(f"  {key}: {tensor_to_float(val)}")


# ════════════════════════════════════════════════════════════
# Self-test (minimal — uses dummy model + data)
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from utils.config import build_config
    from data.build_dataloader import build_dataloaders
    from model.build_model import build_residual_diffusion_stereo
    from loss.resdis_loss import build_resdis_loss
    from training.optim import build_optimizer, build_scheduler, set_training_stage
    from training.utils import set_random_seed, get_device

    print("=" * 55)
    print("train_one_epoch — Self Test")
    print("=" * 55)

    passed = 0
    failed = 0

    def check(cond, msg):
        global passed, failed
        if cond:
            passed += 1
            print(f"  [PASS] {msg}")
        else:
            failed += 1
            print(f"  [FAIL] {msg}")

    set_random_seed(42)
    device = get_device()

    cfg_path = os.path.join(_project_root, "config", "baseline.yaml")
    cfg = build_config(cfg_path)

    # Use demo split file
    cfg.dataset.split_file = os.path.join(
        _project_root, "splits", "main_train_val_scene_temporal_gap64.json")
    cfg.dataset.manifest_file = os.path.join(
        _project_root, "metadata", "clean_manifest.csv")
    cfg.dataset.crop_height = 256
    cfg.dataset.crop_width = 512

    # Override for speed
    cfg.train.epochs = 1
    cfg.train.stage = "baseline"
    cfg.train.log_interval = 50
    cfg.dataloader.train_batch_size = 1
    cfg.dataloader.val_batch_size = 1
    cfg.dataloader.num_workers = 0

    print(f"\n[1] Build model + dataloader + loss ...")
    model = build_residual_diffusion_stereo(cfg)
    model.to(device)
    train_loader, _ = build_dataloaders(cfg)
    loss_fn = build_resdis_loss(cfg)

    set_training_stage(model, cfg)
    opt = build_optimizer(cfg, model)
    steps_per_epoch = len(train_loader)
    sched_info = build_scheduler(cfg, opt, steps_per_epoch)
    scaler = torch.cuda.amp.GradScaler(enabled=False)  # CPU test

    print(f"\n[2] Run 1 epoch baseline ...")
    metrics = train_one_epoch(
        model, train_loader, loss_fn, opt, sched_info, scaler,
        device, epoch=1, cfg=cfg,
    )

    check("train_loss" in metrics, "train_loss present")
    check(metrics["train_loss"] > 0, f"train_loss > 0 ({metrics['train_loss']:.4f})")
    check("train_grad_norm" in metrics, "train_grad_norm present")
    check(isinstance(metrics["train_loss"], float), "metrics are floats")

    # ── Test diffusion_frozen ─────────────────────────────
    print(f"\n[3] Diffusion_frozen test — skip if too slow")
    # Just verify set_training_stage + optimizer works for this stage
    cfg.train.stage = "diffusion_frozen"
    set_training_stage(model, cfg)
    opt2 = build_optimizer(cfg, model)
    check(len(opt2.param_groups) >= 1, "diffusion_frozen optimizer built")

    # Run 1 batch to verify no crash
    batch = next(iter(train_loader))
    batch = move_batch_to_device(batch, device)
    model.train()
    out = model(batch)
    lo = loss_fn(out, batch)
    lo["total_loss"].backward()
    check(torch.isfinite(lo["total_loss"]).item(), "diffusion_frozen: loss finite")

    total = passed + failed
    print(f"\n{'=' * 55}")
    print(f"Results: {passed}/{total} passed")
    if failed:
        print(f"         {failed} FAILED")
    else:
        print("train_one_epoch: All tests passed.")
    print("=" * 55)
