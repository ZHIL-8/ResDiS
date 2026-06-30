"""Baseline training entry point (config-driven, server-ready).

Usage:
    python scripts/train_baseline.py
    python scripts/train_baseline.py --config config/baseline_hourglass.yaml
    python scripts/train_baseline.py --train.epochs 100 --train.batch_size 4
    python scripts/train_baseline.py --resume outputs/my_run/checkpoints/baseline_last.pt
    python scripts/train_baseline.py --weights_only outputs/my_run/checkpoints/baseline_best.pt
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from utils.config import build_config, save_config
from utils.checkpoint import CheckpointManager, load_model_weights_only
from utils.baseline_checkpoint import (
    save_baseline_checkpoint,
    load_baseline_checkpoint,
)
from data.build_dataloader import build_dataloaders
from model.build_model import build_stereo_baseline
from loss import build_disparity_loss, DisparityLossOutput


# ═══════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════

def build_optimizer(model, cfg):
    lr = cfg.train.learning_rate
    wd = cfg.train.get("weight_decay", 0.0)
    opt_name = cfg.train.get("optimizer", "adam").lower()
    if opt_name == "adam":
        return optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    elif opt_name == "adamw":
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    elif opt_name == "sgd":
        return optim.SGD(model.parameters(), lr=lr, weight_decay=wd, momentum=0.9)
    raise ValueError(f"Unknown optimizer: {opt_name}")


def build_scheduler(optimizer, cfg):
    sched = cfg.train.get("scheduler", "plateau").lower()
    if sched == "none":
        return None
    if sched == "plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min',
            factor=cfg.train.get("scheduler_factor", 0.5),
            patience=cfg.train.get("scheduler_patience", 10),
            min_lr=cfg.train.get("scheduler_min_lr", 1e-6),
        )
    if sched == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.train.epochs,
        )
    raise ValueError(f"Unknown scheduler: {sched}")


def validate(model, val_loader, loss_fn, device):
    """Run one validation pass.  Returns (avg DisparityLossOutput-like dict)."""
    model.eval()
    total_loss = 0.0
    total_epe_f = 0.0
    total_epe_s = 0.0
    total_loss_f = 0.0
    total_loss_s = 0.0
    total_vf = 0.0
    total_vs = 0.0
    count = 0

    with torch.no_grad():
        for batch in val_loader:
            left = batch["left_rgb"].to(device)
            right = batch["right_nir"].to(device)
            df = batch["disp_filtered"].to(device)
            vf = batch["valid_filtered"].to(device)
            ds = batch["disp_single"].to(device)
            vs = batch["valid_single"].to(device)

            out = model(left, right)
            loss_out = loss_fn(out["disp_pred"], df, vf, ds, vs)

            total_loss += loss_out.total_loss.item()
            total_loss_f += loss_out.loss_filtered.item()
            total_loss_s += loss_out.loss_single.item()
            total_epe_f += loss_out.epe_filtered
            total_epe_s += loss_out.epe_single
            total_vf += loss_out.valid_ratio_f
            total_vs += loss_out.valid_ratio_s
            count += 1

    if count == 0:
        return DisparityLossOutput(
            total_loss=torch.tensor(float("inf")),
            loss_filtered=torch.tensor(float("inf")),
            loss_single=torch.tensor(float("inf")),
            epe_filtered=float("inf"), epe_single=float("inf"),
            valid_ratio_f=0.0, valid_ratio_s=0.0,
        )

    return DisparityLossOutput(
        total_loss=torch.tensor(total_loss / count),
        loss_filtered=torch.tensor(total_loss_f / count),
        loss_single=torch.tensor(total_loss_s / count),
        epe_filtered=total_epe_f / count,
        epe_single=total_epe_s / count,
        valid_ratio_f=total_vf / count,
        valid_ratio_s=total_vs / count,
    )


def print_core_config(cfg):
    g = cfg.geometry; d = cfg.dataset; a = cfg.aggregation
    t = cfg.train; l = cfg.loss
    print(f"  experiment:        {cfg.experiment.name}")
    print(f"  max_disp:          {g.max_disp}")
    print(f"  feature_scale:     {g.feature_scale}")
    print(f"  batch_size:        {t.batch_size}")
    print(f"  crop:              {d.crop_height}x{d.crop_width}")
    print(f"  lr:                {t.learning_rate}")
    print(f"  lambda_single:     {l.lambda_single}")
    print(f"  aggregation:       {a.type}, C={a.base_channels}, norm={a.norm_type}")
    print(f"  amp:               {t.get('amp', False)}")
    print(f"  grad_clip:         {t.get('grad_clip', 0)}")
    print(f"  epochs:            {t.epochs}")


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    # ── Parse CLI ───────────────────────────────────────────
    config_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    resume_path = None
    weights_only_path = None
    output_dir_override = None
    cli_args = []

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--config" and i + 1 < len(args):
            config_path = args[i + 1]; i += 2
        elif args[i] == "--resume" and i + 1 < len(args):
            resume_path = args[i + 1]; i += 2
        elif args[i] == "--weights_only" and i + 1 < len(args):
            weights_only_path = args[i + 1]; i += 2
        elif args[i] == "--output_dir" and i + 1 < len(args):
            output_dir_override = args[i + 1]; i += 2
        else:
            cli_args.append(args[i]); i += 1

    if not os.path.isabs(config_path):
        config_path = os.path.join(_project_root, config_path)

    # ── Build config ─────────────────────────────────────────
    cfg = build_config(config_path, cli_args=cli_args or None)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp_enabled = cfg.train.get("amp", False) and device.type == "cuda"

    # ── Output dir ───────────────────────────────────────────
    if output_dir_override:
        out_root = output_dir_override
    else:
        out_root = os.path.join(_project_root, cfg.experiment.output_dir,
                                cfg.experiment.name)
    ckpt_dir = os.path.join(out_root, cfg.experiment.get("checkpoint_dir", "checkpoints"))

    print("=" * 55)
    print("Train Baseline")
    print("=" * 55)
    print(f"Device: {device}")
    print_core_config(cfg)

    # ── Data ─────────────────────────────────────────────────
    print("\n[1] Building dataloaders ...")
    train_loader, val_loader = build_dataloaders(cfg)
    print(f"  Train batches: {len(train_loader)}")
    if val_loader is not None:
        print(f"  Val batches:   {len(val_loader)}")

    # ── Model ────────────────────────────────────────────────
    print("\n[2] Building model ...")
    model = build_stereo_baseline(cfg)
    model.to(device)

    # ── Optimizer, Scheduler, Loss, Scaler ───────────────────
    loss_fn = build_disparity_loss(cfg)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    scaler = GradScaler(enabled=amp_enabled)

    # ── CheckpointManager ────────────────────────────────────
    ckpt_mgr = CheckpointManager(
        ckpt_dir, cfg,
        checkpoint_prefix="baseline",
        monitor_metrics={"filtered": "epe_filtered",
                         "single": "epe_single"},
        mode="min",
        save_last=True,
        save_best=True,
        max_keep=cfg.train.get("max_keep", None),
    )
    ckpt_mgr.save_config_snapshot()
    save_config(cfg, os.path.join(out_root, "config_used.yaml"))

    # ── Resume / Weights-only ────────────────────────────────
    start_epoch = 1
    global_step = 0

    if weights_only_path is not None:
        print(f"\n[3] Loading weights only from: {weights_only_path}")
        ckpt = load_model_weights_only(weights_only_path, model, map_location="cpu")
        loaded_epoch = ckpt.get("epoch", "?")
        loaded_metrics = ckpt.get("metrics", {})
        print(f"  Loaded epoch {loaded_epoch}, "
              f"epe_filtered={loaded_metrics.get('epe_filtered', 'N/A')}")
        # Continue training from scratch with loaded weights,
        # best tracking starts fresh.
    elif resume_path is not None:
        print(f"\n[3] Resuming from: {resume_path}")
        ckpt = load_baseline_checkpoint(
            resume_path, model, optimizer, scheduler, scaler,
            map_location="cpu",
        )
        start_epoch = ckpt.get("epoch", 0) + 1
        global_step = ckpt.get("global_step", 0)
        metrics = ckpt.get("metrics", {})
        print(f"  Resumed: epoch={start_epoch}, global_step={global_step}")
        print(f"  Restored metrics: epe_f={metrics.get('epe_filtered','?'):.2f}, "
              f"epe_s={metrics.get('epe_single','?'):.2f}")
    else:
        print(f"\n[3] Training from scratch.")

    # ── Training loop ────────────────────────────────────────
    epochs = cfg.train.epochs
    log_every = cfg.train.get("log_interval", 50)
    val_every = cfg.train.get("val_interval", 1)
    save_every = cfg.train.get("save_interval", 10)
    grad_clip = cfg.train.get("grad_clip", 0)

    print(f"\n[4] Training {epochs} epochs (from epoch {start_epoch}) ...")
    print(f"  ckpt_dir={ckpt_dir}")
    print(f"  log_every={log_every}, val_every={val_every}, "
          f"save_every={save_every}")

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_epe_f = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}",
                    unit="batch", leave=False)
        for batch in pbar:
            left = batch["left_rgb"].to(device)
            right = batch["right_nir"].to(device)
            df = batch["disp_filtered"].to(device)
            vf = batch["valid_filtered"].to(device)
            ds = batch["disp_single"].to(device)
            vs = batch["valid_single"].to(device)

            optimizer.zero_grad()

            if amp_enabled:
                with autocast():
                    out = model(left, right)
                    loss_out = loss_fn(out["disp_pred"], df, vf, ds, vs)
                scaler.scale(loss_out.total_loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                out = model(left, right)
                loss_out = loss_fn(out["disp_pred"], df, vf, ds, vs)
                loss_out.total_loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            global_step += 1
            epoch_loss += loss_out.total_loss.item()
            epoch_epe_f += loss_out.epe_filtered
            n_batches += 1

            pbar.set_postfix(
                loss=f"{loss_out.total_loss.item():.3f}",
                epe_f=f"{loss_out.epe_filtered:.1f}",
            )

            if global_step % log_every == 1:
                lr_now = optimizer.param_groups[0]["lr"]
                tqdm.write(
                    f"  step {global_step:6d}  "
                    f"loss={loss_out.total_loss.item():.4f}  "
                    f"epe_f={loss_out.epe_filtered:.2f}px  "
                    f"epe_s={loss_out.epe_single:.2f}px  "
                    f"lr={lr_now:.2e}"
                )

        # ── End of epoch ─────────────────────────────────────
        avg_loss = epoch_loss / max(n_batches, 1)
        avg_epe_f = epoch_epe_f / max(n_batches, 1)

        # Validation + checkpoint
        val_str = ""
        if val_loader is not None and epoch % val_every == 0:
            val_loss_out = validate(model, val_loader, loss_fn, device)
            val_str = (f"  val_loss={val_loss_out.total_loss.item():.4f}  "
                       f"val_epe_f={val_loss_out.epe_filtered:.2f}px  "
                       f"val_epe_s={val_loss_out.epe_single:.2f}px")

            if scheduler is not None:
                if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_loss_out.epe_filtered)
                else:
                    scheduler.step()

            # Save checkpoints (last + bests if improved)
            save_baseline_checkpoint(
                ckpt_mgr, model,
                optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                epoch=epoch, global_step=global_step,
                loss_out=val_loss_out,
            )
            best = ckpt_mgr.best_metrics
            val_str += (f"  best_epe_f={best.get('best_epe_filtered','?'):.2f}")

        # Periodic last-only save (no val interval)
        if epoch % save_every == 0 and (val_loader is None or epoch % val_every != 0):
            ckpt_mgr.save_last(
                model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                epoch=epoch, global_step=global_step,
                metrics={"epe_filtered": avg_epe_f},
            )

        print(f"Epoch {epoch:4d}/{epochs}  "
              f"train_loss={avg_loss:.4f}  train_epe_f={avg_epe_f:.2f}px"
              f"{val_str}")

    # ── Final save ───────────────────────────────────────────
    ckpt_mgr.save_last(
        model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
        epoch=epochs, global_step=global_step,
        metrics={"epe_filtered": avg_epe_f},
    )

    best = ckpt_mgr.best_metrics
    print(f"\n{'=' * 55}")
    print("Training complete.")
    print(f"  Best EPE filtered: {best.get('best_epe_filtered', 'N/A')}")
    print(f"  Best EPE single:   {best.get('best_epe_single', 'N/A')}")
    print(f"  Checkpoints: {ckpt_dir}/")
    print("=" * 55)


if __name__ == '__main__':
    main()
