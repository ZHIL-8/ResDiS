"""ResidualDiffusionStereo (ResDiS) unified training script.

Supports three training stages:
    baseline           — train StereoBaseline only
    diffusion_frozen   — frozen baseline + train denoiser
    joint              — fine-tune baseline + refiner jointly

Usage:
    python training/train_resdis.py --config config/baseline.yaml
    python training/train_resdis.py --config config/diffusion_refiner.yaml
    python training/train_resdis.py --config config/joint.yaml
    python training/train_resdis.py --resume outputs/.../baseline_last.pt
    python training/train_resdis.py --debug --max_train_batches 5
"""

import sys
import os
import json
import time
import shutil
from datetime import datetime
from collections import defaultdict

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch
from torch.utils.data import DataLoader, Subset
from torch.cuda.amp import GradScaler

from utils.config import build_config, save_config
from utils.checkpoint import (
    save_checkpoint,
    load_checkpoint,
    load_model_weights_only,
)
from data.build_dataloader import build_dataloaders
from model.build_model import build_residual_diffusion_stereo
from model.residual_diffusion_stereo import (
    ResidualDiffusionStereo,
    count_parameters,
    summarize_trainable_modules,
)
from loss.resdis_loss import build_resdis_loss, flatten_loss_dict
from training.utils import (
    set_random_seed,
    get_device,
    move_batch_to_device,
    tensor_to_float,
)
from training.optim import (
    build_optimizer,
    build_scheduler,
    set_training_stage,
)
from training.train_epoch import train_one_epoch
from training.val_epoch import validate_one_epoch
from training.visualization import (
    save_epoch_visualization,
    plot_loss_curves_after_epoch,
    plot_loss_curves,
)


# ════════════════════════════════════════════════════════════
# Stage configuration
# ════════════════════════════════════════════════════════════

STAGE_CKPT_PREFIX = {
    "baseline":          "baseline",
    "diffusion_frozen":  "diffusion",
    "joint":             "joint",
}

STAGE_BEST_METRIC = {
    "baseline":          "base_epe_filtered",
    "diffusion_frozen":  "infer_final_epe_filtered",
    "joint":             None,
}

STAGE_CKPT_TYPE = {
    "baseline":          "baseline",
    "diffusion_frozen":  "diffusion_refiner",
    "joint":             "joint",
}


# ════════════════════════════════════════════════════════════
# Stage-specific weight loading
# ════════════════════════════════════════════════════════════

def _resolve_path(path):
    """Resolve a config path relative to project root."""
    if path is None:
        return None
    if os.path.isabs(path):
        return path
    return os.path.join(_project_root, path)


def _load_weights_for_stage(model, cfg, stage):
    """Load pretrained weights based on training stage.

    baseline:
        No weights loaded (train from scratch).

    diffusion_frozen:
        Must load cfg.train.load_baseline_path into model.baseline.
        Refiner starts from random init.

    joint:
        Must load cfg.train.load_resdis_path into full model.
        Both baseline and refiner weights restored.
    """
    if stage == "baseline":
        path = _resolve_path(cfg.train.get("load_baseline_path"))
        if path and os.path.exists(path):
            print(f"\n[2a] Loading baseline weights: {path}")
            meta = model.baseline.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=False).get(
                    "model_state_dict", {}), strict=False)
            ckpt_epoch = torch.load(path, map_location="cpu", weights_only=False).get("epoch", "?")
            print(f"  epoch={ckpt_epoch}")
        return

    if stage == "diffusion_frozen":
        path = _resolve_path(cfg.train.get("load_baseline_path"))
        if not path:
            print("\n[ERROR] stage='diffusion_frozen' requires "
                  "train.load_baseline_path in config.")
            sys.exit(1)
        if not os.path.exists(path):
            print(f"\n[ERROR] Baseline checkpoint not found: {path}")
            print("  Train baseline first, then point load_baseline_path "
                  "to the resulting baseline_best_filtered.pt")
            sys.exit(1)

        print(f"\n[2a] Loading baseline weights: {path}")
        meta = model.load_baseline_weights(path, map_location="cpu")
        ckpt_type = meta.get("checkpoint_type", "?")
        if ckpt_type != "baseline":
            print(f"  [WARNING] checkpoint_type='{ckpt_type}' (expected "
                  f"'baseline').  Loading anyway.")
        epe_val = meta['metrics'].get('base_epe_filtered')
        if epe_val is not None:
            print(f"  epoch={meta.get('epoch', '?')},  "
                  f"base_epe_filtered={epe_val:.2f}")
        else:
            print(f"  epoch={meta.get('epoch', '?')}")
        return

    if stage == "joint":
        path = _resolve_path(cfg.train.get("load_resdis_path"))
        if not path:
            print("\n[ERROR] stage='joint' requires "
                  "train.load_resdis_path in config.")
            sys.exit(1)
        if not os.path.exists(path):
            print(f"\n[ERROR] ResDiS checkpoint not found: {path}")
            print("  Train diffusion_frozen first, then point "
                  "load_resdis_path to the resulting diffusion_best_final.pt")
            sys.exit(1)

        print(f"\n[2a] Loading ResDiS checkpoint: {path}")
        ckpt = torch.load(path, map_location="cpu")
        ckpt_type = ckpt.get("checkpoint_type", "?")

        if ckpt_type not in ("diffusion_refiner", "joint"):
            print(f"  [WARNING] checkpoint_type='{ckpt_type}' "
                  f"(expected 'diffusion_refiner' or 'joint').")

        # Restore baseline
        if "baseline_model_state_dict" in ckpt:
            model.baseline.load_state_dict(
                ckpt["baseline_model_state_dict"], strict=True)
            print(f"  baseline restored (frozen snapshot)")
        elif "model_state_dict" in ckpt:
            # Joint checkpoint — full model
            missing, unexpected = model.load_state_dict(
                ckpt["model_state_dict"], strict=False)
            if missing:
                print(f"  [WARNING] {len(missing)} missing keys")
        else:
            print(f"  [WARNING] No baseline or model weights found in ckpt. "
                  f"Available keys: {list(ckpt.keys())}")

        # Prefer the full refiner state when available.  It includes
        # denoiser plus context/refiner modules, while denoiser_state_dict is
        # kept only as a compatibility fallback for older checkpoints.
        if "refiner_state_dict" in ckpt:
            model.refiner.load_state_dict(
                ckpt["refiner_state_dict"], strict=True)
            print(f"  refiner restored")
        elif "denoiser_state_dict" in ckpt:
            model.refiner.denoiser.load_state_dict(
                ckpt["denoiser_state_dict"], strict=True)
            print(f"  denoiser restored")

        print(f"  epoch={ckpt.get('epoch', '?')},  "
              f"metrics={ckpt.get('metrics', {})}")
        return


# ════════════════════════════════════════════════════════════
# Stage-specific checkpoint saving
# ════════════════════════════════════════════════════════════

def _save_stage_checkpoint(path, model, optimizer, scheduler_info, scaler,
                           epoch, global_step, metrics, stage, cfg,
                           amp_enabled, alias_paths=None):
    """Save a checkpoint with stage-appropriate keys.

    baseline:
        model_state_dict (baseline only).

    diffusion_frozen:
        baseline_model_state_dict (frozen snapshot) +
        denoiser_state_dict + refiner_state_dict.

    joint:
        model_state_dict (full model).
    """
    ckpt_type = STAGE_CKPT_TYPE[stage]
    extra = {"config": cfg} if hasattr(cfg, 'items') else {}

    scheduler = scheduler_info.get("scheduler") if scheduler_info else None
    scheduler_state = scheduler.state_dict() if scheduler is not None else None

    if stage == "baseline":
        save_checkpoint(
            path, model.baseline,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler if amp_enabled else None,
            epoch=epoch, global_step=global_step,
            metrics=metrics,
            checkpoint_type=ckpt_type,
        )

    elif stage == "diffusion_frozen":
        ckpt = {
            "checkpoint_version": 2,
            "checkpoint_type": ckpt_type,
            "is_best": "best" in os.path.basename(path),
            "pytorch_version": torch.__version__,
            "timestamp": datetime.now().isoformat(),
            "epoch": epoch,
            "global_step": global_step,
            "baseline_model_state_dict": {
                (k[7:] if k.startswith("module.") else k): v
                for k, v in model.baseline.state_dict().items()
            },
            "denoiser_state_dict": {
                (k[7:] if k.startswith("module.") else k): v
                for k, v in model.refiner.denoiser.state_dict().items()
            },
            "refiner_state_dict": {
                (k[7:] if k.startswith("module.") else k): v
                for k, v in model.refiner.state_dict().items()
            },
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": {k: tensor_to_float(v)
                       for k, v in (metrics or {}).items()},
            "residual_clip_range": model.refiner.residual_clip_range,
            "num_timesteps": model.refiner.diffusion_encoder.num_timesteps,
        }
        if scheduler_state:
            ckpt["scheduler_state_dict"] = scheduler_state
        if amp_enabled and scaler:
            ckpt["scaler_state_dict"] = scaler.state_dict()
        if extra:
            ckpt.update(extra)

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        torch.save(ckpt, tmp)
        os.replace(tmp, path)

    elif stage == "joint":
        save_checkpoint(
            path, model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler if amp_enabled else None,
            epoch=epoch, global_step=global_step,
            metrics=metrics,
            checkpoint_type=ckpt_type,
        )

    for alias in alias_paths or []:
        os.makedirs(os.path.dirname(alias) or ".", exist_ok=True)
        shutil.copy2(path, alias)


# ════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════

def _log_jsonl(path, record):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    record["timestamp"] = datetime.now().isoformat()
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _limit_loader(loader, max_samples=None, shuffle=None):
    if max_samples is None or max_samples <= 0:
        return loader
    n = min(int(max_samples), len(loader.dataset))
    subset = Subset(loader.dataset, list(range(n)))
    return DataLoader(
        subset,
        batch_size=loader.batch_size,
        shuffle=bool(shuffle) if shuffle is not None else False,
        num_workers=getattr(loader, "num_workers", 0),
        pin_memory=getattr(loader, "pin_memory", False),
        persistent_workers=bool(getattr(loader, "persistent_workers", False))
        and getattr(loader, "num_workers", 0) > 0,
        drop_last=bool(getattr(loader, "drop_last", False)),
        collate_fn=loader.collate_fn,
    )


def _print_epoch_summary(epoch, epochs, train_m, val_m, stage, lr):
    parts = [f"Epoch {epoch:4d}/{epochs}"]
    if train_m:
        parts.append(f"train_loss={train_m.get('train_loss', 0):.4f}")
    if val_m:
        be = val_m.get("base_epe_filtered")
        tffe = val_m.get("teacher_forced_final_epe_filtered")
        infe = val_m.get("infer_final_epe_filtered")
        parts.append(f"val_loss={val_m.get('total_loss', 0):.4f}")
        if be is not None:
            parts.append(f"base_epe={be:.2f}")
        if tffe is not None:
            parts.append(f"teacher_forced_final_epe={tffe:.2f}")
        if infe is not None:
            parts.append(f"infer_final_epe={infe:.2f}")
        if val_m.get("infer_available") is False:
            parts.append("infer_available=false")
    parts.append(f"lr={lr:.2e}")
    print("  ".join(parts))


# ════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Train ResidualDiffusionStereo (ResDiS)")
    parser.add_argument("--config", default=None,
                        help="Config YAML path.")
    parser.add_argument("--stage", default=None,
                        choices=["baseline", "diffusion_frozen", "joint"])
    parser.add_argument("--resume", default=None,
                        help="Resume from checkpoint path.")
    parser.add_argument("--output_dir", "--output-dir", dest="output_dir", default=None)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--max_train_batches", "--max-train-batches",
                        dest="max_train_batches", type=int, default=None)
    parser.add_argument("--max_val_batches", "--max-val-batches",
                        dest="max_val_batches", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override cfg.train.epochs.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run a short train/val smoke test.")
    parser.add_argument("--split-file", default=None,
                        help="Override cfg.dataset.split_file.")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--split-debug", action="store_true",
                        help="Alias for dry-run compatibility.")
    parser.add_argument("--device", default="auto",
                        choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    # ── Config ─────────────────────────────────────────────
    config_path = args.config or os.path.join(
        _project_root, "config", "baseline.yaml")
    config_path = _resolve_path(config_path)
    cfg = build_config(config_path)

    if args.stage:
        cfg.train.stage = args.stage
    if args.debug:
        cfg.experiment.debug = True
    if args.epochs is not None:
        cfg.train.epochs = int(args.epochs)
    if args.split_file:
        cfg.dataset.split_file = _resolve_path(args.split_file)
    if args.dry_run or args.split_debug:
        cfg.experiment.debug = True
        cfg.train.epochs = min(int(cfg.train.get("epochs", 1)), 1)
        if args.max_train_batches is None:
            args.max_train_batches = 2
        if args.max_val_batches is None:
            args.max_val_batches = 2

    stage = cfg.train.stage
    epochs = cfg.train.epochs
    val_interval = cfg.train.get("val_interval", 1)
    save_interval = cfg.train.get("save_interval", 1)

    # ── Seed & Device ──────────────────────────────────────
    set_random_seed(cfg.experiment.get("seed", 42))
    device = (torch.device(args.device) if args.device != "auto"
              else get_device())

    # ── Output dirs ────────────────────────────────────────
    exp = cfg.experiment
    out_root = args.output_dir or os.path.join(
        _project_root, exp.get("output_dir", "outputs"), exp.name)
    ckpt_dir = os.path.join(out_root, exp.get("checkpoint_dir", "checkpoints"))
    log_dir = os.path.join(out_root, exp.get("log_dir", "logs"))
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    save_config(cfg, os.path.join(out_root, "config_used.yaml"))

    print("=" * 55)
    print(f"ResDiS Training — stage={stage}")
    print("=" * 55)
    print(f"Config:     {config_path}")
    print(f"Experiment: {exp.name}")
    print(f"Device:     {device}")
    print(f"Epochs:     {epochs}")
    print(f"Output:     {out_root}")

    # ── Data ──────────────────────────────────────────────
    print(f"\n[1] Data ...")
    train_loader, val_loader = build_dataloaders(cfg)
    train_loader = _limit_loader(
        train_loader, args.max_train_samples, shuffle=True)
    if val_loader:
        val_loader = _limit_loader(
            val_loader, args.max_val_samples, shuffle=False)
    print(f"  Train: {len(train_loader)} batches")
    if val_loader:
        print(f"  Val:   {len(val_loader)} batches")

    # ── Model ─────────────────────────────────────────────
    print(f"\n[2] Model ...")
    model = build_residual_diffusion_stereo(cfg)
    model.to(device)

    # ── Stage-specific weight loading ─────────────────────
    _load_weights_for_stage(model, cfg, stage)

    # ── Stage setup ───────────────────────────────────────
    print(f"\n[3] Stage: {stage}")
    set_training_stage(model, cfg)

    # ── Loss ──────────────────────────────────────────────
    loss_fn = build_resdis_loss(cfg)

    # ── Optimizer ─────────────────────────────────────────
    optimizer = build_optimizer(cfg, model)
    accum_steps = max(1, cfg.train.get("grad_accum_steps", 1))
    steps_per_epoch = max(1, len(train_loader) // accum_steps)
    scheduler_info = build_scheduler(cfg, optimizer, steps_per_epoch)

    # ── AMP ───────────────────────────────────────────────
    amp_enabled = cfg.train.get("amp", False) and device.type == "cuda"
    scaler = GradScaler(enabled=amp_enabled)
    if amp_enabled:
        print(f"\n[4] AMP: enabled")

    # ── Resume ────────────────────────────────────────────
    start_epoch = 1
    global_step = 0
    best_val = None

    if args.resume:
        resume_path = _resolve_path(args.resume)
        if not os.path.exists(resume_path):
            print(f"\n[ERROR] Resume checkpoint not found: {resume_path}")
            sys.exit(1)
        print(f"\n[5] Resume: {resume_path}")
        scheduler_obj = (
            scheduler_info.get("scheduler") if scheduler_info else None
        )
        try:
            ckpt = load_checkpoint(
                resume_path, model=model, optimizer=optimizer,
                scheduler=scheduler_obj, scaler=scaler,
                map_location="cpu", load_optimizer=True,
                load_scheduler=True, load_scaler=True, strict=False)
        except (ValueError, KeyError) as e:
            print(f"  [WARNING] Optimizer restore failed ({e})")
            print(f"  Falling back: loading model weights only, fresh optimizer.")
            # Fix key prefix: baseline ckpt saved model.baseline.state_dict()
            # → keys lack "baseline." prefix needed for full ResDiS model
            raw = torch.load(resume_path, map_location="cpu", weights_only=False)
            sd = raw.get("model_state_dict", {})
            if sd and not any(k.startswith("baseline.") for k in sd.keys()):
                from collections import OrderedDict
                sd = OrderedDict((f"baseline.{k}", v) for k, v in sd.items())
                raw["model_state_dict"] = sd
                print("  [FIX] Added 'baseline.' prefix to state_dict keys")
            model.load_state_dict(raw["model_state_dict"], strict=False)
            ckpt = raw
            # Rebuild optimizer + scheduler with Phase B config
            optimizer = build_optimizer(cfg, model)
            scheduler_info = build_scheduler(cfg, optimizer, steps_per_epoch)
        start_epoch = ckpt.get("epoch", 0) + 1
        global_step = ckpt.get("global_step", 0)
        metric_key = STAGE_BEST_METRIC[stage]
        best_val = (
            ckpt.get("metrics", {}).get(metric_key)
            if metric_key is not None else None
        )
        print(f"  start_epoch={start_epoch}  global_step={global_step}")
        if best_val is not None and metric_key is not None:
            print(f"  best_{metric_key}={best_val:.4f}")
        elif metric_key is None:
            print("  best metric disabled for this stage")

    # ══════════════════════════════════════════════════════
    # Training loop
    # ══════════════════════════════════════════════════════

    prefix = STAGE_CKPT_PREFIX[stage]
    train_log_path = os.path.join(log_dir, f"{prefix}_train_log.jsonl")
    val_log_path = os.path.join(log_dir, f"{prefix}_val_log.jsonl")

    print(f"\n{'=' * 55}")
    print(f"Training: {stage}  epochs={start_epoch}-{epochs}")
    print(f"  Checkpoints: {ckpt_dir}/")
    print(f"  Logs:        {log_dir}/")
    print("=" * 55)

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()

        # ── Train ─────────────────────────────────────────
        train_metrics = train_one_epoch(
            model, train_loader, loss_fn, optimizer,
            scheduler_info, scaler, device, epoch, cfg,
            global_step=global_step,
            max_batches=args.max_train_batches)

        global_step = train_metrics.get("global_step", global_step)

        train_metrics["epoch"] = epoch
        train_metrics["stage"] = stage
        train_metrics["lr"] = optimizer.param_groups[0]["lr"]
        _log_jsonl(train_log_path, train_metrics)

        # ── Validate ──────────────────────────────────────
        val_metrics = None
        if val_loader and epoch % val_interval == 0:
            val_metrics = validate_one_epoch(
                model, val_loader, loss_fn, device, cfg,
                max_batches=args.max_val_batches)
            val_metrics["epoch"] = epoch
            val_metrics["stage"] = stage
            _log_jsonl(val_log_path, val_metrics)

            # Visualization (off by default — set save_visualization=True
            # and visualization_interval > 0 in config to enable)
            if save_interval > 0 and epoch % save_interval == 0:
                viz_batch = next(iter(train_loader))
                viz_batch = move_batch_to_device(viz_batch, device)
                save_epoch_visualization(
                    model, viz_batch, loss_fn(model(viz_batch), viz_batch),
                    out_root, epoch, cfg)

            # Plateau step
            sched = scheduler_info.get("scheduler") if scheduler_info else None
            if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
                metric_key = STAGE_BEST_METRIC[stage]
                sched_metric = (
                    val_metrics.get(metric_key)
                    if metric_key is not None else val_metrics.get("total_loss", 0)
                )
                sched.step(sched_metric)

            # Save best if improved
            metric_key = STAGE_BEST_METRIC[stage]
            current = val_metrics.get(metric_key) if metric_key is not None else None
            if current is not None:
                if best_val is None or current < best_val:
                    best_val = current
                    path = os.path.join(ckpt_dir, f"{prefix}_best_final.pt")
                    _save_stage_checkpoint(
                        path, model, optimizer, scheduler_info, scaler,
                        epoch, global_step, val_metrics, stage, cfg,
                        amp_enabled,
                        alias_paths=[os.path.join(ckpt_dir, "best_epe.pth")]
                        if stage == "baseline" else None)
                    print(f"  [best] {metric_key}={current:.4f} -> {path}")

        # ── Periodic last save ────────────────────────────
        if epoch % save_interval == 0:
            path = os.path.join(ckpt_dir, f"{prefix}_last.pt")
            _save_stage_checkpoint(
                path, model, optimizer, scheduler_info, scaler,
                epoch, global_step, val_metrics, stage, cfg, amp_enabled,
                alias_paths=[os.path.join(ckpt_dir, "latest.pth")])

        # ── Summary ───────────────────────────────────────
        lr_now = optimizer.param_groups[0]["lr"]
        _print_epoch_summary(epoch, epochs, train_metrics, val_metrics,
                             stage, lr_now)

        # ── Plot curves (throttled) ───────────────────────
        plot_loss_curves_after_epoch(log_dir, prefix, out_root, epoch)

    # ── Final save ───────────────────────────────────────
    path = os.path.join(ckpt_dir, f"{prefix}_final.pt")
    _save_stage_checkpoint(
        path, model, optimizer, scheduler_info, scaler,
        epochs, global_step, val_metrics, stage, cfg, amp_enabled,
        alias_paths=[os.path.join(ckpt_dir, f"epoch_{epochs:03d}.pth")])

    if best_val is not None:
        metric_key = STAGE_BEST_METRIC[stage]
        best_data = {
            "stage": stage,
            "metric_name": metric_key,
            "metric_value": best_val,
        }
        with open(os.path.join(ckpt_dir, "best_metrics.json"), "w") as f:
            json.dump(best_data, f, indent=2)

    # ── Final loss curves ──────────────────────────────
    plot_loss_curves(log_dir, prefix, out_root)

    print(f"\n{'=' * 55}")
    print(f"Training complete — stage={stage}")
    metric_key = STAGE_BEST_METRIC[stage]
    if best_val is not None and metric_key is not None:
        print(f"  Best {metric_key}: {best_val:.4f}")
    elif metric_key is None:
        print("  Best metric disabled for this stage.")
    print(f"  Checkpoints: {ckpt_dir}/")
    print(f"  Logs:        {log_dir}/")
    print("=" * 55)


if __name__ == "__main__":
    main()
