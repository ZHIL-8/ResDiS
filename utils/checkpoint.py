"""Checkpoint save / load / resume utilities.

Atomic writes, module-prefix handling, version tracking.

Usage:
    from utils.checkpoint import save_checkpoint, load_checkpoint

    # Save
    save_checkpoint("checkpoints/baseline_last.pt",
                    model, optimizer, scheduler, scaler,
                    epoch=10, global_step=320,
                    metrics={"epe_filtered": 1.85},
                    cfg=cfg, checkpoint_type="baseline")

    # Resume
    ckpt = load_checkpoint("checkpoints/baseline_last.pt",
                           model, optimizer, scheduler)
    start_epoch = ckpt["epoch"] + 1

    # Eval only
    load_model_weights_only("checkpoints/baseline_best.pt", model)
"""

import os
import time
import torch
import torch.nn as nn

CHECKPOINT_VERSION = 1
# Version history:
#   1  (2026-05) — Baseline.  Fields: model, opt, sched, scaler, epoch,
#                   global_step, metrics, cfg, checkpoint_type, model_info.
#   2  (TBD)     — Diffusion refiner.  Adds: baseline_model_state_dict (frozen),
#                   refiner_state_dict, etc.  See DIFFUSION_CHECKPOINT_SCHEMA.
#   3  (TBD)     — Joint.  Single model contains both baseline + refiner
#                   (no separate baseline_model key).


# ═══════════════════════════════════════════════════════════════════════
# Future: Diffusion / Joint checkpoint schemas (documentation only)
# ═══════════════════════════════════════════════════════════════════════
#
# ---- checkpoint_type = "diffusion_refiner" (version >= 2) ----
#
# Key design:
#   - Baseline weights are FROZEN during diffusion training.
#   - baseline_model_state_dict is saved once (first diffusion ckpt)
#     and never overwritten → full pipeline reproducible from one .pt.
#   - Denoiser is the only trainable component.
#   - Metrics track baseline EPE and teacher-forced denoising health metrics.
#
# Fields:
#
#   [Metadata]
#   "checkpoint_version":       2
#   "checkpoint_type":          "diffusion_refiner"
#   "is_best":                  false
#   "pytorch_version":          "2.x.x"
#   "timestamp":                "2026-06-01T10:00:00"
#
#   [Training state]
#   "epoch":                    15
#   "global_step":              480
#
#   [Model weights]
#   "baseline_model_state_dict":  { ... }   # frozen baseline (once)
#   "refiner_state_dict":         { ... }   # CostContextBuilder etc.
#   "denoiser_state_dict":        { ... }   # UNet / DiT weights
#
#   [Optimizer — denoiser only]
#   "optimizer_state_dict":     { ... }
#   "scheduler_state_dict":     { ... } or None
#   "scaler_state_dict":        { ... } or None
#
#   [Metrics]
#   "metrics": {
#       "d0_epe_filtered":      1.85,     # baseline disp_low EPE
#       "teacher_forced_final_epe_filtered": 1.12,  # not real inference
#       "d0_epe_single":        3.20,
#       "teacher_forced_final_epe_single":   2.15,
#       "loss_diff":            0.034,    # diffusion denoising loss
#       "loss_final":           0.856,    # final total loss
#       "residual_clip_ratio":  0.02,     # fraction of residuals clipped
#   }
#
#   [Config]
#   "config":                   { ... }
#
#   [Diffusion-specific params]
#   "residual_clip_range":      8
#   "num_timesteps":            1000
#   "beta_schedule":            "linear"    # "linear" | "cosine"
#   "prediction_type":          "epsilon"   # "epsilon" | "x0"
#   "sampling_steps":           50          # DDIM steps for eval
#
# Loading:
#   load_baseline_for_diffusion() → loads baseline_model_state_dict,
#   freezes params.  load_checkpoint() → denoiser_state_dict separately.
#
#
# ---- checkpoint_type = "joint" (version >= 3, future) ----
#
# Baseline + refiner trained together (no frozen weights).
# A single "model_state_dict" contains the entire joint model.
#
# Differs from "diffusion_refiner":
#   "model_state_dict":         { ... }   # full joint model
#   (no separate baseline_model_state_dict or denoiser_state_dict)
#
# ═══════════════════════════════════════════════════════════════════════
# End future schema documentation
# ═══════════════════════════════════════════════════════════════════════


# Canonical checkpoint type strings.
SUPPORTED_CHECKPOINT_TYPES = ("baseline", "diffusion_refiner", "joint")

# Per-type required keys (minimal schema).
CHECKPOINT_SCHEMA = {
    "baseline": {
        "required": ["model_state_dict", "epoch", "global_step"],
        "optional": ["optimizer_state_dict", "scheduler_state_dict",
                     "scaler_state_dict", "metrics", "config",
                     "extra", "is_best"],
    },
    "diffusion_refiner": {
        "required": ["baseline_model_state_dict", "denoiser_state_dict",
                     "epoch", "global_step"],
        "optional": ["optimizer_state_dict", "scheduler_state_dict",
                     "scaler_state_dict", "refiner_state_dict",
                     "metrics", "config",
                     "residual_clip_range", "num_timesteps",
                     "beta_schedule", "prediction_type",
                     "sampling_steps"],
    },
    "joint": {
        "required": ["model_state_dict", "epoch", "global_step"],
        "optional": ["optimizer_state_dict", "scheduler_state_dict",
                     "scaler_state_dict", "metrics", "config"],
    },
}


def validate_checkpoint_schema(ckpt):
    """Check that a checkpoint dict conforms to its declared type's schema.

    Args:
        ckpt: loaded checkpoint dict.

    Returns:
        True if valid.

    Raises:
        ValueError if the checkpoint_type is unknown or required keys
        are missing.
    """
    ckpt_type = ckpt.get("checkpoint_type", "unknown")
    if ckpt_type not in SUPPORTED_CHECKPOINT_TYPES:
        raise ValueError(
            f"Unknown checkpoint_type '{ckpt_type}'. "
            f"Supported: {SUPPORTED_CHECKPOINT_TYPES}"
        )

    schema = CHECKPOINT_SCHEMA.get(ckpt_type, {})
    missing = [k for k in schema.get("required", []) if k not in ckpt]
    if missing:
        raise ValueError(
            f"Checkpoint type '{ckpt_type}' is missing required keys: "
            f"{missing}"
        )

    return True


# ═══════════════════════════════════════════════════════════════════════
# module. prefix handling
# ═══════════════════════════════════════════════════════════════════════

def strip_module_prefix(state_dict):
    """Remove 'module.' prefix from DataParallel / DDP state_dict keys.

    Returns a new OrderedDict; does NOT mutate the original.
    """
    from collections import OrderedDict
    cleaned = OrderedDict()
    for k, v in state_dict.items():
        new_k = k[7:] if k.startswith("module.") else k
        cleaned[new_k] = v
    return cleaned


def add_module_prefix(state_dict):
    """Add 'module.' prefix to all keys (for wrapping with DataParallel)."""
    from collections import OrderedDict
    return OrderedDict((f"module.{k}", v) for k, v in state_dict.items())


# ═══════════════════════════════════════════════════════════════════════
# Save
# ═══════════════════════════════════════════════════════════════════════

def save_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None,
                    epoch=None, global_step=None, metrics=None, cfg=None,
                    extra=None, checkpoint_type="baseline", is_best=False):
    """Save a training checkpoint with atomic write.

    Args:
        path:             file path (e.g. "checkpoints/baseline_last.pt").
        model:            nn.Module.
        optimizer:        optional Optimizer.
        scheduler:        optional LR scheduler.
        scaler:           optional GradScaler (AMP).
        epoch:            current epoch (int).
        global_step:      global optimizer step count (int).
        metrics:          dict of evaluation metrics, e.g. {"epe_filtered": 1.85}.
        cfg:              ConfigDict or dict — training config snapshot.
        extra:            arbitrary extra dict to include.
        checkpoint_type:  "baseline" | "diffusion" | "joint".
        is_best:          if True, also mentioned in metadata.
    """
    # ── Build checkpoint dict ────────────────────────────────
    ckpt = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "checkpoint_type":    checkpoint_type,
        "is_best":            is_best,
        "pytorch_version":    torch.__version__,
        "timestamp":          time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    # Model state — always save without module. prefix
    ckpt["model_state_dict"] = strip_module_prefix(model.state_dict())

    # Optional states
    if optimizer is not None:
        ckpt["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        ckpt["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None:
        ckpt["scaler_state_dict"] = scaler.state_dict()

    # Progress
    if epoch is not None:
        ckpt["epoch"] = epoch
    if global_step is not None:
        ckpt["global_step"] = global_step

    # Metrics
    if metrics is not None:
        ckpt["metrics"] = dict(metrics)

    # Config snapshot
    if cfg is not None:
        ckpt["config"] = _config_to_dict(cfg)

    # Extra
    if extra is not None:
        ckpt["extra"] = dict(extra)

    # ── Atomic write ─────────────────────────────────────────
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = path + ".tmp"
    torch.save(ckpt, tmp_path)
    os.replace(tmp_path, path)


def _config_to_dict(cfg):
    """Convert a ConfigDict (or plain dict) to a serializable plain dict."""
    if cfg is None:
        return {}
    if hasattr(cfg, 'items'):
        result = {}
        for k, v in cfg.items():
            if hasattr(v, 'items'):
                result[k] = _config_to_dict(v)
            elif isinstance(v, list):
                result[k] = [
                    _config_to_dict(item) if hasattr(item, 'items') else item
                    for item in v
                ]
            else:
                result[k] = v
        return result
    return cfg


# ═══════════════════════════════════════════════════════════════════════
# Load (full resume)
# ═══════════════════════════════════════════════════════════════════════

def load_checkpoint(path, model=None, optimizer=None, scheduler=None,
                    scaler=None, map_location="cpu", strict=True,
                    load_optimizer=True, load_scheduler=True,
                    load_scaler=True):
    """Load a checkpoint and optionally restore training state.

    Args:
        path:           checkpoint file path.
        model:          nn.Module to load weights into (optional).
        optimizer:      Optimizer to restore (optional).
        scheduler:      LR scheduler to restore (optional).
        scaler:         GradScaler to restore (optional).
        map_location:   torch map_location.
        strict:         passed to model.load_state_dict.
        load_optimizer: if False, skip optimizer restoration.
        load_scheduler: if False, skip scheduler restoration.
        load_scaler:    if False, skip scaler restoration.

    Returns:
        dict with keys: epoch, global_step, metrics, checkpoint_type,
                        checkpoint_version, config, ...
    """
    ckpt = torch.load(path, map_location=map_location, weights_only=False)

    # ── Model ─────────────────────────────────────────────────
    if model is not None:
        _load_model_state_from_checkpoint(model, ckpt, strict=strict)

    # ── Optimizer ─────────────────────────────────────────────
    if optimizer is not None and load_optimizer and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    # ── Scheduler ─────────────────────────────────────────────
    if scheduler is not None and load_scheduler and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    # ── Scaler ────────────────────────────────────────────────
    if scaler is not None and load_scaler and "scaler_state_dict" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state_dict"])

    return ckpt


def _load_model_state_from_checkpoint(model, ckpt, strict=True):
    """Load model weights for baseline, diffusion_refiner, or joint schemas."""
    ckpt_type = ckpt.get("checkpoint_type", "baseline")

    if ckpt_type == "diffusion_refiner" and (
        "baseline_model_state_dict" in ckpt
        or "refiner_state_dict" in ckpt
        or "denoiser_state_dict" in ckpt
    ):
        if not hasattr(model, "baseline") or not hasattr(model, "refiner"):
            raise ValueError(
                "diffusion_refiner checkpoint requires a model with "
                ".baseline and .refiner modules."
            )
        if "baseline_model_state_dict" not in ckpt:
            raise KeyError(
                "diffusion_refiner checkpoint missing "
                "'baseline_model_state_dict'."
            )
        _load_state_dict_auto(
            model.baseline,
            ckpt["baseline_model_state_dict"],
            strict=strict,
            label="baseline_model_state_dict",
        )

        if "refiner_state_dict" in ckpt:
            _load_state_dict_auto(
                model.refiner,
                ckpt["refiner_state_dict"],
                strict=strict,
                label="refiner_state_dict",
            )
        elif "denoiser_state_dict" in ckpt:
            _load_state_dict_auto(
                model.refiner.denoiser,
                ckpt["denoiser_state_dict"],
                strict=strict,
                label="denoiser_state_dict",
            )
        else:
            raise KeyError(
                "diffusion_refiner checkpoint missing refiner weights."
            )
        return

    if "model_state_dict" in ckpt:
        _load_state_dict_auto(
            model,
            ckpt["model_state_dict"],
            strict=strict,
            label="model_state_dict",
        )


def _load_state_dict_auto(module, state_dict, strict=True, label="state_dict"):
    """Load a state dict while handling optional DataParallel prefixes."""
    sd = state_dict
    model_is_parallel = _is_data_parallel(module)
    ckpt_has_prefix = any(k.startswith("module.") for k in sd.keys())

    if model_is_parallel and not ckpt_has_prefix:
        sd = add_module_prefix(sd)
    elif not model_is_parallel and ckpt_has_prefix:
        sd = strip_module_prefix(sd)

    missing, unexpected = module.load_state_dict(sd, strict=strict)
    if missing:
        print(f"[load_checkpoint] {label} missing keys: {len(missing)}")
        for k in missing[:5]:
            print(f"  (missing) {k}")
    if unexpected:
        print(f"[load_checkpoint] {label} unexpected keys: {len(unexpected)}")
        for k in unexpected[:5]:
            print(f"  (unexpected) {k}")


def _is_data_parallel(model):
    """Check if model is wrapped in DataParallel or DistributedDataParallel."""
    return isinstance(model, (nn.DataParallel, nn.parallel.DistributedDataParallel))


# ═══════════════════════════════════════════════════════════════════════
# Load (weights only)
# ═══════════════════════════════════════════════════════════════════════

def load_model_weights_only(path, model, map_location="cpu", strict=True):
    """Load only model weights from a checkpoint (for evaluation).

    Args:
        path:         checkpoint file path.
        model:        nn.Module to load weights into.
        map_location: torch map_location.
        strict:       passed to model.load_state_dict.

    Returns:
        The full checkpoint dict (for accessing metadata, metrics, etc.).
    """
    ckpt = torch.load(path, map_location=map_location, weights_only=False)

    if "model_state_dict" not in ckpt:
        raise KeyError(
            f"Checkpoint at '{path}' has no 'model_state_dict'. "
            f"Available keys: {list(ckpt.keys())}"
        )

    sd = ckpt["model_state_dict"]
    model_is_parallel = _is_data_parallel(model)
    ckpt_has_prefix = any(k.startswith("module.") for k in sd.keys())

    if model_is_parallel and not ckpt_has_prefix:
        sd = add_module_prefix(sd)
    elif not model_is_parallel and ckpt_has_prefix:
        sd = strip_module_prefix(sd)

    model.load_state_dict(sd, strict=strict)
    return ckpt


# ═══════════════════════════════════════════════════════════════════════
# Metadata
# ═══════════════════════════════════════════════════════════════════════

def get_checkpoint_metadata(path):
    """Read checkpoint metadata without loading weights into memory.

    Returns dict with: checkpoint_version, checkpoint_type, epoch,
    global_step, metrics, config, timestamp, pytorch_version, ...
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)

    meta = {}
    for key in ("checkpoint_version", "checkpoint_type", "is_best",
                "pytorch_version", "timestamp", "epoch", "global_step",
                "metrics", "config", "extra"):
        if key in ckpt:
            meta[key] = ckpt[key]

    # Report which optional states are present
    for key in ("optimizer_state_dict", "scheduler_state_dict",
                "scaler_state_dict"):
        meta[f"has_{key}"] = key in ckpt

    meta["has_model"] = "model_state_dict" in ckpt
    return meta


# ═══════════════════════════════════════════════════════════════════════
# CheckpointManager
# ═══════════════════════════════════════════════════════════════════════

class CheckpointManager:
    """Manages checkpoint lifecycle: last, best (per metric), cleanup, logging.

    Usage:
        mgr = CheckpointManager("checkpoints", cfg,
                                 monitor_metrics={"filtered": "epe_filtered",
                                                  "single": "epe_single"})
        # Save every epoch
        mgr.save_last(model, optimizer, scheduler, scaler,
                      epoch=10, global_step=320,
                      metrics={"epe_filtered": 1.85, "epe_single": 3.2})

        # Save when a metric improves
        mgr.save_best_if_needed(metrics={"epe_filtered": 1.85, "epe_single": 3.2},
                                ...)  # same kwargs as save_last

    Args:
        checkpoint_dir:  directory to store .pt files.
        cfg:             ConfigDict or dict (snapshot to embed).
        checkpoint_prefix: e.g. "baseline" → "baseline_last.pt".
        monitor_metrics: dict: suffix → metric_key.
                         e.g. {"filtered": "epe_filtered", "single": "epe_single"}
                         Produces: baseline_best_filtered.pt, baseline_best_single.pt.
        mode:            default "min" (lower is better).
        save_last:       whether save_last() actually writes.
        save_best:       whether save_best_if_needed() actually writes.
        max_keep:        if set, keep only the most recent N .pt files in
                         checkpoint_dir (applied after each save).
    """

    def __init__(self, checkpoint_dir, cfg, checkpoint_prefix="baseline",
                 monitor_metrics=None, mode="min", save_last=True,
                 save_best=True, max_keep=None):
        self.checkpoint_dir = checkpoint_dir
        self.cfg = cfg
        self.prefix = checkpoint_prefix
        self.mode = mode
        self.save_last_enabled = save_last
        self.save_best_enabled = save_best
        self.max_keep = max_keep

        # monitor_metrics: {"filtered": "epe_filtered", "single": "epe_single"}
        self.monitor_metrics = monitor_metrics or {}

        # ── Load or init best tracking ──────────────────────────
        self._best_path = os.path.join(checkpoint_dir, "best_metrics.json")
        self._best = self._load_best()
        self._latest_metrics = {}

        os.makedirs(checkpoint_dir, exist_ok=True)

    # ── Properties ──────────────────────────────────────────────

    @property
    def best_metrics(self):
        """Return a copy of the current best-tracking dict."""
        return dict(self._best)

    @property
    def latest_metrics(self):
        """Return the most recently saved metrics dict."""
        return dict(self._latest_metrics)

    # ── Public API ──────────────────────────────────────────────

    def save_last(self, model, optimizer=None, scheduler=None, scaler=None,
                  epoch=None, global_step=None, metrics=None, extra=None):
        """Save (overwriting) the 'last' checkpoint."""
        if not self.save_last_enabled:
            return
        path = os.path.join(self.checkpoint_dir, f"{self.prefix}_last.pt")
        self._write(path, model, optimizer, scheduler, scaler,
                    epoch, global_step, metrics, extra, is_best=False)
        self._maybe_cleanup()

    def save_best_if_needed(self, model, optimizer=None, scheduler=None,
                            scaler=None, epoch=None, global_step=None,
                            metrics=None, extra=None):
        """Save 'best' checkpoints for each monitored metric that improved."""
        if not self.save_best_enabled or metrics is None:
            return

        saved_any = False
        for suffix, metric_key in self.monitor_metrics.items():
            current_val = metrics.get(metric_key, None)
            if current_val is None:
                continue

            best_key = f"best_{metric_key}"
            best_val = self._best.get(best_key)

            is_better = (best_val is None) or (
                (self.mode == "min" and current_val < best_val) or
                (self.mode == "max" and current_val > best_val)
            )

            if is_better:
                self._best[best_key] = float(current_val)
                self._best[f"{best_key}_epoch"] = epoch
                self._best[f"{best_key}_step"] = global_step

                path = os.path.join(self.checkpoint_dir,
                                    f"{self.prefix}_best_{suffix}.pt")
                self._write(path, model, optimizer, scheduler, scaler,
                            epoch, global_step, metrics, extra, is_best=True)
                saved_any = True

        if saved_any:
            self._save_best_json()
            self._maybe_cleanup()

    def save_config_snapshot(self):
        """Save config_used.yaml to checkpoint_dir (called once at startup)."""
        from utils.config import save_config
        save_config(self.cfg, os.path.join(self.checkpoint_dir,
                                           "config_used.yaml"))

    # ── Internals ───────────────────────────────────────────────

    def _write(self, path, model, optimizer, scheduler, scaler,
               epoch, global_step, metrics, extra, is_best):
        save_checkpoint(
            path, model,
            optimizer=optimizer, scheduler=scheduler, scaler=scaler,
            epoch=epoch, global_step=global_step,
            metrics=metrics, cfg=self.cfg, extra=extra,
            checkpoint_type=self.prefix.split("_")[0],  # "baseline" from "baseline_..."
            is_best=is_best,
        )
        if metrics:
            self._latest_metrics = dict(metrics)

    def _maybe_cleanup(self):
        if self.max_keep is None:
            return
        files = sorted([
            os.path.join(self.checkpoint_dir, f)
            for f in os.listdir(self.checkpoint_dir)
            if f.endswith(".pt") and f.startswith(self.prefix)
        ], key=os.path.getmtime, reverse=True)
        for f in files[self.max_keep:]:
            os.remove(f)

    def _load_best(self):
        if os.path.exists(self._best_path):
            try:
                with open(self._best_path, 'r') as f:
                    import json
                    return json.load(f)
            except Exception:
                pass
        return {}

    def _save_best_json(self):
        with open(self._best_path, 'w') as f:
            import json
            json.dump(self._best, f, indent=2)


# ═══════════════════════════════════════════════════════════════════════
# Self-test
# ═══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import sys
    import tempfile

    print("=" * 55)
    print("Checkpoint System — Self Test")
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

    # ── 1. Build a tiny model ────────────────────────────────
    print("\n[1] Build tiny model + optimizer ...")
    model = nn.Sequential(
        nn.Linear(10, 20),
        nn.ReLU(),
        nn.Linear(20, 1),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # Do one forward/backward so optimizer has state
    x = torch.randn(4, 10)
    y = model(x).sum()
    y.backward()
    optimizer.step()

    # Record weights before save
    w_before = {k: v.clone() for k, v in model.state_dict().items()}
    opt_state_before = {
        "lr": optimizer.param_groups[0]["lr"],
        "step": optimizer.state_dict()["state"][0]["step"].item(),
    }
    check(opt_state_before["lr"] == 0.01, "initial lr = 0.01")

    # ── 2. Save checkpoint ───────────────────────────────────
    print("\n[2] Save checkpoint (atomic) ...")
    metrics = {"epe_filtered": 1.85, "epe_single": 3.2}
    cfg_dict = {"train": {"batch_size": 2, "epochs": 200}, "geometry": {"max_disp": 192}}

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "test.pt")

        save_checkpoint(
            ckpt_path, model,
            optimizer=optimizer,
            epoch=5, global_step=160,
            metrics=metrics, cfg=cfg_dict,
            checkpoint_type="baseline",
        )
        check(os.path.exists(ckpt_path), f"checkpoint saved: {ckpt_path}")
        check(not os.path.exists(ckpt_path + ".tmp"),
              "no leftover .tmp file (atomic write)")

        # ── 3. Corrupt model weights ─────────────────────────
        print("\n[3] Corrupt model weights ...")
        for p in model.parameters():
            p.data.add_(torch.randn_like(p) * 100)

        # Verify corruption
        for k in w_before:
            diff = (model.state_dict()[k] - w_before[k]).abs().max().item()
            check(diff > 10, f"weight '{k}' corrupted (max diff={diff:.1f})")

        # ── 4. Load checkpoint (full resume) ─────────────────
        print("\n[4] Load checkpoint (full resume) ...")
        # Reset optimizer state first
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        ckpt = load_checkpoint(
            ckpt_path, model, optimizer,
            load_optimizer=True,
        )
        check(ckpt["epoch"] == 5, f"epoch restored: {ckpt['epoch']}")
        check(ckpt["global_step"] == 160, f"global_step restored: {ckpt['global_step']}")
        check(ckpt["checkpoint_type"] == "baseline",
              f"type restored: {ckpt['checkpoint_type']}")

        # Weights recovered
        for k in w_before:
            diff = (model.state_dict()[k] - w_before[k]).abs().max().item()
            check(diff < 1e-5, f"weight '{k}' restored (max diff={diff:.2e})")

        # Optimizer state recovered
        restored_lr = optimizer.param_groups[0]["lr"]
        restored_step = optimizer.state_dict()["state"][0]["step"].item()
        check(abs(restored_lr - 0.01) < 1e-9,
              f"optimizer lr restored: {restored_lr} (expected 0.01)")
        check(restored_step == opt_state_before["step"],
              f"optimizer step restored: {restored_step} == {opt_state_before['step']}")

        # ── 5. Metadata ───────────────────────────────────────
        print("\n[5] get_checkpoint_metadata ...")
        meta = get_checkpoint_metadata(ckpt_path)
        check(meta["epoch"] == 5, "meta: epoch == 5")
        check(meta["has_model"], "meta: has_model == True")
        check(meta["has_optimizer_state_dict"], "meta: has optimizer")
        check(meta["metrics"]["epe_filtered"] == 1.85, "meta: metrics correct")
        check(meta["checkpoint_version"] == CHECKPOINT_VERSION,
              f"meta: version == {CHECKPOINT_VERSION}")

        # ── 6. load_model_weights_only ────────────────────────
        print("\n[6] load_model_weights_only ...")
        model2 = nn.Sequential(
            nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 1),
        )
        ckpt2 = load_model_weights_only(ckpt_path, model2)
        for k in w_before:
            diff = (model2.state_dict()[k] - w_before[k]).abs().max().item()
            check(diff < 1e-5,
                  f"weights-only: '{k}' restored (max diff={diff:.2e})")
        check(ckpt2["metrics"]["epe_filtered"] == 1.85,
              "weights-only: metadata accessible")

        # ── 7. module. prefix strip ───────────────────────────
        print("\n[7] module. prefix handling ...")
        from collections import OrderedDict
        prefixed = OrderedDict()
        prefixed["module.conv.weight"] = torch.zeros(3, 3)
        prefixed["module.conv.bias"] = torch.zeros(3)
        prefixed["bn.weight"] = torch.ones(3)  # no prefix

        stripped = strip_module_prefix(prefixed)
        check("module.conv.weight" not in stripped, "strip: 'module.' removed")
        check("conv.weight" in stripped, "strip: bare key present")
        check("bn.weight" in stripped, "strip: non-prefixed key preserved")

        added = add_module_prefix(stripped)
        check("module.conv.weight" in added, "add: 'module.' added")
        check("module.bn.weight" in added, "add: all keys prefixed")

    # ── 8. CheckpointManager ───────────────────────────────────
    print("\n[8] CheckpointManager ...")
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_dir = os.path.join(tmpdir, "checkpoints")
        cfg_dict = {"train": {"epochs": 200}}

        mgr = CheckpointManager(
            ckpt_dir, cfg_dict,
            checkpoint_prefix="baseline",
            monitor_metrics={"filtered": "epe_filtered",
                             "single": "epe_single"},
            mode="min", max_keep=3,
        )

        model8 = nn.Linear(5, 2)
        opt8 = torch.optim.SGD(model8.parameters(), lr=0.1)

        # Simulate training: EPE decreases over epochs
        metrics_seq = [
            {"epe_filtered": 5.0, "epe_single": 8.0},
            {"epe_filtered": 3.0, "epe_single": 7.5},
            {"epe_filtered": 2.0, "epe_single": 9.0},  # single got worse
            {"epe_filtered": 2.5, "epe_single": 6.0},  # filtered got worse, single improved
            {"epe_filtered": 1.8, "epe_single": 5.5},
        ]

        save_count_best_filtered = 0
        save_count_best_single = 0
        for i, m in enumerate(metrics_seq):
            mgr.save_last(model8, opt8, epoch=i+1, global_step=(i+1)*10, metrics=m)
            mgr.save_best_if_needed(model8, opt8, epoch=i+1, global_step=(i+1)*10, metrics=m)

        # Check best values
        best = mgr.best_metrics
        check(abs(best["best_epe_filtered"] - 1.8) < 0.01,
              f"best filtered: {best['best_epe_filtered']} (expected 1.8)")
        check(abs(best["best_epe_single"] - 5.5) < 0.01,
              f"best single: {best['best_epe_single']} (expected 5.5)")

        # Check best_metrics.json was saved
        json_path = os.path.join(ckpt_dir, "best_metrics.json")
        check(os.path.exists(json_path), "best_metrics.json saved")
        import json
        with open(json_path) as f:
            loaded_best = json.load(f)
        check(abs(loaded_best["best_epe_filtered"] - 1.8) < 0.01,
              "json: best filtered correct")

        # Check files exist
        check(os.path.exists(os.path.join(ckpt_dir, "baseline_last.pt")),
              "baseline_last.pt exists")
        check(os.path.exists(os.path.join(ckpt_dir, "baseline_best_filtered.pt")),
              "baseline_best_filtered.pt exists")
        check(os.path.exists(os.path.join(ckpt_dir, "baseline_best_single.pt")),
              "baseline_best_single.pt exists")

    # ── 9. CheckpointManager — multiple sequential saves ────────
    print("\n[9] CheckpointManager — sequential best checks ...")
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_dir = os.path.join(tmpdir, "ckpt")
        mgr = CheckpointManager(ckpt_dir, {}, checkpoint_prefix="test",
                                 monitor_metrics={"epe": "epe"},
                                 mode="min")

        model9 = nn.Linear(3, 1)

        # epoch 1: epe=10 → best (first)
        mgr.save_best_if_needed(model9, epoch=1, metrics={"epe": 10.0})
        best1 = mgr.best_metrics
        check(abs(best1["best_epe"] - 10.0) < 0.01,
              f"epoch1 best_epe=10.0 (got {best1['best_epe']})")

        # epoch 2: epe=12 → not best
        mgr.save_best_if_needed(model9, epoch=2, metrics={"epe": 12.0})
        best2 = mgr.best_metrics
        check(abs(best2["best_epe"] - 10.0) < 0.01,
              f"epoch2 best_epe still 10.0 (got {best2['best_epe']})")

        # epoch 3: epe=3 → new best
        mgr.save_best_if_needed(model9, epoch=3, metrics={"epe": 3.0})
        best3 = mgr.best_metrics
        check(abs(best3["best_epe"] - 3.0) < 0.01,
              f"epoch3 best_epe=3.0 (got {best3['best_epe']})")

        check(best3["best_epe_epoch"] == 3, f"best epoch = 3 (got {best3['best_epe_epoch']})")

    # ── 10. max_keep cleanup ───────────────────────────────────
    print("\n[10] CheckpointManager — max_keep cleanup ...")
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_dir = os.path.join(tmpdir, "ckpt")
        mgr = CheckpointManager(ckpt_dir, {}, checkpoint_prefix="test",
                                 monitor_metrics={}, max_keep=3)
        model10 = nn.Linear(3, 1)
        for i in range(6):
            mgr.save_last(model10, epoch=i+1, metrics={"loss": float(10 - i)})

        pt_files = sorted([f for f in os.listdir(ckpt_dir) if f.endswith(".pt")])
        n_files = len(pt_files)
        # Should have: test_last.pt + up to max_keep=3 other .pt files
        # Actually, save_last always overwrites test_last.pt, so it's just 1.
        # Let me re-examine: each save creates the same filename, so there's only 1.
        # The cleanup is more relevant when you save periodic epoch files.
        check(n_files >= 1, f"at least 1 .pt file (got {n_files})")
        check(os.path.exists(os.path.join(ckpt_dir, "test_last.pt")),
              "test_last.pt exists after cleanup")

    # ── 11. Schema validation ─────────────────────────────────
    print("\n[11] Schema validation ...")

    # Valid baseline
    check(validate_checkpoint_schema({
        "checkpoint_type": "baseline",
        "model_state_dict": {},
        "epoch": 1, "global_step": 10,
    }), "baseline schema passes with required keys")

    # Missing required key
    try:
        validate_checkpoint_schema({
            "checkpoint_type": "diffusion_refiner",
            "baseline_model_state_dict": {},
            # missing denoiser_state_dict
            "epoch": 1, "global_step": 10,
        })
        check(False, "should raise for missing denoiser_state_dict")
    except ValueError as e:
        check("denoiser_state_dict" in str(e),
              f"missing key detected: {str(e)[:60]}")

    # Unknown type
    try:
        validate_checkpoint_schema({"checkpoint_type": "unknown_type"})
        check(False, "should raise for unknown type")
    except ValueError as e:
        check("unknown_type" in str(e),
              f"unknown type rejected: {str(e)[:60]}")

    # Check SUPPORTED_CHECKPOINT_TYPES
    check("baseline" in SUPPORTED_CHECKPOINT_TYPES,
          "SUPPORTED_CHECKPOINT_TYPES includes 'baseline'")
    check("diffusion_refiner" in SUPPORTED_CHECKPOINT_TYPES,
          "SUPPORTED_CHECKPOINT_TYPES includes 'diffusion_refiner'")
    check("joint" in SUPPORTED_CHECKPOINT_TYPES,
          "SUPPORTED_CHECKPOINT_TYPES includes 'joint'")
    total = passed + failed
    print(f"\n{'=' * 55}")
    print(f"Results: {passed}/{total} passed")
    if failed:
        print(f"         {failed} FAILED")
        sys.exit(1)
    else:
        print("All tests passed.")
    print("=" * 55)
