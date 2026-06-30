"""Baseline-specific checkpoint save / load conventions.

Thin wrappers around utils.checkpoint that encode the baseline
checkpoint schema: model_info, standard metrics, etc.

Usage:
    from utils.baseline_checkpoint import (
        save_baseline_checkpoint,
        load_baseline_checkpoint,
        load_baseline_for_eval,
    )

    # Save
    mgr = CheckpointManager("checkpoints", cfg,
                            monitor_metrics={"filtered": "epe_filtered",
                                             "single": "epe_single"})
    save_baseline_checkpoint(mgr, model, optimizer, scheduler, scaler,
                             epoch=10, global_step=320,
                             loss_out=loss_out, is_last=True)

    # Load for resume
    ckpt = load_baseline_checkpoint("path", model, optimizer, scheduler, scaler)

    # Load for eval / diffusion
    ckpt = load_baseline_for_eval("path", model)
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch

from utils.checkpoint import (
    save_checkpoint,
    load_checkpoint,
    load_model_weights_only,
)


# ═══════════════════════════════════════════════════════════════════════
# Model info helper
# ═══════════════════════════════════════════════════════════════════════

def _extract_model_info(cfg):
    """Extract a compact model_info dict from config for checkpoint embedding.

    This allows eval / diffusion scripts to reconstruct model architecture
    without needing the full config YAML.
    """
    g = cfg.get("geometry", {})
    cv = cfg.get("cost_volume", {})
    a = cfg.get("aggregation", {})
    f = cfg.get("feature", {})

    return {
        "max_disp":           g.get("max_disp"),
        "feature_scale":      g.get("feature_scale"),
        "num_groups":         cv.get("num_groups"),
        "aggregation_type":   a.get("type"),
        "base_channels":      a.get("base_channels"),
        "norm_type":          a.get("norm_type"),
        "feature_channels":   f.get("feature_channels"),
    }


# ═══════════════════════════════════════════════════════════════════════
# Save
# ═══════════════════════════════════════════════════════════════════════

def save_baseline_checkpoint(checkpoint_manager, model,
                              optimizer=None, scheduler=None, scaler=None,
                              epoch=None, global_step=None,
                              loss_out=None):
    """Save baseline checkpoints via a CheckpointManager.

    Call this once per validation cycle.  It will:
        - Always update baseline_last.pt (via mgr.save_last).
        - Conditionally update baseline_best_filtered.pt /
          baseline_best_single.pt if metrics improved.

    Args:
        checkpoint_manager:  CheckpointManager instance.
        model:               StereoBaseline model.
        optimizer / scheduler / scaler:  training state.
        epoch / global_step: training counters.
        loss_out:            DisparityLossOutput from the current val pass.

    The metrics dict is built from loss_out:
        {
            "total_loss":       ...,
            "loss_filtered":    ...,
            "loss_single":      ...,
            "epe_filtered":     ...,
            "epe_single":       ...,
            "valid_ratio_f":    ...,
            "valid_ratio_s":    ...,
        }
    """
    metrics = {}
    if loss_out is not None:
        metrics = {
            "total_loss":      float(loss_out.total_loss.item()),
            "loss_filtered":   float(loss_out.loss_filtered.item()),
            "loss_single":     float(loss_out.loss_single.item()),
            "epe_filtered":    float(loss_out.epe_filtered),
            "epe_single":      float(loss_out.epe_single),
            "valid_ratio_f":   float(loss_out.valid_ratio_f),
            "valid_ratio_s":   float(loss_out.valid_ratio_s),
        }

    extra = {
        "model_info": _extract_model_info(checkpoint_manager.cfg),
    }

    # Always update last
    checkpoint_manager.save_last(
        model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
        epoch=epoch, global_step=global_step,
        metrics=metrics, extra=extra,
    )

    # Conditionally update best(s)
    checkpoint_manager.save_best_if_needed(
        model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
        epoch=epoch, global_step=global_step,
        metrics=metrics, extra=extra,
    )


# ═══════════════════════════════════════════════════════════════════════
# Load — full resume
# ═══════════════════════════════════════════════════════════════════════

def load_baseline_checkpoint(path, model, optimizer=None, scheduler=None,
                              scaler=None, map_location="cpu"):
    """Load a baseline checkpoint and restore full training state.

    Returns a dict with keys:
        epoch, global_step, metrics, config, model_info, ...

    Usage (resume training):
        ckpt = load_baseline_checkpoint(
            "checkpoints/baseline_last.pt",
            model, optimizer, scheduler, scaler,
        )
        start_epoch = ckpt["epoch"] + 1
        best_metrics = ckpt.get("metrics", {})
    """
    ckpt = load_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        map_location=map_location,
        strict=True,
        load_optimizer=(optimizer is not None),
        load_scheduler=(scheduler is not None),
        load_scaler=(scaler is not None),
    )

    ckpt_type = ckpt.get("checkpoint_type", "unknown")
    if ckpt_type != "baseline":
        print(f"[WARNING] load_baseline_checkpoint: checkpoint_type='{ckpt_type}' "
              f"(expected 'baseline')")

    return ckpt


# ═══════════════════════════════════════════════════════════════════════
# Load — weights only (for eval / diffusion)
# ═══════════════════════════════════════════════════════════════════════

def load_baseline_for_eval(path, model, map_location="cpu", strict=True):
    """Load only model weights from a baseline checkpoint.

    For evaluation or as a frozen baseline in diffusion training.

    Returns the full checkpoint dict so callers can read metrics / config.

    Usage:
        model = build_stereo_baseline(cfg)
        ckpt = load_baseline_for_eval("checkpoints/baseline_best_filtered.pt", model)
        model.eval()
        # ckpt["metrics"]["epe_filtered"] → best EPE
    """
    ckpt = load_model_weights_only(path, model, map_location=map_location,
                                    strict=strict)

    ckpt_type = ckpt.get("checkpoint_type", "unknown")
    if ckpt_type != "baseline":
        print(f"[WARNING] load_baseline_for_eval: checkpoint_type='{ckpt_type}' "
              f"(expected 'baseline')")

    return ckpt


def load_baseline_for_diffusion(path, model, map_location="cpu"):
    """Load baseline weights and freeze them for diffusion training.

    Returns (model, baseline_ckpt) where model has requires_grad=False
    on all parameters.
    """
    ckpt = load_baseline_for_eval(path, model, map_location=map_location)
    for p in model.parameters():
        p.requires_grad = False
    print(f"[load_baseline_for_diffusion] Baseline frozen.  "
          f"Best EPE: {ckpt.get('metrics', {}).get('epe_filtered', 'N/A')}")
    return ckpt


# ═══════════════════════════════════════════════════════════════════════
# Self-test
# ═══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import tempfile

    from utils.config import build_config
    from utils.checkpoint import CheckpointManager
    from model.build_model import build_stereo_baseline
    from loss import DisparityLoss

    print("=" * 55)
    print("Baseline Checkpoint — Self Test")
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

    with tempfile.TemporaryDirectory() as tmpdir:
        # ── 1. Build model ──────────────────────────────────
        print("\n[1] Build model + loss ...")
        cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
        cfg = build_config(cfg_path)
        model = build_stereo_baseline(cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = DisparityLoss(lambda_single=cfg.loss.lambda_single)

        # ── 2. Dummy forward + loss ─────────────────────────
        print("[2] Dummy forward + loss ...")
        B, H, W = 2, 256, 512
        left = torch.randn(B, 3, H, W).clamp(0, 1)
        right = torch.randn(B, 1, H, W).clamp(0, 1)
        out = model(left, right)
        loss_out = loss_fn(
            out["disp_pred"],
            torch.randn(B, H, W).abs() * 20,
            torch.ones(B, H, W, dtype=torch.bool),
            torch.randn(B, H, W).abs() * 20,
            torch.ones(B, H, W, dtype=torch.bool),
        )

        # ── 3. Save via CheckpointManager ───────────────────
        print("[3] Save baseline checkpoints ...")
        ckpt_dir = os.path.join(tmpdir, "checkpoints")
        mgr = CheckpointManager(
            ckpt_dir, cfg,
            checkpoint_prefix="baseline",
            monitor_metrics={"filtered": "epe_filtered",
                             "single": "epe_single"},
        )
        mgr.save_config_snapshot()

        save_baseline_checkpoint(
            mgr, model, optimizer=optimizer,
            epoch=5, global_step=160, loss_out=loss_out,
        )

        check(os.path.exists(os.path.join(ckpt_dir, "baseline_last.pt")),
              "baseline_last.pt saved")
        check(os.path.exists(os.path.join(ckpt_dir, "baseline_best_filtered.pt")),
              "baseline_best_filtered.pt saved")
        check(os.path.exists(os.path.join(ckpt_dir, "best_metrics.json")),
              "best_metrics.json saved")

        # ── 4. Metadata inspection ──────────────────────────
        print("[4] Metadata inspection ...")
        from utils.checkpoint import get_checkpoint_metadata
        meta = get_checkpoint_metadata(
            os.path.join(ckpt_dir, "baseline_last.pt")
        )
        check(meta["checkpoint_type"] == "baseline",
              f"type: {meta['checkpoint_type']}")
        check("epe_filtered" in meta["metrics"],
              f"metrics has epe_filtered")
        check("model_info" in meta.get("extra", {}),
              f"extra has model_info")
        model_info = meta["extra"]["model_info"]
        check(model_info["max_disp"] == 192,
              f"model_info.max_disp = {model_info['max_disp']}")
        check(model_info["aggregation_type"] == "hourglass",
              f"model_info.aggregation_type = {model_info['aggregation_type']}")

        # ── 5. Load back (full resume) ──────────────────────
        print("[5] Load back (full resume) ...")
        model2 = build_stereo_baseline(cfg)
        opt2 = torch.optim.Adam(model2.parameters(), lr=0.999)
        ckpt_loaded = load_baseline_checkpoint(
            os.path.join(ckpt_dir, "baseline_last.pt"),
            model2, opt2,
        )
        check(ckpt_loaded["epoch"] == 5, f"epoch restored: {ckpt_loaded['epoch']}")
        check("epe_filtered" in ckpt_loaded["metrics"],
              "metrics have epe_filtered")
        # Forward after load should work
        model2.eval()
        with torch.no_grad():
            out2 = model2(left, right)
        check(out2["disp_pred"].shape == (B, H, W),
              f"forward after load OK: {tuple(out2['disp_pred'].shape)}")

        # ── 6. Load for eval ────────────────────────────────
        print("[6] Load for eval ...")
        model3 = build_stereo_baseline(cfg)
        ckpt3 = load_baseline_for_eval(
            os.path.join(ckpt_dir, "baseline_best_filtered.pt"), model3,
        )
        check("epe_filtered" in ckpt3.get("metrics", {}),
              "eval: metrics accessible")
        model3.eval()
        with torch.no_grad():
            out3 = model3(left, right)
        check(torch.isfinite(out3["disp_pred"]).all(),
              "eval: forward finite")

    total = passed + failed
    print(f"\n{'=' * 55}")
    print(f"Results: {passed}/{total} passed")
    if failed:
        print(f"         {failed} FAILED")
        sys.exit(1)
    else:
        print("All tests passed.")
    print("=" * 55)
