"""Sanity check: real dataloader batch → StereoBaseline → DisparityLoss.

Loads one batch via config-driven dataloader, runs the full baseline forward,
computes dual-supervision loss, prints all shapes/stats, and verifies gradients.

Usage:
    python scripts/sanity_check_baseline_batch.py
    python scripts/sanity_check_baseline_batch.py --config config/baseline_hourglass.yaml
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch

from utils.config import build_config, save_config
from data.build_dataloader import build_dataloaders
from model.build_model import build_stereo_baseline
from loss import build_disparity_loss


def print_core_config(cfg):
    """Print key config values for logging."""
    g = cfg.geometry
    d = cfg.dataset
    a = cfg.aggregation
    t = cfg.train
    l = cfg.loss
    print(f"  max_disp:          {g.max_disp}")
    print(f"  feature_scale:     {g.feature_scale}")
    print(f"  batch_size:        {t.batch_size}")
    print(f"  crop_size:         {d.crop_height} × {d.crop_width}")
    print(f"  lambda_single:     {l.lambda_single}")
    print(f"  aggregation:       {a.type}, base_channels={a.base_channels}")
    print(f"  norm_type:         {a.norm_type}")


def main():
    # ── Parse CLI ───────────────────────────────────────────
    config_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cli_args = []
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--config" and i + 1 < len(args):
            config_path = args[i + 1]
            i += 2
        else:
            cli_args.append(args[i])
            i += 1
    if not os.path.isabs(config_path):
        config_path = os.path.join(_project_root, config_path)

    # ── Load config ─────────────────────────────────────────
    cfg = build_config(config_path, cli_args=cli_args or None)

    print("=" * 55)
    print("Baseline Batch Sanity Check")
    print("=" * 55)
    print_core_config(cfg)

    # ── Save config ─────────────────────────────────────────
    out_dir = os.path.join(_project_root, cfg.experiment.output_dir,
                           cfg.experiment.name)
    save_config(cfg, os.path.join(out_dir, "config_used.yaml"))

    # ── 1. DataLoader ───────────────────────────────────────
    print("\n[1] Building dataloaders ...")
    train_loader, _ = build_dataloaders(cfg)

    print(f"\n[2] Fetching one batch ...")
    batch = next(iter(train_loader))

    left_rgb       = batch['left_rgb']
    right_nir      = batch['right_nir']
    disp_filtered  = batch['disp_filtered']
    valid_filtered = batch['valid_filtered']
    disp_single    = batch['disp_single']
    valid_single   = batch['valid_single']
    sample_ids     = batch['sample_id']

    B, _, H, W = left_rgb.shape
    fs = cfg.geometry.feature_scale

    print(f"  Samples: {sample_ids}")
    print(f"  left_rgb:         {tuple(left_rgb.shape)}   "
          f"[{left_rgb.min():.3f}, {left_rgb.max():.3f}]")
    print(f"  right_nir:        {tuple(right_nir.shape)}   "
          f"[{right_nir.min():.3f}, {right_nir.max():.3f}]")
    print(f"  disp_filtered:    {tuple(disp_filtered.shape)}   "
          f"valid={valid_filtered.sum().item():,}/{valid_filtered.numel():,}")
    print(f"  disp_single:      {tuple(disp_single.shape)}   "
          f"valid={valid_single.sum().item():,}/{valid_single.numel():,}")

    assert left_rgb.shape[1] == 3, f"left_rgb channel != 3"
    assert right_nir.shape[1] == 1, f"right_nir channel != 1"
    assert valid_filtered.dtype == torch.bool
    assert valid_single.dtype == torch.bool
    print("  [OK] input dtypes and channels correct")

    # ── 2. Build model ──────────────────────────────────────
    print("\n[3] Building StereoBaseline ...")
    model = build_stereo_baseline(cfg)
    model.train()

    # ── 3. Forward ──────────────────────────────────────────
    print(f"\n[4] Forward pass ...")
    out = model(left_rgb, right_nir)

    disp_pred = out["disp_pred"]
    D_feat = cfg.geometry.max_disp // fs
    Hf, Wf = H // fs, W // fs

    print(f"\n{'─' * 55}")
    print("Intermediate tensor shapes")
    print(f"{'─' * 55}")
    print(f"  Input:               H={H}, W={W}")
    print(f"  Feature map:         Hf={Hf}, Wf={Wf}, D_feat={D_feat}")
    for key in ["F_L", "F_R", "gwc_volume", "cost", "prob", "disp_low", "disp_pred"]:
        print(f"  {key:<20s} {tuple(out[key].shape)}")

    # ── 4. Disp stats ───────────────────────────────────────
    print(f"\n{'─' * 55}")
    print("disp_pred statistics")
    print(f"{'─' * 55}")
    print(f"  min={disp_pred.min().item():.4f}  max={disp_pred.max().item():.4f}  "
          f"mean={disp_pred.mean().item():.4f}  std={disp_pred.std().item():.4f}")

    vf = valid_filtered
    print(f"\n  GT (filtered): valid={vf.sum().item():,}/{vf.numel():,}")
    if vf.sum() > 0:
        print(f"  min={disp_filtered[vf].min().item():.2f}  "
              f"max={disp_filtered[vf].max().item():.2f}  "
              f"mean={disp_filtered[vf].mean().item():.2f}")

    # ── 5. Loss ─────────────────────────────────────────────
    print(f"\n[5] Computing dual-supervision loss ...")
    loss_fn = build_disparity_loss(cfg)
    loss_out = loss_fn(disp_pred, disp_filtered, valid_filtered,
                       disp_single, valid_single)

    print(f"  total_loss:        {loss_out.total_loss.item():.6f}")
    print(f"  loss_filtered:     {loss_out.loss_filtered.item():.6f}")
    print(f"  loss_single:       {loss_out.loss_single.item():.6f}")
    print(f"  epe_filtered:      {loss_out.epe_filtered:.4f} px")
    print(f"  epe_single:        {loss_out.epe_single:.4f} px")
    print(f"  valid_ratio_f:     {loss_out.valid_ratio_f * 100:.1f} %")
    print(f"  valid_ratio_s:     {loss_out.valid_ratio_s * 100:.1f} %")

    # ── 6. Finite check ─────────────────────────────────────
    print(f"\n[6] Finite check ...")
    finite_ok = torch.isfinite(loss_out.total_loss).item()
    print(f"  total_loss finite: {finite_ok}")

    all_finite = all(torch.isfinite(t).all().item() for t in out.values())
    print(f"  All intermediate tensors finite: {all_finite}")

    if not finite_ok:
        print("\n  *** Loss is not finite ***")
        return

    # ── 7. Backward ─────────────────────────────────────────
    print(f"\n[7] Backward pass ...")
    model.zero_grad()
    loss_out.total_loss.backward()

    for mod_name, mod in [("feature_extractor", model.feature_extractor),
                           ("cost_aggregation",  model.cost_aggregation)]:
        params = list(mod.parameters())
        n_grad = sum(1 for p in params if p.grad is not None)
        ok = n_grad == len(params)
        status = "OK" if ok else f"WARNING: {n_grad}/{len(params)}"
        print(f"  {mod_name}: {status} params have grad")

    grad_finite = all(
        p.grad is None or torch.isfinite(p.grad).all()
        for p in model.parameters()
    )
    print(f"  All gradients finite: {grad_finite}")

    # ── Summary ──────────────────────────────────────────────
    print(f"\n{'=' * 55}")
    print("Sanity check complete.")
    if finite_ok and grad_finite:
        print("All checks passed — baseline pipeline is working.")
    else:
        print("Some checks failed — see warnings above.")
    print("=" * 55)


if __name__ == '__main__':
    main()
