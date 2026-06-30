"""Sanity check: real batch → StereoBaseline → ResidualTargetBuilder.

Verifies that residual target construction works end-to-end with real data.

Usage:
    python scripts/sanity_check_residual_target.py
    python scripts/sanity_check_residual_target.py --config config/baseline_hourglass.yaml
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import cv2
import numpy as np
import torch

from utils.config import build_config
from data.build_dataloader import build_dataloaders
from model.build_model import build_stereo_baseline
from model.diffusion.residual_target import (
    ResidualTargetBuilder,
    build_residual_target_builder,
    summarize_residual_target,
)


# ── Visualisation ───────────────────────────────────────

def save_heatmap(arr_2d, path, vmin=None, vmax=None):
    if vmin is None:
        vmin, vmax = arr_2d.min(), arr_2d.max()
    if vmax - vmin < 1e-8:
        norm = np.zeros_like(arr_2d, dtype=np.uint8)
    else:
        clamped = np.clip(arr_2d, vmin, vmax)
        norm = ((clamped - vmin) / (vmax - vmin) * 255).astype(np.uint8)
    cv2.imwrite(path, cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO))


def save_mask_heatmap(arr_bool, path):
    """Bool mask → green/black heatmap."""
    bgr = np.zeros((*arr_bool.shape, 3), dtype=np.uint8)
    bgr[arr_bool] = (0, 255, 0)
    cv2.imwrite(path, bgr)


def _to_np(t):
    return t.detach().cpu().numpy()


# ── Main ────────────────────────────────────────────────

def main():
    config_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cli_args = []

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--config" and i + 1 < len(args):
            config_path = args[i + 1]; i += 2
        else:
            cli_args.append(args[i]); i += 1

    if not os.path.isabs(config_path):
        config_path = os.path.join(_project_root, config_path)

    cfg = build_config(config_path, cli_args=cli_args or None)

    out_dir = os.path.join(_project_root, "outputs", "residual_target_sanity")
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 55)
    print("ResidualTargetBuilder — Sanity Check")
    print("=" * 55)

    rt_cfg = cfg.get("residual_target", {})
    R = rt_cfg.get("residual_clip_range", 8.0)
    mvr = rt_cfg.get("min_valid_ratio", 0.25)
    print(f"residual_clip_range: {R}")
    print(f"min_valid_ratio:     {mvr}")

    # ── 1. Data ────────────────────────────────────────────
    print("\n[1] Building dataloaders + fetching one batch ...")
    train_loader, _ = build_dataloaders(cfg)
    batch = next(iter(train_loader))

    left = batch["left_rgb"]
    right = batch["right_nir"]
    disp_f = batch["disp_filtered"]
    valid_f = batch["valid_filtered"]
    disp_s = batch["disp_single"]
    valid_s = batch["valid_single"]
    sample_ids = batch["sample_id"]

    B, _, H, W = left.shape
    print(f"  Samples: {sample_ids}")
    print(f"  image: {H}x{W}")
    print(f"  filtered valid: {valid_f.sum().item():,} / {valid_f.numel():,}  "
          f"({valid_f.sum().item()/valid_f.numel()*100:.1f}%)")
    print(f"  single valid:   {valid_s.sum().item():,} / {valid_s.numel():,}  "
          f"({valid_s.sum().item()/valid_s.numel()*100:.1f}%)")

    # ── 2. Baseline forward ────────────────────────────────
    print("\n[2] Baseline forward ...")
    model = build_stereo_baseline(cfg)
    model.eval()
    with torch.no_grad():
        out = model(left, right)
    d0_low = out["disp_low"]
    print(f"  d0_low: {tuple(d0_low.shape)}  "
          f"[{d0_low.min():.2f}, {d0_low.max():.2f}]")

    # ── 3. Residual target ─────────────────────────────────
    print("\n[3] Building residual target ...")
    builder = build_residual_target_builder(cfg)
    builder.debug = True
    with torch.no_grad():
        target = builder(disp_f, valid_f, d0_low, disp_s, valid_s)
    builder.debug = False

    # ── 4. Summary statistics ──────────────────────────────
    summary = summarize_residual_target(target)
    print(f"\n[4] Residual target summary:")
    print(f"  valid_low_ratio:     {summary['valid_low_ratio']:.4f}")
    print(f"  clip_ratio:          {summary['clip_ratio']:.4f}")
    print(f"  abs_residual_mean:   {summary['abs_residual_mean']:.4f}")
    print(f"  abs_residual_median: {summary['abs_residual_median']:.4f}")
    print(f"  abs_residual_p90:    {summary['abs_residual_p90']:.4f}")
    print(f"  abs_residual_p95:    {summary['abs_residual_p95']:.4f}")
    print(f"  abs_residual_p99:    {summary['abs_residual_p99']:.4f}")
    print(f"  x0_min:  {summary['x0_min']:.4f}  x0_max:  {summary['x0_max']:.4f}")
    print(f"  x0_mean: {summary['x0_mean']:.4f}  x0_std:  {summary['x0_std']:.4f}")

    # ── 5. Warnings ────────────────────────────────────────
    warnings = []
    if summary["clip_ratio"] > 0.1:
        warnings.append(
            f"clip_ratio = {summary['clip_ratio']:.2%} (> 10%). "
            f"R={R} may be too small, or baseline d0 is poor. "
            f"Consider increasing residual_clip_range."
        )
    if summary["valid_low_ratio"] < 0.01:
        warnings.append(
            f"valid_low_ratio = {summary['valid_low_ratio']:.2%} (< 1%). "
            f"min_valid_ratio={mvr} may be too high, or labels are too sparse. "
            f"Consider lowering min_valid_ratio."
        )
    if warnings:
        print(f"\n  *** WARNINGS ***")
        for w in warnings:
            print(f"  - {w}")

    # ── 6. Save visualisations ─────────────────────────────
    print(f"\n[6] Saving visualisations to {out_dir}/ ...")

    sample_idx = 0
    stem = sample_ids[sample_idx]

    maps = [
        ("d0_low",         d0_low[sample_idx],                                   None),
        ("disp_gt_low",    target["disp_gt_low"][sample_idx],                    None),
        ("residual_low",   target["residual_low"][sample_idx],                   None),
        ("abs_residual",   target["residual_low"][sample_idx].abs(),             None),
        ("x0",             target["x0"][sample_idx, 0],                          (-1, 1)),
    ]

    for name, tensor, vrange in maps:
        arr = _to_np(tensor)
        fname = f"{stem}_{name}.png"
        if vrange is not None:
            save_heatmap(arr, os.path.join(out_dir, fname), vmin=vrange[0], vmax=vrange[1])
        else:
            save_heatmap(arr, os.path.join(out_dir, fname))
        print(f"  saved: {fname}")

    # Masks
    save_mask_heatmap(_to_np(target["valid_low"][sample_idx]),
                      os.path.join(out_dir, f"{stem}_valid_low.png"))
    save_mask_heatmap(_to_np(target["clip_mask"][sample_idx]),
                      os.path.join(out_dir, f"{stem}_clip_mask.png"))
    print(f"  saved: {stem}_valid_low.png")
    print(f"  saved: {stem}_clip_mask.png")

    # ── Summary ─────────────────────────────────────────────
    print(f"\n{'=' * 55}")
    if warnings:
        print("Sanity check completed with warnings (see above).")
    else:
        print("Sanity check passed — ResidualTargetBuilder works with real data.")
    print("=" * 55)


if __name__ == '__main__':
    main()
