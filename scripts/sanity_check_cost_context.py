"""Sanity check: real batch → StereoBaseline → CostContextBuilder.

Verifies that the context builder works end-to-end with real data.

Usage:
    python scripts/sanity_check_cost_context.py
    python scripts/sanity_check_cost_context.py --config config/baseline_hourglass.yaml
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
from model.diffusion.build_context import build_cost_context_builder
from model.diffusion.cost_context import (
    compute_probability_statistics,
    normalize_probability_statistics,
)


# ── Visualisation ───────────────────────────────────────

def save_heatmap(arr_2d, path, vmin=None, vmax=None):
    """Float 2-D array → INFERNO heatmap PNG."""
    if vmin is None:
        vmin, vmax = arr_2d.min(), arr_2d.max()
    if vmax - vmin < 1e-8:
        norm = np.zeros_like(arr_2d, dtype=np.uint8)
    else:
        clamped = np.clip(arr_2d, vmin, vmax)
        norm = ((clamped - vmin) / (vmax - vmin) * 255).astype(np.uint8)
    cv2.imwrite(path, cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO))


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

    out_dir = os.path.join(_project_root, "outputs", "cost_context_sanity")
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 55)
    print("CostContextBuilder — Sanity Check")
    print("=" * 55)

    # ── 1. Data ────────────────────────────────────────────
    print("\n[1] Building dataloaders + fetching one batch ...")
    train_loader, _ = build_dataloaders(cfg)
    batch = next(iter(train_loader))
    left = batch["left_rgb"]
    right = batch["right_nir"]
    sample_ids = batch["sample_id"]
    print(f"  Samples: {sample_ids}")
    print(f"  left_rgb: {tuple(left.shape)}")

    # ── 2. Baseline forward ────────────────────────────────
    print("\n[2] Baseline forward ...")
    model = build_stereo_baseline(cfg)
    model.eval()
    with torch.no_grad():
        out = model(left, right)

    prob = out["prob"]                # [B, D, Hf, Wf]
    disp_low = out["disp_low"]        # [B, Hf, Wf]
    F_L = out["F_L"]                  # [B, 64, Hf, Wf]
    cost = out["cost"]                # [B, D, Hf, Wf]
    F_R = out["F_R"]                  # [B, 64, Hf, Wf]

    B, D, Hf, Wf = prob.shape
    print(f"  prob:      {tuple(prob.shape)}")
    print(f"  disp_low:  {tuple(disp_low.shape)}")
    print(f"  F_L:       {tuple(F_L.shape)}")
    print(f"  cost:      {tuple(cost.shape)}")
    print(f"  F_R:       {tuple(F_R.shape)}")

    # ── 3. Probability statistics ──────────────────────────
    print("\n[3] Computing probability statistics ...")
    stats = compute_probability_statistics(prob)
    norm_stats = normalize_probability_statistics(stats, D)

    for key in ["entropy", "variance", "max_prob", "top1_top2_margin"]:
        v = stats[key]
        print(f"  {key:<20s}  min={v.min().item():.4f}  max={v.max().item():.4f}  "
              f"mean={v.mean().item():.4f}")

    # ── 4. CostContextBuilder ──────────────────────────────
    print("\n[4] Building CostContextBuilder ...")
    ctx_builder = build_cost_context_builder(cfg)
    ctx_builder.debug = True
    with torch.no_grad():
        context = ctx_builder(prob, disp_low, F_L)
    ctx_builder.debug = False

    print(f"\n  context shape: {tuple(context.shape)}")
    e = torch.tensor(cfg.cost_context.get("feature_context_channels", 16))
    expected_C = 6 + 1 + int(16 if cfg.cost_context.use_feature_context else 0)
    print(f"  expected C_ctx: {expected_C}")
    print(f"  C_ctx match: {context.shape[1] == expected_C}")
    print(f"  context min/max/mean/std: "
          f"{context.min().item():.4f} / {context.max().item():.4f} / "
          f"{context.mean().item():.4f} / {context.std().item():.4f}")

    # ── 5. Sanity checks ───────────────────────────────────
    print("\n[5] Sanity checks ...")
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

    check(torch.isfinite(context).all(), "context all finite")
    check(context.shape[2:] == disp_low.shape[1:],
          f"context spatial {tuple(context.shape[2:])} == "
          f"disp_low {tuple(disp_low.shape[1:])}")
    check(context.shape[1] == expected_C,
          f"C_ctx == {expected_C} (got {context.shape[1]})")

    # ── 6. Save visualisations ─────────────────────────────
    print(f"\n[6] Saving visualisations to {out_dir}/ ...")

    sample_idx = 0
    stem = sample_ids[sample_idx]

    viz_maps = {
        "entropy":            norm_stats["entropy_norm"][sample_idx, 0],
        "max_prob":           norm_stats["max_prob"][sample_idx, 0],
        "variance":           norm_stats["variance_norm"][sample_idx, 0],
        "top1_top2_margin":   norm_stats["top1_top2_margin"][sample_idx, 0],
        "d0_low_norm":        disp_low[sample_idx] / max(D - 1, 1),
        "expected_disp_norm": norm_stats["expected_disp_norm"][sample_idx, 0],
    }

    for name, tensor in viz_maps.items():
        fname = f"{stem}_{name}.png"
        save_heatmap(_to_np(tensor), os.path.join(out_dir, fname))
        print(f"  saved: {fname}")

    total = passed + failed
    print(f"\n{'=' * 55}")
    print(f"Results: {passed}/{total} checks passed")
    if failed:
        print(f"         {failed} FAILED")
    else:
        print("Sanity check passed — CostContextBuilder works with real data.")
    print("=" * 55)


if __name__ == '__main__':
    main()
