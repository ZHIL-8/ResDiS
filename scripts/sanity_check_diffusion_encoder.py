"""Sanity check: real data → baseline → target → diffusion forward noising.

Verifies ResidualDiffusionEncoder end-to-end with real stereo data.

Usage:
    python scripts/sanity_check_diffusion_encoder.py
    python scripts/sanity_check_diffusion_encoder.py --config config/baseline_hourglass.yaml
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
from model.diffusion.residual_target import ResidualTargetBuilder
from model.diffusion.diffusion_encoder import ResidualDiffusionEncoder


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


def save_mask(arr_bool, path):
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

    out_dir = os.path.join(_project_root, "outputs", "diffusion_encoder_sanity")
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 55)
    print("ResidualDiffusionEncoder — Sanity Check")
    print("=" * 55)

    # ── 1. Data ────────────────────────────────────────────
    print("\n[1] Building dataloaders + fetching one batch ...")
    train_loader, _ = build_dataloaders(cfg)
    batch = next(iter(train_loader))
    left = batch["left_rgb"]
    right = batch["right_nir"]
    disp_f = batch["disp_filtered"]
    valid_f = batch["valid_filtered"]
    sample_ids = batch["sample_id"]
    B, _, H, W = left.shape
    print(f"  Samples: {sample_ids}")
    print(f"  filtered valid: {valid_f.sum().item():,} / {valid_f.numel():,}  "
          f"({valid_f.sum().item()/valid_f.numel()*100:.1f}%)")

    # ── 2. Baseline ────────────────────────────────────────
    print("\n[2] Baseline forward ...")
    model = build_stereo_baseline(cfg)
    model.eval()
    with torch.no_grad():
        out = model(left, right)
    d0_low = out["disp_low"]
    print(f"  d0_low: {tuple(d0_low.shape)}")

    # ── 3. Residual target ─────────────────────────────────
    print("\n[3] Residual target ...")
    target_builder = ResidualTargetBuilder(
        feature_scale=cfg.geometry.feature_scale,
        residual_clip_range=cfg.get("residual_target", {}).get("residual_clip_range", 8.0),
    )
    with torch.no_grad():
        target = target_builder(disp_f, valid_f, d0_low)
    x0 = target["x0"]                         # [B, 1, Hf, Wf]
    valid_low = target["valid_low"]           # [B, Hf, Wf]
    residual = target["residual_low"]

    print(f"  x0:          shape={tuple(x0.shape)}  "
          f"[{x0.min():.4f}, {x0.max():.4f}]  mean={x0.mean():.4f}")
    print(f"  residual:    [{residual.min():.4f}, {residual.max():.4f}]  "
          f"mean={residual.mean():.4f}  std={residual.std():.4f}")
    print(f"  valid_ratio: {target['valid_low_ratio']:.4f}")

    # ── 4. Diffusion encoder ───────────────────────────────
    print("\n[4] Diffusion forward noising ...")
    enc = ResidualDiffusionEncoder(
        num_timesteps=cfg.get("diffusion_encoder", {}).get("num_timesteps", 1000),
        beta_schedule=cfg.get("diffusion_encoder", {}).get("beta_schedule", "cosine"),
        debug=True,
    )

    batch_out = enc.prepare_training_noisy_residual(x0, valid_low)
    x_t = batch_out["x_t"]
    noise = batch_out["noise"]
    timesteps = batch_out["timesteps"]

    print(f"\n  x_t:        [{x_t.min():.4f}, {x_t.max():.4f}]  "
          f"mean={x_t.mean():.4f}  std={x_t.std():.4f}")
    print(f"  noise:      mean={noise.mean():.4f}  std={noise.std():.4f}")
    print(f"  timesteps:  [{timesteps.min().item()}, {timesteps.max().item()}]")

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

    check(torch.isfinite(x_t).all(), "x_t all finite")
    check(torch.isfinite(noise).all(), "noise all finite")
    check(x_t.shape == x0.shape, f"x_t shape == x0 shape")
    check(noise.shape == x0.shape, "noise shape == x0 shape")

    # ── 6. Verify round-trip: predict_x0_from_epsilon ──────
    print("\n[6] Round-trip verification (eps_pred = true noise) ...")
    x0_pred = enc.predict_x0_from_epsilon(x_t, timesteps, noise)
    diff = (x0_pred - x0).abs()
    # Masked diff
    if valid_low.any():
        v4d = valid_low.unsqueeze(1)
        diff_masked = diff[v4d]
        mean_diff = diff_masked.mean().item()
        max_diff = diff_masked.max().item()
        print(f"  masked |x0_pred - x0|: mean={mean_diff:.6f}, max={max_diff:.6f}")
        check(mean_diff < 1e-3,
              f"round-trip recovery: mean|diff|={mean_diff:.2e} < 1e-3")
    else:
        print("  no valid pixels — skipping masked check")

    # ── 7. Visualisations ──────────────────────────────────
    print(f"\n[7] Saving visualisations to {out_dir}/ ...")
    sample_idx = 0
    stem = sample_ids[sample_idx]

    vis_maps = [
        ("x0",          _to_np(x0[sample_idx, 0]),           (-1, 1)),
        ("residual",    _to_np(residual[sample_idx]),        None),
        ("x_t",         _to_np(x_t[sample_idx, 0]),          None),
        ("noise",       _to_np(noise[sample_idx, 0]),        None),
        ("x0_pred_diff", _to_np((x0_pred - x0).abs()[sample_idx, 0]), (0, 0.01)),
    ]

    for name, arr, vrange in vis_maps:
        fname = f"{stem}_{name}.png"
        if vrange:
            save_heatmap(arr, os.path.join(out_dir, fname), vmin=vrange[0], vmax=vrange[1])
        else:
            save_heatmap(arr, os.path.join(out_dir, fname))
        print(f"  saved: {fname}")

    save_mask(_to_np(valid_low[sample_idx]),
              os.path.join(out_dir, f"{stem}_valid_low.png"))
    print(f"  saved: {stem}_valid_low.png")

    total = passed + failed
    print(f"\n{'=' * 55}")
    print(f"Results: {passed}/{total} checks passed")
    if failed:
        print(f"         {failed} FAILED")
    else:
        print("Sanity check passed — ResidualDiffusionEncoder works with real data.")
    print("=" * 55)


if __name__ == '__main__':
    main()
