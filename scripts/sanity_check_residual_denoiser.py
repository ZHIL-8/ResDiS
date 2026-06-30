"""Sanity check: full diffusion denoiser pipeline with real data.

Usage:
    python scripts/sanity_check_residual_denoiser.py
    python scripts/sanity_check_residual_denoiser.py --config config/baseline_hourglass.yaml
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
from model.diffusion.residual_target import (
    ResidualTargetBuilder,
    summarize_residual_target,
)
from model.diffusion.diffusion_encoder import ResidualDiffusionEncoder
from model.diffusion.residual_denoiser import build_residual_denoiser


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

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = os.path.join(_project_root, "outputs", "residual_denoiser_sanity")
    os.makedirs(out_dir, exist_ok=True)

    R = cfg.get("residual_target", {}).get("residual_clip_range", 8.0)
    T = cfg.get("diffusion_encoder", {}).get("num_timesteps", 1000)

    print("=" * 55)
    print("ResidualDenoiser — Full Pipeline Sanity Check")
    print("=" * 55)
    print(f"Device:      {device}")
    print(f"Clip range:  {R}")
    print(f"Timesteps:   {T}")

    # ── 1. Data ────────────────────────────────────────────
    print("\n[1] Data ...")
    train_loader, _ = build_dataloaders(cfg)
    batch = next(iter(train_loader))
    sample_ids = batch["sample_id"]

    print(f"  Sample: {sample_ids}")
    print(f"  left_rgb: {tuple(batch['left_rgb'].shape)}")

    # ── 2. Baseline ────────────────────────────────────────
    print("\n[2] Baseline forward ...")
    model = build_stereo_baseline(cfg)
    model.to(device)
    model.eval()

    with torch.no_grad():
        out = model(batch["left_rgb"].to(device),
                    batch["right_nir"].to(device))

    prob = out["prob"]
    disp_low = out["disp_low"]
    F_L = out["F_L"]
    print(f"  disp_low: {tuple(disp_low.shape)}")
    print(f"  prob:     {tuple(prob.shape)}")
    print(f"  F_L:      {tuple(F_L.shape)}")

    # ── 3. Context ─────────────────────────────────────────
    print("\n[3] CostContextBuilder ...")
    ctx_builder = build_cost_context_builder(cfg)
    with torch.no_grad():
        context = ctx_builder(prob, disp_low, F_L)
    print(f"  context:  {tuple(context.shape)}")

    # ── 4. Residual target ─────────────────────────────────
    print("\n[4] Residual target ...")
    target_builder = ResidualTargetBuilder(
        feature_scale=cfg.geometry.feature_scale,
        residual_clip_range=R,
    )
    disp_f = batch["disp_filtered"].to(device)
    valid_f = batch["valid_filtered"].to(device)

    with torch.no_grad():
        target = target_builder(disp_f, valid_f, disp_low)

    x0 = target["x0"]
    valid_low = target["valid_low"]
    residual_low = target["residual_low"]

    summary = summarize_residual_target(target)
    print(f"  x0:          {tuple(x0.shape)}")
    print(f"  residual mean/median: {summary['abs_residual_mean']:.2f} / "
          f"{summary['abs_residual_median']:.2f} feat px")
    print(f"  valid_ratio: {summary['valid_low_ratio']:.4f}")

    # ── 5. Diffusion encoder ───────────────────────────────
    print(f"\n[5] Diffusion encoder ...")
    enc = ResidualDiffusionEncoder(
        num_timesteps=T,
        beta_schedule=cfg.get("diffusion_encoder", {}).get("beta_schedule", "cosine"),
    )
    enc.to(device)

    batch_out = enc.prepare_training_noisy_residual(x0, valid_low)
    x_t = batch_out["x_t"]
    noise = batch_out["noise"]
    timesteps = batch_out["timesteps"]
    valid_low_4d = batch_out["valid_mask_low"]

    print(f"  x_t:        {tuple(x_t.shape)}  "
          f"mean={x_t.mean():.4f}  std={x_t.std():.4f}")
    print(f"  noise:      mean={noise.mean():.4f}  std={noise.std():.4f}")
    print(f"  timesteps:  [{timesteps.min().item()}, {timesteps.max().item()}]")

    # ── 6. Denoiser ────────────────────────────────────────
    print(f"\n[6] Denoiser forward ...")
    unet = build_residual_denoiser(cfg)
    unet.to(device)
    unet.train()

    eps_pred = unet(x_t, timesteps, context, disp_low)
    print(f"  eps_pred:   {tuple(eps_pred.shape)}  "
          f"mean={eps_pred.mean():.4f}  std={eps_pred.std():.4f}")

    # ── 7. Temporary masked MSE loss ──────────────────────
    print(f"\n[7] Temporary masked MSE loss ...")
    diff = (eps_pred - noise).pow(2)                     # [B, 1, Hf, Wf]
    if valid_low_4d is not None and valid_low_4d.any():
        masked_diff = diff[valid_low_4d]
        loss = masked_diff.mean()
        n_px = valid_low_4d.sum().item()
        print(f"  loss (masked MSE): {loss.item():.4f}  "
              f"(over {n_px:,} valid px)")
    else:
        loss = diff.mean()
        print(f"  loss (unmasked MSE): {loss.item():.4f}")

    # ── 8. Backward ────────────────────────────────────────
    print(f"\n[8] Backward ...")
    unet.zero_grad()
    loss.backward()

    grad_ok = all(p.grad is not None for p in unet.parameters())
    print(f"  all params have grad: {grad_ok}")

    if device.type == "cuda":
        mem = torch.cuda.max_memory_allocated() / 1024**3
        print(f"  GPU peak memory: {mem:.2f} GB")

    # ── 9. Sanity checks ───────────────────────────────────
    print(f"\n[9] Sanity checks ...")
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

    check(eps_pred.shape == x_t.shape,
          f"eps_pred shape == x_t shape")
    check(torch.isfinite(eps_pred).all(), "eps_pred finite")
    check(torch.isfinite(loss).item(), "loss finite")
    check(grad_ok, "backward: all params have grad")

    # ── 10. Visualisations ─────────────────────────────────
    print(f"\n[10] Visualisations → {out_dir}/ ...")
    si = 0
    stem = sample_ids[si]

    maps = [
        ("x0",           x0[si, 0],             (-1, 1)),
        ("residual",     residual_low[si],       None),
        ("x_t",          x_t[si, 0],             None),
        ("noise",        noise[si, 0],           None),
        ("eps_pred",     eps_pred[si, 0],        None),
        ("abs_diff",     (eps_pred - noise).abs()[si, 0], None),
    ]
    for name, tensor, vrange in maps:
        arr = _to_np(tensor)
        fname = f"{stem}_{name}.png"
        save_heatmap(arr, os.path.join(out_dir, fname),
                     vmin=vrange[0] if vrange else None,
                     vmax=vrange[1] if vrange else None)
        print(f"  saved: {fname}")

    save_mask(_to_np(valid_low[si]),
              os.path.join(out_dir, f"{stem}_valid_low.png"))
    print(f"  saved: {stem}_valid_low.png")

    total = passed + failed
    print(f"\n{'=' * 55}")
    print(f"Results: {passed}/{total} checks passed")
    if failed:
        print(f"         {failed} FAILED")
    else:
        print("Sanity check passed — full diffusion denoiser pipeline works.")
    print("=" * 55)


if __name__ == '__main__':
    main()
