"""Sanity check: ResidualDiffusionStereo with real data.

Tests all three training modes (baseline / diffusion_frozen / joint)
with a real dataloader batch, prints per-mode stats, runs backward,
and saves visualizations.

Usage:
    python scripts/sanity_check_residual_diffusion_stereo.py
    python scripts/sanity_check_residual_diffusion_stereo.py --config config/baseline_hourglass.yaml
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
from model.build_model import build_residual_diffusion_stereo
from model.residual_diffusion_stereo import count_parameters
from loss import build_disparity_loss


# ============================================================
# Visualisation helpers
# ============================================================

def save_heatmap(arr_2d, path, vmin=None, vmax=None):
    if vmin is None:
        vmin, vmax = arr_2d.min(), arr_2d.max()
    if vmax - vmin < 1e-8:
        norm = np.zeros_like(arr_2d, dtype=np.uint8)
    else:
        clamped = np.clip(arr_2d, vmin, vmax)
        norm = ((clamped - vmin) / (vmax - vmin) * 255).astype(np.uint8)
    cv2.imwrite(path, cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO))


def save_image(arr_3ch_hwc, path):
    if arr_3ch_hwc.dtype != np.uint8:
        arr_3ch_hwc = (np.clip(arr_3ch_hwc, 0, 1) * 255).astype(np.uint8)
    if arr_3ch_hwc.shape[2] == 3:
        arr_3ch_hwc = cv2.cvtColor(arr_3ch_hwc, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, arr_3ch_hwc)


def save_mask(arr_bool, path):
    bgr = np.zeros((*arr_bool.shape, 3), dtype=np.uint8)
    bgr[arr_bool] = (0, 255, 0)
    cv2.imwrite(path, bgr)


def _to_np(t):
    return t.detach().cpu().numpy()


def _pt(name, t):
    """Print shape + range."""
    v = t.float()
    print(f"  {name:20s}  shape={tuple(t.shape)}  "
          f"min={v.min():.1f}  max={v.max():.1f}  "
          f"mean={v.mean():.1f}  std={v.std():.1f}")


def _print_trainable(model):
    bs_tot, bs_tr = count_parameters(model.baseline)
    rf_tot, rf_tr = 0, 0
    if model.refiner is not None:
        rf_tot, rf_tr = count_parameters(model.refiner)
    print(f"  baseline:  total={bs_tot:,}  trainable={bs_tr:,}")
    print(f"  refiner:   total={rf_tot:,}  trainable={rf_tr:,}")


# ============================================================
# Main
# ============================================================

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
    out_dir = os.path.join(_project_root, "outputs", "resdis_sanity")
    os.makedirs(out_dir, exist_ok=True)

    fs = cfg.geometry.feature_scale
    Hf, Wf = 256 // fs, 512 // fs

    print("=" * 55)
    print("ResidualDiffusionStereo -- Full Pipeline Sanity Check")
    print("=" * 55)
    print(f"Device:      {device}")
    print(f"Feat scale:  {fs}")

    # ── 1. Data ────────────────────────────────────────────
    print("\n[1] Data ...")
    train_loader, _ = build_dataloaders(cfg)
    batch = next(iter(train_loader))
    sample_ids = batch["sample_id"]

    print(f"  Sample: {sample_ids}")
    print(f"  left_rgb:        {tuple(batch['left_rgb'].shape)}")
    print(f"  right_nir:       {tuple(batch['right_nir'].shape)}")
    print(f"  disp_filtered:   {tuple(batch['disp_filtered'].shape)}")
    n_valid_f = batch["valid_filtered"].sum().item()
    print(f"  valid_filtered:  {n_valid_f:,} px  "
          f"({n_valid_f / batch['valid_filtered'].numel() * 100:.1f}%)")

    # Move to device
    left = batch["left_rgb"].to(device)
    right = batch["right_nir"].to(device)
    disp_f = batch["disp_filtered"].to(device)
    valid_f = batch["valid_filtered"].to(device)
    disp_s = batch["disp_single"].to(device)
    valid_s = batch["valid_single"].to(device)

    # ── 2. Build ResidualDiffusionStereo ──────────────────
    print("\n[2] Building ResidualDiffusionStereo ...")
    model = build_residual_diffusion_stereo(cfg)
    model.to(device)

    loss_fn = build_disparity_loss(cfg)

    # ══════════════════════════════════════════════════════
    # 3. Mode: baseline
    # ══════════════════════════════════════════════════════

    print(f"\n{'=' * 55}")
    print("[3] Mode: baseline")
    print("=" * 55)

    model.set_stage("baseline")
    _print_trainable(model)

    model.eval()
    with torch.no_grad():
        out_b = model(batch)

    d0 = out_b["d0"]
    _pt("d0", d0)
    _pt("d0_low", out_b["d0_low"])

    with torch.no_grad():
        loss_d0_b = loss_fn(d0, disp_f, valid_f, disp_s, valid_s)
    print(f"  d0 epe_filtered:     {loss_d0_b.epe_filtered:.4f} px")
    print(f"  d0 epe_single:       {loss_d0_b.epe_single:.4f} px")
    print(f"  d0 total_loss:       {loss_d0_b.total_loss.item():.6f}")

    # ══════════════════════════════════════════════════════
    # 4. Mode: diffusion_frozen
    # ══════════════════════════════════════════════════════

    print(f"\n{'=' * 55}")
    print("[4] Mode: diffusion_frozen")
    print("=" * 55)

    model.set_stage("diffusion_frozen")
    _print_trainable(model)

    model.train()
    out_df = model(batch)

    d_final = out_df["d_final"]
    d_final_low = out_df["d_final_low"]
    loss_diff = out_df["loss_diff"]
    residual_pred_low = out_df["refiner"]["residual_pred_low"]
    valid_low = out_df["refiner"]["valid_low"]

    _pt("d0", out_df["d0"])
    _pt("d_final", d_final)
    _pt("d_final_low", d_final_low)
    _pt("residual_pred_low", residual_pred_low)

    n_vl = valid_low.sum().item()
    print(f"  valid_low:          {n_vl:,} px  "
          f"({n_vl / valid_low.numel() * 100:.1f}%)")
    print(f"  loss_diff:          {loss_diff.item():.6f}")
    print(f"  clip_ratio:         {out_df['refiner']['clip_ratio']:.4f}")

    with torch.no_grad():
        loss_d0_df = loss_fn(out_df["d0"], disp_f, valid_f, disp_s, valid_s)
        loss_df_out = loss_fn(d_final, disp_f, valid_f, disp_s, valid_s)

    print(f"\n  Baseline d0:")
    print(f"    epe_filtered:     {loss_d0_df.epe_filtered:.4f} px")
    print(f"    total_loss:       {loss_d0_df.total_loss.item():.6f}")
    print(f"  Refined d_final (denoiser UNTRAINED):")
    print(f"    epe_filtered:     {loss_df_out.epe_filtered:.4f} px")
    print(f"    total_loss:       {loss_df_out.total_loss.item():.6f}")

    # Backward: diffusion_frozen
    total_df = loss_diff + d_final.mean()
    model.zero_grad()
    total_df.backward()

    bs_grad_df = any(p.grad is not None for p in model.baseline.parameters())
    rf_grad_df = all(p.grad is not None
                     for p in model.refiner.denoiser.parameters())
    print(f"\n  backward: baseline grad={bs_grad_df}, "
          f"refiner_denoiser grad={rf_grad_df}")
    print(f"  expectation: baseline=False, refiner=True  "
          f"-> {'OK' if (not bs_grad_df) and rf_grad_df else 'UNEXPECTED'}")

    # Save refiner outputs for visualization
    ref_out = out_df["refiner"]
    x0_viz = ref_out["x0"].detach()
    x_t_viz = ref_out["x_t"].detach()
    eps_viz = ref_out["eps_pred"].detach()
    noise_viz = ref_out["noise"].detach()

    # ══════════════════════════════════════════════════════
    # 5. Mode: joint
    # ══════════════════════════════════════════════════════

    print(f"\n{'=' * 55}")
    print("[5] Mode: joint")
    print("=" * 55)

    model.set_stage("joint")
    _print_trainable(model)

    model.train()
    out_j = model(batch)

    loss_diff_j = out_j["loss_diff"]
    d_final_j = out_j["d_final"]

    _pt("d0", out_j["d0"])
    _pt("d_final", d_final_j)
    print(f"  loss_diff:          {loss_diff_j.item():.6f}")

    with torch.no_grad():
        loss_j = loss_fn(d_final_j, disp_f, valid_f, disp_s, valid_s)
    print(f"  d_final epe_filtered: {loss_j.epe_filtered:.4f} px")

    # Backward: joint
    total_j = loss_diff_j + d_final_j.mean()
    model.zero_grad()
    total_j.backward()

    bs_grad_j = any(p.grad is not None for p in model.baseline.parameters())
    rf_grad_j = all(p.grad is not None
                    for p in model.refiner.denoiser.parameters())
    print(f"\n  backward: baseline grad={bs_grad_j}, "
          f"refiner_denoiser grad={rf_grad_j}")
    print(f"  expectation: baseline=True, refiner=True  "
          f"-> {'OK' if bs_grad_j and rf_grad_j else 'UNEXPECTED'}")

    # ══════════════════════════════════════════════════════
    # 6. Sanity checks
    # ══════════════════════════════════════════════════════

    print(f"\n{'=' * 55}")
    print("[6] Sanity checks")
    print("=" * 55)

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

    B, H, W = len(sample_ids), 256, 512

    check(d0.shape == (B, H, W), f"d0: ({B},{H},{W})")
    check(out_b["d0_low"].shape == (B, Hf, Wf), f"d0_low: ({B},{Hf},{Wf})")
    check(d_final.shape == (B, H, W), f"d_final: ({B},{H},{W})")
    check(d_final_low.shape == (B, Hf, Wf), f"d_final_low: ({B},{Hf},{Wf})")
    check(torch.isfinite(d0).all(), "d0 finite")
    check(torch.isfinite(d_final).all(), "d_final finite")
    check(torch.isfinite(loss_diff).item(), "loss_diff finite")
    check(loss_diff.item() >= 0, f"loss_diff >= 0 (got {loss_diff.item():.4f})")

    # Backward checks
    check(not bs_grad_df, "diffusion_frozen: baseline NO grad")
    check(rf_grad_df, "diffusion_frozen: refiner HAS grad")
    check(bs_grad_j, "joint: baseline HAS grad")
    check(rf_grad_j, "joint: refiner HAS grad")

    # ══════════════════════════════════════════════════════
    # 7. Visualizations (from diffusion_frozen run)
    # ══════════════════════════════════════════════════════

    print(f"\n{'=' * 55}")
    print(f"[7] Visualizations -> {out_dir}/")
    print("=" * 55)

    si = 0
    stem = sample_ids[si]

    # RGB / NIR images
    save_image(_to_np(left[si].permute(1, 2, 0)),
               os.path.join(out_dir, f"{stem}_left_rgb.png"))
    right_3ch = right[si].repeat(3, 1, 1)
    save_image(_to_np(right_3ch.permute(1, 2, 0)),
               os.path.join(out_dir, f"{stem}_right_nir.png"))

    # Disparity maps
    disp_maps = [
        ("d0",               d0[si],               (0, 30)),
        ("d_final",          d_final[si],          (0, 30)),
        ("disp_filtered_gt", disp_f[si],           (0, 30)),
        ("d_final_low",      d_final_low[si],      (0, 30)),
        ("d0_low",           out_df["d0_low"][si], (0, 10)),
        ("residual_pred_low",residual_pred_low[si],(-8, 8)),
        ("x0",               x0_viz[si, 0],        (-1, 1)),
        ("x_t",              x_t_viz[si, 0],       None),
        ("eps_pred",         eps_viz[si, 0],       None),
        ("noise",            noise_viz[si, 0],     None),
    ]
    for name, tensor, vrange in disp_maps:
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
        print("Sanity check passed -- ResidualDiffusionStereo pipeline works.")
    print("=" * 55)


if __name__ == '__main__':
    main()
