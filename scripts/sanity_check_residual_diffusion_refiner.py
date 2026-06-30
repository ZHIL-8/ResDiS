"""Sanity check: ResidualDiffusionRefiner with real data.

Full pipeline:  data -> StereoBaseline -> ResidualDiffusionRefiner.forward_train
                -> DisparityLoss(d0) / DisparityLoss(d_final) -> backward.

Usage:
    python scripts/sanity_check_residual_diffusion_refiner.py
    python scripts/sanity_check_residual_diffusion_refiner.py --config config/baseline_hourglass.yaml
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
from model.diffusion.residual_diffusion_refiner import build_residual_diffusion_refiner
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
    out_dir = os.path.join(_project_root, "outputs", "refiner_sanity")
    os.makedirs(out_dir, exist_ok=True)

    R = cfg.refiner.residual_clip_range
    T = cfg.diffusion_encoder.num_timesteps
    fs = cfg.geometry.feature_scale

    print("=" * 55)
    print("ResidualDiffusionRefiner -- Full Pipeline Sanity Check")
    print("=" * 55)
    print(f"Device:      {device}")
    print(f"Clip range:  {R}")
    print(f"Timesteps:   {T}")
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

    # ── 2. StereoBaseline ──────────────────────────────────
    print("\n[2] StereoBaseline forward ...")
    baseline = build_stereo_baseline(cfg)
    baseline.to(device)
    baseline.eval()

    left = batch["left_rgb"].to(device)
    right = batch["right_nir"].to(device)

    with torch.no_grad():
        baseline_out = baseline(left, right)

    d0 = baseline_out["disp_pred"]
    d0_low = baseline_out["disp_low"]
    prob = baseline_out["prob"]
    print(f"  d0:       {tuple(d0.shape)}  "
          f"range=[{d0.min():.1f}, {d0.max():.1f}]")
    print(f"  d0_low:   {tuple(d0_low.shape)}  "
          f"range=[{d0_low.min():.1f}, {d0_low.max():.1f}]")
    print(f"  prob:     {tuple(prob.shape)}  "
          f"sum_range=[{prob.sum(1).min():.4f}, {prob.sum(1).max():.4f}]")

    # ── 3. ResidualDiffusionRefiner ────────────────────────
    print("\n[3] ResidualDiffusionRefiner.forward_train ...")
    refiner = build_residual_diffusion_refiner(cfg)
    refiner.to(device)
    refiner.train()

    refiner_out = refiner.forward_train(baseline_out, batch)

    print(f"  context:           {tuple(refiner_out['context'].shape)}")
    print(f"  x0:                {tuple(refiner_out['x0'].shape)}  "
          f"range=[{refiner_out['x0'].min():.3f}, {refiner_out['x0'].max():.3f}]")
    print(f"  x_t:               {tuple(refiner_out['x_t'].shape)}  "
          f"mean={refiner_out['x_t'].mean():.4f}  std={refiner_out['x_t'].std():.4f}")
    print(f"  eps_pred:          {tuple(refiner_out['eps_pred'].shape)}  "
          f"mean={refiner_out['eps_pred'].mean():.4f}  std={refiner_out['eps_pred'].std():.4f}")
    print(f"  loss_diff:         {refiner_out['loss_diff'].item():.6f}")
    print(f"  clip_ratio:        {refiner_out['clip_ratio']:.4f}")

    d_final = refiner_out["d_final"]
    d_final_low = refiner_out["d_final_low"]
    residual_pred_low = refiner_out["residual_pred_low"]
    valid_low = refiner_out["valid_low"]

    print(f"  d_final:           {tuple(d_final.shape)}  "
          f"range=[{d_final.min():.1f}, {d_final.max():.1f}]")
    print(f"  d_final_low:       {tuple(d_final_low.shape)}  "
          f"range=[{d_final_low.min():.1f}, {d_final_low.max():.1f}]")
    print(f"  residual_pred_low: range=[{residual_pred_low.min():.1f}, "
          f"{residual_pred_low.max():.1f}]")
    n_valid_low = valid_low.sum().item()
    print(f"  valid_low:         {n_valid_low:,} px  "
          f"({n_valid_low / valid_low.numel() * 100:.1f}%)")

    # ── 4. DisparityLoss: d0 vs d_final ────────────────────
    print("\n[4] DisparityLoss comparison ...")
    disp_f = batch["disp_filtered"].to(device)
    valid_f = batch["valid_filtered"].to(device)
    disp_s = batch["disp_single"].to(device)
    valid_s = batch["valid_single"].to(device)

    loss_fn = build_disparity_loss(cfg)

    with torch.no_grad():
        loss_d0 = loss_fn(d0, disp_f, valid_f, disp_s, valid_s)
        loss_df = loss_fn(d_final, disp_f, valid_f, disp_s, valid_s)

    print(f"  Baseline d0:")
    print(f"    epe_filtered:   {loss_d0.epe_filtered:.4f} px")
    print(f"    epe_single:     {loss_d0.epe_single:.4f} px")
    print(f"    loss_filtered:  {loss_d0.loss_filtered.item():.6f}")
    print(f"    total_loss:     {loss_d0.total_loss.item():.6f}")
    print(f"  Refined d_final (denoiser UNTRAINED):")
    print(f"    epe_filtered:   {loss_df.epe_filtered:.4f} px")
    print(f"    epe_single:     {loss_df.epe_single:.4f} px")
    print(f"    loss_filtered:  {loss_df.loss_filtered.item():.6f}")
    print(f"    total_loss:     {loss_df.total_loss.item():.6f}")

    # ── 5. Combined loss + backward ────────────────────────
    print("\n[5] Combined loss + backward ...")
    loss_diff = refiner_out["loss_diff"]
    loss_final = loss_d0.total_loss  # d0 loss as baseline ref
    total_loss = loss_diff + loss_final

    refiner.zero_grad()
    # d0 is detached from the refiner graph, but we need to
    # make sure loss_diff has a graph that reaches the denoiser
    loss_diff.backward(retain_graph=True)

    denoiser_grad_ok = all(
        p.grad is not None for p in refiner.denoiser.parameters()
    )
    print(f"  loss_diff.backward() -> denoiser has grad: {denoiser_grad_ok}")

    # Check gradient norms
    denoiser_grad_norms = [
        p.grad.norm().item()
        for p in refiner.denoiser.parameters()
        if p.grad is not None
    ]
    if denoiser_grad_norms:
        print(f"  denoiser grad norm:  "
              f"min={min(denoiser_grad_norms):.6f}  "
              f"max={max(denoiser_grad_norms):.6f}  "
              f"mean={np.mean(denoiser_grad_norms):.6f}")

    context_grad_ok = all(
        p.grad is not None for p in refiner.context_builder.parameters()
    )
    print(f"  context_builder has grad: {context_grad_ok}")

    # ── 6. Sanity checks ───────────────────────────────────
    print(f"\n[6] Sanity checks ...")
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

    H, W = disp_f.shape[-2:]
    Hf, Wf = H // fs, W // fs

    check(d_final.shape == (len(sample_ids), H, W),
          f"d_final: ({len(sample_ids)},{H},{W})")
    check(d_final_low.shape == (len(sample_ids), Hf, Wf),
          f"d_final_low: ({len(sample_ids)},{Hf},{Wf})")
    check(torch.isfinite(d_final).all(), "d_final finite")
    check(torch.isfinite(d_final_low).all(), "d_final_low finite")
    check(torch.isfinite(loss_diff).item(), "loss_diff finite")
    check(loss_diff.item() >= 0, f"loss_diff >= 0 (got {loss_diff.item():.4f})")
    check(denoiser_grad_ok, "backward -> denoiser grad ok")
    check(context_grad_ok, "backward -> context_builder grad ok")

    # ── 7. Visualizations ──────────────────────────────────
    print(f"\n[7] Visualizations -> {out_dir}/ ...")
    si = 0
    stem = sample_ids[si]

    # Save images
    save_image(_to_np(left[si].permute(1, 2, 0)),
               os.path.join(out_dir, f"{stem}_left_rgb.png"))
    right_3ch = right[si].repeat(3, 1, 1)  # 1ch -> 3ch for saving
    save_image(_to_np(right_3ch.permute(1, 2, 0)),
               os.path.join(out_dir, f"{stem}_right_nir.png"))

    # Disparity maps (vmin=0, vmax=30 for visualization)
    disp_maps = [
        ("d0",               d0[si],               (0, 30)),
        ("d_final",          d_final[si],          (0, 30)),
        ("disp_filtered_gt", disp_f[si],           (0, 30)),
        ("residual_low",     refiner_out["residual_pred_low"][si], (-R, R)),
        ("x0",               refiner_out["x0"][si, 0],            (-1, 1)),
        ("x_t",              refiner_out["x_t"][si, 0],           None),
        ("eps_pred",         refiner_out["eps_pred"][si, 0],      None),
        ("noise",            refiner_out["noise"][si, 0],         None),
        ("d_final_low",      d_final_low[si],       (0, 30)),
        ("d0_low",           d0_low[si],            (0, 30)),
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
        print("Sanity check passed -- full ResidualDiffusionRefiner pipeline works.")
    print("=" * 55)


if __name__ == '__main__':
    main()
