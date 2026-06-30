"""One-batch overfit test for StereoBaseline (config-driven).

Verifies that the baseline can memorise a single batch.

Usage:
    python scripts/overfit_one_batch_baseline.py
    python scripts/overfit_one_batch_baseline.py --config config/baseline_hourglass.yaml
    python scripts/overfit_one_batch_baseline.py --train.learning_rate 5e-4
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import cv2
import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

from utils.config import build_config, save_config
from data.build_dataloader import build_dataloaders
from model.build_model import build_stereo_baseline
from loss import build_disparity_loss

# ── Script-specific defaults (overridable via CLI) ──────
MAX_STEPS = 100
LOG_EVERY = 50
VIZ_EVERY = 100

# ── Visualisation helpers ────────────────────────────────

def _to_numpy(t):
    return t.detach().cpu().numpy()


def save_heatmap(arr_2d, path, vmin=None, vmax=None):
    if vmin is None:
        vmin, vmax = arr_2d.min(), arr_2d.max()
    if vmax - vmin < 1e-8:
        norm = np.zeros_like(arr_2d, dtype=np.uint8)
    else:
        clamped = np.clip(arr_2d, vmin, vmax)
        norm = ((clamped - vmin) / (vmax - vmin) * 255).astype(np.uint8)
    heat = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    cv2.imwrite(path, heat)


def save_image(arr_3ch_hwc, path):
    if arr_3ch_hwc.dtype != np.uint8:
        arr_3ch_hwc = (np.clip(arr_3ch_hwc, 0, 1) * 255).astype(np.uint8)
    if arr_3ch_hwc.shape[2] == 3:
        arr_3ch_hwc = cv2.cvtColor(arr_3ch_hwc, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, arr_3ch_hwc)


def save_gray(arr_2d, path):
    img = (np.clip(arr_2d, 0, 1) * 255).astype(np.uint8)
    cv2.imwrite(path, img)


def save_visualisation(out_dir, step, sample_idx, left_rgb, right_nir,
                       disp_pred, disp_gt, valid_mask, error, tag):
    sub = os.path.join(out_dir, f'{tag}_step_{step:04d}_sample_{sample_idx}')
    os.makedirs(sub, exist_ok=True)
    save_image(left_rgb,         os.path.join(sub, 'left_rgb.png'))
    save_gray(right_nir,         os.path.join(sub, 'right_nir.png'))
    vmax = max(disp_gt.max(), disp_pred.max()) + 1.0
    save_heatmap(disp_pred,      os.path.join(sub, 'disp_pred.png'), vmin=0, vmax=vmax)
    save_heatmap(disp_gt,        os.path.join(sub, 'disp_gt.png'),   vmin=0, vmax=vmax)
    save_heatmap(valid_mask.astype(np.float32),
                                  os.path.join(sub, 'valid_mask.png'), vmin=0, vmax=1)
    save_heatmap(error,          os.path.join(sub, 'abs_error.png'), vmin=0, vmax=min(vmax, 30))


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
    lr = cfg.train.learning_rate

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = os.path.join(_project_root, cfg.experiment.output_dir,
                           cfg.experiment.name, "overfit")

    print("=" * 55)
    print("One-Batch Overfit — StereoBaseline")
    print("=" * 55)
    print(f"Device: {device}")
    print(f"max_steps:  {MAX_STEPS}")
    print(f"lr:         {lr}")
    print(f"output_dir: {out_dir}")
    print_core_config(cfg)

    os.makedirs(out_dir, exist_ok=True)
    save_config(cfg, os.path.join(out_dir, "config_used.yaml"))

    # ── 1. Data ─────────────────────────────────────────────
    print("\n[1] Loading dataset, fixing one batch ...")
    train_loader, _ = build_dataloaders(cfg)
    batch = next(iter(train_loader))

    left_rgb       = batch['left_rgb'].to(device)
    right_nir      = batch['right_nir'].to(device)
    disp_filtered  = batch['disp_filtered'].to(device)
    valid_filtered = batch['valid_filtered'].to(device)
    disp_single    = batch['disp_single'].to(device)
    valid_single   = batch['valid_single'].to(device)
    sample_ids     = batch['sample_id']

    B, _, H, W = left_rgb.shape
    print(f"  Samples: {sample_ids}")
    print(f"  left_rgb:        {tuple(left_rgb.shape)}")
    print(f"  right_nir:       {tuple(right_nir.shape)}")
    print(f"  disp_filtered valid: {valid_filtered.sum().item():,} / {valid_filtered.numel():,}")
    print(f"  disp_single valid:   {valid_single.sum().item():,} / {valid_single.numel():,}")

    # ── 2. Model ────────────────────────────────────────────
    print("\n[2] Building StereoBaseline ...")
    model = build_stereo_baseline(cfg)
    model.to(device)
    model.train()

    # ── 3. Optimizer + Loss ─────────────────────────────────
    optimizer = optim.Adam(model.parameters(), lr=lr,
                           weight_decay=cfg.train.get("weight_decay", 0.0))
    loss_fn = build_disparity_loss(cfg)

    # ── 4. Training loop ────────────────────────────────────
    print(f"\n[3] Training on fixed batch for {MAX_STEPS} steps ...")

    header = (
        f"{'step':>6s}  {'total_loss':>10s}  {'loss_f':>8s}  {'loss_s':>8s}  "
        f"{'epe_f':>7s}  {'epe_s':>7s}  {'val_f%':>6s}  {'val_s%':>6s}  "
        f"{'disp_min':>8s}  {'disp_max':>8s}  {'disp_mean':>9s}"
    )
    print(f"\n{'─' * 80}")
    print(header)
    print(f"{'─' * 80}")

    history = []
    pbar = tqdm(total=MAX_STEPS, desc="overfit", unit="step",
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} '
                           '[{elapsed}<{remaining}, {rate_fmt}] {postfix}')

    for step in range(1, MAX_STEPS + 1):
        optimizer.zero_grad()
        out = model(left_rgb, right_nir)
        disp_pred = out["disp_pred"]

        loss_out = loss_fn(disp_pred, disp_filtered, valid_filtered,
                           disp_single, valid_single)

        loss_out.total_loss.backward()

        if cfg.train.get("grad_clip", 0) > 0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.train.grad_clip
            )

        optimizer.step()

        loss_val = loss_out.total_loss.item()
        epe_val = loss_out.epe_filtered
        history.append((step, loss_val, epe_val))

        pbar.set_postfix(loss=f"{loss_val:.3f}", epe_f=f"{epe_val:.1f}px")
        pbar.update(1)

        if step % LOG_EVERY == 0 or step == 1:
            tqdm.write(
                f"{step:6d}  {loss_val:10.4f}  "
                f"{loss_out.loss_filtered.item():8.4f}  "
                f"{loss_out.loss_single.item():8.4f}  "
                f"{epe_val:7.2f}  "
                f"{loss_out.epe_single:7.2f}  "
                f"{loss_out.valid_ratio_f * 100:5.1f}%  "
                f"{loss_out.valid_ratio_s * 100:5.1f}%  "
                f"{disp_pred.min().item():8.2f}  "
                f"{disp_pred.max().item():8.2f}  "
                f"{disp_pred.mean().item():9.2f}"
            )

        if step % VIZ_EVERY == 0:
            tqdm.write(f"  saving visualisations for step {step} ...")
            for i in range(min(B, 2)):
                lp = _to_numpy(left_rgb[i].permute(1, 2, 0))
                rp = _to_numpy(right_nir[i, 0])

                dp_f = _to_numpy(disp_pred[i])
                gt_f = _to_numpy(disp_filtered[i])
                mk_f = _to_numpy(valid_filtered[i])
                err_f = np.where(mk_f, np.abs(dp_f - gt_f), 0.0)
                save_visualisation(out_dir, step, i, lp, rp,
                                   dp_f, gt_f, mk_f, err_f, tag='filtered')

                dp_s = _to_numpy(disp_pred[i])
                gt_s = _to_numpy(disp_single[i])
                mk_s = _to_numpy(valid_single[i])
                err_s = np.where(mk_s, np.abs(dp_s - gt_s), 0.0)
                save_visualisation(out_dir, step, i, lp, rp,
                                   dp_s, gt_s, mk_s, err_s, tag='single')

    pbar.close()

    # ── 5. Final assessment ─────────────────────────────────
    print(f"\n{'═' * 55}")
    print("Final Assessment")
    print(f"{'═' * 55}")

    losses = np.array([h[1] for h in history])
    epes = np.array([h[2] for h in history])

    loss_start, loss_end = losses[0], losses[-1]
    loss_change = (loss_start - loss_end) / max(loss_start, 1e-8) * 100

    epe_start, epe_end = epes[0], epes[-1]
    epe_change = (epe_start - epe_end) / max(epe_start, 1e-8) * 100

    print(f"  total_loss:    {loss_start:.4f} → {loss_end:.4f}  "
          f"({loss_change:+.1f}%)   min={losses.min():.4f}")
    print(f"  epe_filtered:  {epe_start:.2f} → {epe_end:.2f} px  "
          f"({epe_change:+.1f}%)")

    model.eval()
    with torch.no_grad():
        out_final = model(left_rgb, right_nir)
    dp = out_final["disp_pred"]
    print(f"  disp_pred final:  min={dp.min().item():.2f}  "
          f"max={dp.max().item():.2f}  mean={dp.mean().item():.2f}")

    # Warnings
    warns = []
    if loss_change < 10:
        warns.append(f"Loss barely decreased ({loss_change:.1f}%).")
    if epe_end > epe_start * 0.5:
        warns.append(f"EPE only dropped {epe_change:.1f}%.")
    if dp.std().item() < 2.0:
        warns.append(f"disp_pred.std = {dp.std().item():.2f} — nearly constant.")
    if warns:
        print(f"\n  *** WARNINGS ***")
        for w in warns:
            print(f"  - {w}")
    else:
        print(f"\n  Overfit test passed — baseline is learning.")

    print(f"\n{'═' * 55}")
    print(f"Overfit test complete.")
    print(f"Visualisations saved to: {out_dir}/")
    print("=" * 55)


if __name__ == '__main__':
    main()
