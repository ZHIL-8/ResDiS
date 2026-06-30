"""Baseline single-pair inference: RGB left + NIR right → disparity map.

    python scripts/infer_baseline_pair.py \
        --left_rgb datasets/sync_data/_2021-08-06-11-23-45/rgb/img_left/000071.png \
        --right_nir datasets/sync_data/_2021-08-06-11-23-45/nir/img_right/000071.png

    python scripts/infer_baseline_pair.py \
        --left_rgb path/to/left.png --right_nir path/to/right.png \
        --config config/baseline.yaml \
        --checkpoint outputs/resdis_baseline/checkpoints/baseline_best_final.pt \
        --output_dir outputs/my_inference \
        --device cuda --save_npy --save_overlay --save_colorbar
"""

import sys
import os
import json
import time
import argparse
import warnings

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe for headless servers
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from utils.config import build_config
from model.build_model import build_stereo_baseline


# ════════════════════════════════════════════════════════════
# Image I/O — replicates StereoDataset.__getitem__ normalisation
# ════════════════════════════════════════════════════════════

def load_rgb(path):
    """Load a rectified RGB left image as float32 [3, H, W] in [0, 1].

    Matches ``StereoDataset.__getitem__`` exactly (cv2 BGR→RGB, /255).
    """
    bgr = cv2.imread(path)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read RGB image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).float().permute(2, 0, 1) / 255.0
    return tensor  # [3, H, W]


def load_nir(path):
    """Load a rectified NIR right image as float32 [1, H, W] in [0, 1].

    Matches ``StereoDataset.__getitem__`` exactly (grayscale, /255).
    """
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Cannot read NIR image: {path}")
    tensor = torch.from_numpy(gray).float().unsqueeze(0) / 255.0
    return tensor  # [1, H, W]


# ════════════════════════════════════════════════════════════
# Padding helpers
# ════════════════════════════════════════════════════════════

def _pad_to_multiple(tensor, multiple=4):
    """Zero-pad a 4-D tensor [1, C, H, W] so H, W are multiples of *multiple*.

    Returns:
        padded tensor, (pad_h, pad_w)
    """
    _, _, H, W = tensor.shape
    pad_h = (multiple - H % multiple) % multiple
    pad_w = (multiple - W % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return tensor, (0, 0)
    # F.pad: (left, right, top, bottom)  for last dims
    return F.pad(tensor, (0, pad_w, 0, pad_h)), (pad_h, pad_w)


def _unpad(tensor_4d, pad_h, pad_w):
    """Crop padding from a 4-D tensor [1, C, H_pad, W_pad] back to [1, C, H, W]."""
    if pad_h == 0 and pad_w == 0:
        return tensor_4d
    H_pad, W_pad = tensor_4d.shape[2], tensor_4d.shape[3]
    return tensor_4d[:, :, :H_pad - pad_h, :W_pad - pad_w]


# ════════════════════════════════════════════════════════════
# Visualisation
# ════════════════════════════════════════════════════════════

# ── Robust visualisation range ─────────────────────────────

def compute_robust_range(disp_np, low_pct=1.0, high_pct=99.0):
    """Compute a robust [vmin, vmax] for disparity visualisation.

    Uses percentile clipping on *positive* disparity values (ignore <= 0,
    which typically represent invalid / sky regions).  Falls back to plain
    min / max if the robust range collapses.

    Args:
        disp_np:   [H, W] float32 disparity array.
        low_pct:   lower percentile (default 1).
        high_pct:  upper percentile (default 99).

    Returns:
        (vmin, vmax)  both float.
    """
    positive = disp_np[disp_np > 0]
    if len(positive) < 10:
        # Not enough positive pixels — fall back to full range
        return float(np.nanmin(disp_np)), float(np.nanmax(disp_np))

    vmin = max(0.0, float(np.percentile(positive, low_pct)))
    vmax = float(np.percentile(positive, high_pct))

    if vmax <= vmin + 1e-6:
        vmin = float(np.nanmin(disp_np))
        vmax = float(np.nanmax(disp_np))

    return vmin, vmax


# ── Matplotlib-based pseudocolor / colorbar ────────────────

def _get_matplotlib_cmap(name="turbo"):
    """Resolve a matplotlib colormap by name; fall back to 'turbo'."""
    try:
        return plt.get_cmap(name)
    except ValueError:
        warnings.warn(f"Colormap '{name}' not found — falling back to 'turbo'.")
        return plt.get_cmap("turbo")


def save_pseudocolor(disp_np, path, vmin=0.0, vmax=30.0, cmap="turbo",
                     dpi=150):
    """Save a pure pseudocolor disparity image (no axes, no colorbar, no title).

    Args:
        disp_np:  [H, W] float32 disparity.
        path:     output PNG path.
        vmin,vmax: data range mapped to colormap endpoints.
        cmap:     matplotlib colormap name or object.
        dpi:      output resolution.
    """
    H, W = disp_np.shape
    figsize = (W / dpi, H / dpi)

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.imshow(disp_np, cmap=cmap, norm=Normalize(vmin=vmin, vmax=vmax),
              aspect="equal", interpolation="nearest", origin="upper")
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def save_colorbar_figure(disp_np, path, vmin=0.0, vmax=30.0, cmap="turbo",
                         title="Predicted Disparity", dpi=150):
    """Save a pseudocolor disparity map with a colour bar.

    Args:
        disp_np:  [H, W] float32 disparity.
        path:     output PNG path.
        vmin,vmax: data range mapped to colormap endpoints.
        cmap:     matplotlib colormap name or object.
        title:    figure title.
        dpi:      output resolution.
    """
    H, W = disp_np.shape
    figsize = (W / dpi + 0.8, H / dpi)  # extra width for colorbar

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    im = ax.imshow(disp_np, cmap=cmap, norm=Normalize(vmin=vmin, vmax=vmax),
                   aspect="equal", interpolation="nearest", origin="upper")
    ax.set_axis_off()
    ax.set_title(title, fontsize=10)

    # Colour bar
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Disparity (px)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ── OpenCV-based helpers (kept for overlay + legacy colormap) ─

def save_colormap(arr_2d, path, vmin=0, vmax=30):
    """Save a float32 2-D array as an INFERNO-coloured PNG (OpenCV)."""
    clamped = np.clip(arr_2d, vmin, vmax)
    if vmax - vmin < 1e-8:
        norm = np.zeros_like(clamped, dtype=np.uint8)
    else:
        norm = ((clamped - vmin) / (vmax - vmin) * 255).astype(np.uint8)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    cv2.imwrite(path, colored)


def save_image(arr_3ch_hwc, path):
    """Save a float32 [0,1] 3-channel HWC image as PNG (handles BGR conversion)."""
    if arr_3ch_hwc.dtype != np.uint8:
        arr_3ch_hwc = (np.clip(arr_3ch_hwc, 0, 1) * 255).astype(np.uint8)
    if arr_3ch_hwc.ndim == 3 and arr_3ch_hwc.shape[2] == 3:
        arr_3ch_hwc = cv2.cvtColor(arr_3ch_hwc, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, arr_3ch_hwc)


def save_overlay(rgb_hwc, disp_2d, path, vmin=0, vmax=30, alpha=0.5):
    """Blend INFERNO disparity heatmap over the RGB image."""
    if rgb_hwc.dtype != np.uint8:
        rgb_u8 = (np.clip(rgb_hwc, 0, 1) * 255).astype(np.uint8)
    else:
        rgb_u8 = rgb_hwc
    if rgb_u8.ndim == 3 and rgb_u8.shape[2] == 3:
        rgb_bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    else:
        rgb_bgr = rgb_u8

    clamped = np.clip(disp_2d, vmin, vmax)
    if vmax - vmin < 1e-8:
        norm = np.zeros_like(clamped, dtype=np.uint8)
    else:
        norm = ((clamped - vmin) / (vmax - vmin) * 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)

    blended = cv2.addWeighted(rgb_bgr, 1 - alpha, heat_bgr, alpha, 0)
    cv2.imwrite(path, blended)


# ════════════════════════════════════════════════════════════
# Checkpoint loading
# ════════════════════════════════════════════════════════════

def _load_baseline_weights(ckpt_path, model, map_location="cpu"):
    """Load baseline weights from a checkpoint, with fallback logic.

    Priority:
      1. ``ckpt["baseline_model_state_dict"]``  (diffusion_frozen ckpt)
      2. ``ckpt["model_state_dict"]``            (baseline or joint ckpt)

    Handles ``module.`` prefix for DataParallel / DDP checkpoints.
    """
    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)

    # ── Pick the right state dict ───────────────────────────
    if "baseline_model_state_dict" in ckpt:
        sd = ckpt["baseline_model_state_dict"]
        src = "baseline_model_state_dict"
    elif "model_state_dict" in ckpt:
        sd = ckpt["model_state_dict"]
        src = "model_state_dict"
    else:
        available = [k for k in ckpt.keys() if not k.startswith("_")]
        raise KeyError(
            f"Checkpoint at '{ckpt_path}' has neither "
            f"'baseline_model_state_dict' nor 'model_state_dict'.  "
            f"Available keys: {available}"
        )

    # ── Handle module. prefix ───────────────────────────────
    model_is_parallel = isinstance(
        model, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel))
    ckpt_has_prefix = any(k.startswith("module.") for k in sd.keys())

    from collections import OrderedDict
    if model_is_parallel and not ckpt_has_prefix:
        sd = OrderedDict((f"module.{k}", v) for k, v in sd.items())
    elif not model_is_parallel and ckpt_has_prefix:
        sd = OrderedDict((k[7:], v) for k, v in sd.items())

    # ── Load ────────────────────────────────────────────────
    missing, unexpected = model.load_state_dict(sd, strict=True)
    if missing:
        print(f"  [WARNING] {len(missing)} missing keys: {missing[:5]}...")
    if unexpected:
        print(f"  [WARNING] {len(unexpected)} unexpected keys: {unexpected[:5]}...")

    return ckpt, src


# ════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Baseline single-pair RGB-NIR stereo inference")
    # Required
    parser.add_argument("--left_rgb", required=True,
                        help="Path to rectified RGB left image (.png)")
    parser.add_argument("--right_nir", required=True,
                        help="Path to rectified NIR right image (.png)")
    # Optional
    parser.add_argument("--config", default=None,
                        help="Config YAML (default: config/baseline.yaml)")
    parser.add_argument("--checkpoint", default=None,
                        help="Baseline checkpoint .pt (default: auto-detect)")
    parser.add_argument("--output_dir", default=None,
                        help="Output directory (default: outputs/inference/{stem}/)")
    parser.add_argument("--device", default="auto",
                        choices=["auto", "cuda", "cpu"])
    parser.add_argument("--amp", action="store_true",
                        help="Use FP16 autocast for inference")
    parser.add_argument("--save_npy", action="store_true",
                        help="Save raw float32 disparity as .npy")
    parser.add_argument("--save_colormap", action="store_true",
                        help="Save INFERNO colormap PNG (OpenCV)")
    parser.add_argument("--save_pseudocolor", action="store_true",
                        help="Save pure pseudocolor disparity PNG (matplotlib)")
    parser.add_argument("--save_colorbar", action="store_true",
                        help="Save pseudocolor + colorbar figure PNG (matplotlib)")
    parser.add_argument("--save_overlay", action="store_true",
                        help="Save RGB + disparity blend overlay PNG")
    parser.add_argument("--colormap", default="turbo",
                        help="Matplotlib colormap name (default: turbo)")
    parser.add_argument("--vis_min", type=float, default=None,
                        help="Override vmin for colormap (default: robust p1)")
    parser.add_argument("--vis_max", type=float, default=None,
                        help="Override vmax for colormap (default: robust p99)")
    parser.add_argument("--robust_percentile_low", type=float, default=1.0,
                        help="Lower percentile for robust range (default: 1)")
    parser.add_argument("--robust_percentile_high", type=float, default=99.0,
                        help="Upper percentile for robust range (default: 99)")
    parser.add_argument("--max_disp_vis", type=float, default=30.0,
                        help="Max disparity for legacy colormap scaling (default: 30 px)")
    args = parser.parse_args()

    # ── Default: save colorbar figure if no output flags given ─
    if not any([args.save_npy, args.save_colormap, args.save_pseudocolor,
                args.save_colorbar, args.save_overlay]):
        args.save_colorbar = True
        args.save_npy = True

    # ── Config ─────────────────────────────────────────────
    config_path = args.config or os.path.join(
        _project_root, "config", "baseline.yaml")
    if not os.path.isabs(config_path):
        config_path = os.path.join(_project_root, config_path)
    cfg = build_config(config_path)
    feature_scale = cfg.geometry.feature_scale
    max_disp = cfg.geometry.max_disp

    # ── Checkpoint ─────────────────────────────────────────
    if args.checkpoint:
        ckpt_path = args.checkpoint
    else:
        ckpt_path = os.path.join(
            _project_root, "outputs", "resdis_baseline",
            "checkpoints", "baseline_best_final.pt")
    if not os.path.isabs(ckpt_path):
        ckpt_path = os.path.join(_project_root, ckpt_path)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # ── Device ─────────────────────────────────────────────
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    amp_enabled = args.amp and device.type == "cuda"

    # ── Output dir ─────────────────────────────────────────
    left_stem = os.path.splitext(os.path.basename(args.left_rgb))[0]
    if args.output_dir:
        out_dir = args.output_dir
    else:
        out_dir = os.path.join(_project_root, "outputs", "inference", left_stem)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 60)
    print("Baseline Inference — Single Pair")
    print("=" * 60)
    print(f"  Left RGB:    {args.left_rgb}")
    print(f"  Right NIR:   {args.right_nir}")
    print(f"  Config:      {config_path}")
    print(f"  Checkpoint:  {ckpt_path}")
    print(f"  Device:      {device}")
    print(f"  AMP:         {amp_enabled}")
    print(f"  Output:      {out_dir}/")

    # ── Load images ────────────────────────────────────────
    print(f"\n[1] Loading images ...")
    t_start = time.time()

    left_rgb = load_rgb(args.left_rgb)    # [3, H, W]  float32
    right_nir = load_nir(args.right_nir)  # [1, H, W]  float32

    _, H_orig, W_orig = left_rgb.shape
    _, H_nir, W_nir = right_nir.shape

    # Size check
    if (H_orig, W_orig) != (H_nir, W_nir):
        raise ValueError(
            f"Left-Right size mismatch: "
            f"left=({H_orig},{W_orig}) vs right=({H_nir},{W_nir}).  "
            f"Both images must be rectified and have identical dimensions."
        )

    print(f"  Original size:  {H_orig} × {W_orig}")
    print(f"  RGB range:      [{left_rgb.min().item():.3f}, {left_rgb.max().item():.3f}]")
    print(f"  NIR range:      [{right_nir.min().item():.3f}, {right_nir.max().item():.3f}]")

    # ── Pad to multiple of feature_scale ───────────────────
    # Add batch dim → [1, C, H, W]
    left_4d = left_rgb.unsqueeze(0)
    right_4d = right_nir.unsqueeze(0)

    left_4d, (pad_h, pad_w) = _pad_to_multiple(left_4d, feature_scale)
    right_4d, _ = _pad_to_multiple(right_4d, feature_scale)
    H_pad, W_pad = left_4d.shape[2], left_4d.shape[3]
    if pad_h > 0 or pad_w > 0:
        print(f"  Padded size:    {H_pad} × {W_pad}  "
              f"(pad: h={pad_h}, w={pad_w})")

    # ── Build model ────────────────────────────────────────
    print(f"\n[2] Building StereoBaseline ...")
    model = build_stereo_baseline(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,}")

    # ── Load weights ───────────────────────────────────────
    print(f"\n[3] Loading checkpoint ...")
    ckpt, src_key = _load_baseline_weights(ckpt_path, model, map_location="cpu")
    ckpt_epoch = ckpt.get("epoch", "?")
    ckpt_type = ckpt.get("checkpoint_type", "?")
    ckpt_metrics = ckpt.get("metrics", {})
    print(f"  Source:           '{src_key}'")
    print(f"  Checkpoint type:  {ckpt_type}")
    print(f"  Saved epoch:      {ckpt_epoch}")
    if ckpt_metrics:
        for k, v in ckpt_metrics.items():
            print(f"  Saved {k}: {v}")

    # ── Inference ──────────────────────────────────────────
    print(f"\n[4] Running inference ...")
    model.to(device)
    model.eval()

    left_dev = left_4d.to(device)
    right_dev = right_4d.to(device)

    t_infer_start = time.time()
    with torch.no_grad():
        if amp_enabled:
            with torch.cuda.amp.autocast():
                out = model(left_dev, right_dev)
        else:
            out = model(left_dev, right_dev)
    t_infer = time.time() - t_infer_start

    disp_pred = out["disp_pred"]  # [1, H_pad, W_pad]

    # ── Unpad ──────────────────────────────────────────────
    disp_pred = _unpad(disp_pred, pad_h, pad_w)  # [1, H_orig, W_orig]
    disp_pred = disp_pred.squeeze(0)              # [H_orig, W_orig]

    # ── Sanity checks ──────────────────────────────────────
    assert disp_pred.shape == (H_orig, W_orig), (
        f"Output shape mismatch: expected ({H_orig},{W_orig}), "
        f"got {tuple(disp_pred.shape)}"
    )
    assert torch.isfinite(disp_pred).all(), "disp_pred contains NaN or Inf"

    disp_np = disp_pred.cpu().numpy().astype(np.float32)
    disp_min = float(disp_np.min())
    disp_max = float(disp_np.max())
    disp_mean = float(disp_np.mean())
    disp_std = float(disp_np.std())

    # ── Visualisation range ───────────────────────────────
    if args.vis_min is not None and args.vis_max is not None:
        vis_vmin, vis_vmax = args.vis_min, args.vis_max
    elif args.vis_min is not None:
        _, vis_vmax = compute_robust_range(
            disp_np, args.robust_percentile_low, args.robust_percentile_high)
        vis_vmin = args.vis_min
    elif args.vis_max is not None:
        vis_vmin, _ = compute_robust_range(
            disp_np, args.robust_percentile_low, args.robust_percentile_high)
        vis_vmax = args.vis_max
    else:
        vis_vmin, vis_vmax = compute_robust_range(
            disp_np, args.robust_percentile_low, args.robust_percentile_high)

    t_total = time.time() - t_start
    print(f"  Inference time:  {t_infer:.3f}s")
    print(f"  Total time:      {t_total:.3f}s")
    print(f"  Output shape:    {tuple(disp_pred.shape)}")
    print(f"  Disparity stats: min={disp_min:.3f}  max={disp_max:.3f}  "
          f"mean={disp_mean:.3f}  std={disp_std:.3f} px")
    print(f"  Viz range:       [{vis_vmin:.2f}, {vis_vmax:.2f}] px  "
          f"(colormap='{args.colormap}')")

    # ── Save outputs ───────────────────────────────────────
    print(f"\n[5] Saving outputs ...")

    saved_files = []

    # Pseudocolor PNG (matplotlib, no axes)
    if args.save_pseudocolor:
        pp_path = os.path.join(out_dir, f"{left_stem}_disp_pseudocolor.png")
        save_pseudocolor(disp_np, pp_path, vmin=vis_vmin, vmax=vis_vmax,
                         cmap=args.colormap)
        saved_files.append(pp_path)
        print(f"  Pseudocolor:   {pp_path}")

    # Colorbar figure PNG (matplotlib, with colorbar)
    if args.save_colorbar:
        cb_path = os.path.join(out_dir, f"{left_stem}_disp_colorbar.png")
        save_colorbar_figure(disp_np, cb_path, vmin=vis_vmin, vmax=vis_vmax,
                             cmap=args.colormap)
        saved_files.append(cb_path)
        print(f"  Colorbar fig:  {cb_path}")

    # Legacy colormap PNG (OpenCV)
    if args.save_colormap:
        cmap_path = os.path.join(out_dir, f"{left_stem}_disp_colormap.png")
        save_colormap(disp_np, cmap_path, vmin=0, vmax=args.max_disp_vis)
        saved_files.append(cmap_path)
        print(f"  Colormap:      {cmap_path}")

    # Raw npy
    if args.save_npy:
        npy_path = os.path.join(out_dir, f"{left_stem}_disp.npy")
        np.save(npy_path, disp_np)
        saved_files.append(npy_path)
        print(f"  Disparity:     {npy_path}")

    # Overlay
    if args.save_overlay:
        ov_path = os.path.join(out_dir, f"{left_stem}_overlay.png")
        left_rgb_np = left_rgb.permute(1, 2, 0).cpu().numpy()  # [H, W, 3]
        save_overlay(left_rgb_np, disp_np, ov_path,
                     vmin=0, vmax=args.max_disp_vis)
        saved_files.append(ov_path)
        print(f"  Overlay:       {ov_path}")

    # Save a copy of left_rgb for reference
    ref_path = os.path.join(out_dir, f"{left_stem}_left_rgb.png")
    left_rgb_np = left_rgb.permute(1, 2, 0).cpu().numpy()
    save_image(left_rgb_np, ref_path)
    saved_files.append(ref_path)
    print(f"  Left RGB:      {ref_path}")

    # ── Summary JSON ───────────────────────────────────────
    summary = {
        "left_rgb_path": os.path.abspath(args.left_rgb),
        "right_nir_path": os.path.abspath(args.right_nir),
        "config_path": os.path.abspath(config_path),
        "checkpoint_path": os.path.abspath(ckpt_path),
        "checkpoint_epoch": ckpt_epoch,
        "checkpoint_type": ckpt_type,
        "device": str(device),
        "amp": amp_enabled,
        "input_shape": [int(H_orig), int(W_orig)],
        "padded_shape": [int(H_pad), int(W_pad)],
        "output_shape": [int(H_orig), int(W_orig)],
        "feature_scale": int(feature_scale),
        "max_disp": int(max_disp),
        "disparity_min_px": disp_min,
        "disparity_max_px": disp_max,
        "disparity_mean_px": disp_mean,
        "disparity_std_px": disp_std,
        "visualization_min": round(vis_vmin, 4),
        "visualization_max": round(vis_vmax, 4),
        "colormap_name": args.colormap,
        "inference_time_s": round(t_infer, 4),
        "total_time_s": round(t_total, 4),
        "saved_files": [os.path.abspath(f) for f in saved_files],
    }
    summary_path = os.path.join(out_dir, "infer_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"  Summary:       {summary_path}")

    print(f"\n{'=' * 60}")
    print("Done.")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
