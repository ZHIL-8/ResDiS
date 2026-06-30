"""Sanity-check: feature extraction → group-wise correlation volume.

Loads a RANDOM RGB–NIR pair from the dataset, extracts features,
builds the GWC volume, prints statistics, and saves disparity-slice
heatmaps.

All parameters are configured below — just run:

    python scripts/sanity_check_gwc_volume.py
"""

import sys
import os
import random

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import cv2
import numpy as np
import torch

from feature.extractor import RGBNIRResNet34FeatureExtractor
from cost_volume.gwc_volume import GWCVolumeBuilder


# ═══════════════════════════════════════════════════════════════════════
# Config  (edit these paths / values as needed)
# ═══════════════════════════════════════════════════════════════════════

DATA_DIR = os.path.join(
    _project_root, 'datasets', 'sync_data', '_2021-08-06-11-23-45'
)
LEFT_DIR  = os.path.join(DATA_DIR, 'rgb', 'img_left')
RIGHT_DIR = os.path.join(DATA_DIR, 'nir', 'img_right')

WEIGHT_PATH = os.path.join(
    _project_root, 'feature', 'pretrained_weight', 'resnet34.bin'
)

MAX_DISP       = 192
FEATURE_SCALE  = 4
NUM_GROUPS     = 8

# Which disparity slices to visualise
DISP_SLICES = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]

# Output directory
OUT_DIR = os.path.join(_project_root, 'outputs', 'gwc_sanity_check')


# ═══════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════

def load_image_as_tensor(path, mode='rgb'):
    """[1, C, H, W] float32 in [0, 1]."""
    if mode == 'rgb':
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(img).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    else:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        tensor = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0) / 255.0
    return tensor


def save_slice_heatmap(data_2d, out_path):
    """Min-max normalise → INFERNO colormap → save."""
    vmin, vmax = data_2d.min(), data_2d.max()
    if vmax - vmin < 1e-8:
        norm = np.zeros_like(data_2d, dtype=np.uint8)
    else:
        norm = ((data_2d - vmin) / (vmax - vmin) * 255).astype(np.uint8)
    heat = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    cv2.imwrite(out_path, heat)


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 55)
    print("GWC Volume — Sanity Check")
    print("=" * 55)

    # ---- 1. Pick a random image pair ----
    left_names  = sorted(os.listdir(LEFT_DIR))
    right_names = sorted(os.listdir(RIGHT_DIR))
    assert left_names == right_names, "Left / right file lists differ!"
    total = len(left_names)

    idx = random.randint(0, total - 1)
    fname = left_names[idx]

    left_path  = os.path.join(LEFT_DIR,  fname)
    right_path = os.path.join(RIGHT_DIR, fname)

    print(f"\n[1] Random image pair  (index={idx} / {total})")
    print(f"    left_rgb:  {left_path}")
    print(f"    right_nir: {right_path}")

    left_rgb  = load_image_as_tensor(left_path,  mode='rgb')
    right_nir = load_image_as_tensor(right_path, mode='nir')

    print(f"    left_rgb:  {tuple(left_rgb.shape)}  [{left_rgb.dtype}]")
    print(f"    right_nir: {tuple(right_nir.shape)}  [{right_nir.dtype}]")

    # ---- 2. Feature extractor ----
    print(f"\n[2] Building feature extractor ...")
    extractor = RGBNIRResNet34FeatureExtractor(WEIGHT_PATH, debug=False)
    extractor.eval()

    # ---- 3. Extract features ----
    print(f"\n[3] Extracting features ...")
    with torch.no_grad():
        F_L, F_R = extractor(left_rgb, right_nir)

    print(f"    F_L:  {tuple(F_L.shape)}")
    print(f"    F_R:  {tuple(F_R.shape)}")

    # ---- 4. Build GWC volume ----
    print(f"\n[4] Building GWC volume (max_disp={MAX_DISP}) ...")
    builder = GWCVolumeBuilder(
        max_disp=MAX_DISP, feature_scale=FEATURE_SCALE, num_groups=NUM_GROUPS
    )

    with torch.no_grad():
        volume = builder(F_L, F_R, check_finite=True)

    _, G, D, Hf, Wf = volume.shape
    print(f"    volume:  {tuple(volume.shape)}")
    print(f"      groups={G},  disparities={D},  Hf={Hf},  Wf={Wf}")

    # ---- 5. Statistics ----
    print(f"\n[5] Volume statistics:")
    v = volume.float()
    print(f"    min:     {v.min().item():.6f}")
    print(f"    max:     {v.max().item():.6f}")
    print(f"    mean:    {v.mean().item():.6f}")
    print(f"    std:     {v.std().item():.6f}")
    print(f"    NaN:     {torch.isnan(v).any().item()}")
    print(f"    Inf:     {torch.isinf(v).any().item()}")
    print(f"    contiguous: {volume.is_contiguous()}")

    # ---- 6. Save disparity-slice heatmaps ----
    #   volume.mean(dim=1) averages over the 8 groups, collapsing
    #   [B, 8, D, Hf, Wf] → [B, D, Hf, Wf].  Each [Hf, Wf] slice at
    #   disparity d shows the mean correlation strength at that disparity
    #   for every pixel.  The slices are min-max normalised individually
    #   and rendered with the INFERNO colormap (dark = low correlation,
    #   yellow = high correlation).

    print(f"\n[6] Saving disparity-slice heatmaps to {OUT_DIR}/ ...")

    vol_mean = volume.mean(dim=1).squeeze(0)               # [D, Hf, Wf]
    vol_np = vol_mean.cpu().numpy()

    base_name = os.path.splitext(fname)[0]

    for d in DISP_SLICES:
        if d >= D:
            break
        out_name = f'{base_name}_disparity_d{d:02d}.png'
        out_path = os.path.join(OUT_DIR, out_name)
        save_slice_heatmap(vol_np[d], out_path)
        print(f"    saved: {out_name}")

    print("\n" + "=" * 55)
    print("Sanity check complete.")
    print("=" * 55)


if __name__ == '__main__':
    main()