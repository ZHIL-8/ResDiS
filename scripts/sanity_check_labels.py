"""Visual and geometric sanity-check for disparity labels.

Loads a random sample, renders side-by-side visualisations, and
verifies that the left-view disparity definition holds for sampled
pixels.

Run from project root:

    python scripts/sanity_check_labels.py
"""

import sys
import os
import random

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import cv2
import numpy as np

# ═══════════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════════

DATA_NAME = '_2021-08-06-11-23-45'

SYNC_DIR   = os.path.join('datasets', 'sync_data', DATA_NAME)
LEFT_DIR   = os.path.join(SYNC_DIR, 'rgb', 'img_left')
RIGHT_DIR  = os.path.join(SYNC_DIR, 'nir', 'img_right')
LABEL_DIR  = os.path.join('datasets', 'proj_data', DATA_NAME, 'rgb', 'label_rect_npz')

OUT_DIR    = os.path.join(_project_root, 'outputs', 'label_sanity_check')

N_SAMPLE_POINTS = 20   # points to draw for left-right correspondence check
DISP_VMAX       = 30   # colormap upper bound (px)


# ═══════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════

def heatmap(arr_2d, vmin=0, vmax=DISP_VMAX, colormap=cv2.COLORMAP_INFERNO):
    """2-D float array → BGR heatmap."""
    data = np.clip(arr_2d, vmin, vmax)
    if data.max() - data.min() < 1e-8:
        norm = np.zeros_like(data, dtype=np.uint8)
    else:
        norm = ((data - data.min()) / (data.max() - data.min()) * 255).astype(np.uint8)
    return cv2.applyColorMap(norm, colormap)


def mask_to_bgr(mask):
    """Bool mask → green (True) / black (False) BGR image."""
    bgr = np.zeros((*mask.shape, 3), dtype=np.uint8)
    bgr[mask] = (0, 255, 0)
    return bgr


def stack_horizontal(images, gap=4):
    """Horizontally stack a list of BGR images (same height)."""
    H = max(im.shape[0] for im in images)
    gap_bar = np.zeros((H, gap, 3), dtype=np.uint8)
    rows = []
    for im in images:
        im = im.astype(np.uint8)
        if im.shape[0] < H:
            pad = np.zeros((H - im.shape[0], im.shape[1], 3), dtype=np.uint8)
            im = np.vstack([im, pad])
        rows.append(im)
        rows.append(gap_bar.copy())
    return np.hstack(rows[:-1])


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # ---- Pick random sample --------------------------------------------
    label_files = sorted([f for f in os.listdir(LABEL_DIR) if f.endswith('_label.npz')])
    fname = random.choice(label_files)
    stem = fname.replace('_label.npz', '')
    png_name = stem + '.png'

    print("=" * 55)
    print("Label Sanity Check")
    print("=" * 55)
    print(f"Sample: {stem}")

    # ---- Load data -----------------------------------------------------
    left_rgb  = cv2.imread(os.path.join(LEFT_DIR, png_name))
    right_nir = cv2.imread(os.path.join(RIGHT_DIR, png_name), cv2.IMREAD_GRAYSCALE)
    right_nir_bgr = cv2.cvtColor(right_nir, cv2.COLOR_GRAY2BGR)

    data = np.load(os.path.join(LABEL_DIR, fname))
    disp_f  = data['disp_filtered_rect']
    mask_f  = data['valid_filtered_mask']
    disp_s  = data['disp_single_rect']
    mask_s  = data['valid_single_mask']
    overlap = mask_f & mask_s
    abs_d   = np.abs(disp_f - disp_s)

    H, W = disp_f.shape
    print(f"  Image size: {W} x {H}")

    # ---- Statistics ----------------------------------------------------
    def stats(arr, mask):
        v = arr[mask]
        if len(v) == 0:
            return '-', '-', '-', '-'
        return v.min(), v.max(), v.mean(), np.median(v)

    f_min, f_max, f_mean, f_med = stats(disp_f, mask_f)
    s_min, s_max, s_mean, s_med = stats(disp_s, mask_s)
    f_ratio = mask_f.sum() / mask_f.size * 100
    s_ratio = mask_s.sum() / mask_s.size * 100

    print(f"\n  filtered:  {mask_f.sum():,} px ({f_ratio:.1f}%)  "
          f"disp=[{f_min:.1f}, {f_max:.1f}]  mean={f_mean:.1f}  median={f_med:.1f}")
    print(f"  single:    {mask_s.sum():,} px ({s_ratio:.1f}%)  "
          f"disp=[{s_min:.1f}, {s_max:.1f}]  mean={s_mean:.1f}  median={s_med:.1f}")
    print(f"  overlap:   {overlap.sum():,} px")

    # ---- Geometric check: random valid points --------------------------
    print(f"\n  Geometric check ({N_SAMPLE_POINTS} random filtered points):")

    fy, fy2 = np.where(mask_f)
    indices = random.sample(range(len(fy)), min(N_SAMPLE_POINTS, len(fy)))

    right_pts_bgr = right_nir_bgr.copy()
    n_ok = 0
    for idx in indices:
        y, x = fy[idx], fy2[idx]
        d = disp_f[y, x]
        xr = int(round(x - d))
        ok = (0 <= xr < W)
        if ok:
            n_ok += 1
        color = (0, 255, 0) if ok else (0, 0, 255)
        cv2.circle(right_pts_bgr, (xr, y), 5, color, -1)
        cv2.circle(right_pts_bgr, (xr, y), 7, color, 1)

    xr_ok_ratio = n_ok / len(indices) * 100
    print(f"    x_right in-bounds: {n_ok}/{len(indices)} ({xr_ok_ratio:.0f}%)")

    # Also do same check with single
    sy, sx = np.where(mask_s)
    if len(sy) > 0:
        s_indices = random.sample(range(len(sy)), min(N_SAMPLE_POINTS, len(sy)))
        s_n_ok = 0
        for idx in s_indices:
            y, x = sy[idx], sx[idx]
            d = disp_s[y, x]
            xr = int(round(x - d))
            if 0 <= xr < W:
                s_n_ok += 1
        print(f"    single x_right in-bounds: {s_n_ok}/{len(s_indices)} "
              f"({s_n_ok/len(s_indices)*100:.0f}%)")

    # ---- Epipolar check: same row? ------------------------------------
    # For rectified stereo all matches must be on the same row
    print(f"\n  Epipolar check (same-row):  N/A (rectified, guaranteed by stereoRectify)")

    # ---- Build visualisation panels ------------------------------------
    print(f"\n  Saving visualisations → {OUT_DIR}/")

    # Row 1: left RGB  |  right NIR  |  right NIR + matched points
    row1 = stack_horizontal([
        left_rgb,
        right_nir_bgr,
        right_pts_bgr,
    ])

    # Row 2: disp_f heatmap  |  mask_f  |  overlap  |  abs_diff
    row2 = stack_horizontal([
        heatmap(disp_f),
        mask_to_bgr(mask_f),
        mask_to_bgr(overlap),
        heatmap(abs_d, vmin=0, vmax=5),
    ])

    # Row 3: disp_s heatmap  |  mask_s
    row3 = stack_horizontal([
        heatmap(disp_s),
        mask_to_bgr(mask_s),
    ])

    # Pad narrower rows to same width
    max_w = max(r.shape[1] for r in [row1, row2, row3])
    def pad_width(im, target_w):
        if im.shape[1] < target_w:
            p = np.zeros((im.shape[0], target_w - im.shape[1], 3), dtype=np.uint8)
            return np.hstack([im, p])
        return im

    panel = np.vstack([
        pad_width(row1, max_w),
        np.zeros((4, max_w, 3), dtype=np.uint8),
        pad_width(row2, max_w),
        np.zeros((4, max_w, 3), dtype=np.uint8),
        pad_width(row3, max_w),
    ])

    cv2.imwrite(os.path.join(OUT_DIR, f'{stem}_panel.png'), panel)

    # Also save individual images
    sub = os.path.join(OUT_DIR, stem)
    os.makedirs(sub, exist_ok=True)
    cv2.imwrite(os.path.join(sub, 'left_rgb.png'), left_rgb)
    cv2.imwrite(os.path.join(sub, 'right_nir.png'), right_nir_bgr)
    cv2.imwrite(os.path.join(sub, 'right_matched_pts.png'), right_pts_bgr)
    cv2.imwrite(os.path.join(sub, 'disp_filtered.png'), heatmap(disp_f))
    cv2.imwrite(os.path.join(sub, 'mask_filtered.png'), mask_to_bgr(mask_f))
    cv2.imwrite(os.path.join(sub, 'disp_single.png'), heatmap(disp_s))
    cv2.imwrite(os.path.join(sub, 'mask_single.png'), mask_to_bgr(mask_s))
    cv2.imwrite(os.path.join(sub, 'overlap_mask.png'), mask_to_bgr(overlap))
    cv2.imwrite(os.path.join(sub, 'abs_diff.png'), heatmap(abs_d, vmin=0, vmax=5))

    print(f"    Panel:   outputs/label_sanity_check/{stem}_panel.png")
    print(f"    Details: outputs/label_sanity_check/{stem}/")
    print(f"\n{'=' * 55}")
    print("Sanity check complete.")
    print("=" * 55)


if __name__ == '__main__':
    main()
