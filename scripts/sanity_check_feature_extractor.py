"""Manual sanity-check for RGBNIRResNet34FeatureExtractor.

Loads a real RGB–NIR image pair, runs feature extraction, prints
statistics, and saves feature visualisations.

Run from project root:
    python scripts/sanity_check_feature_extractor.py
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
import torch.nn.functional as F
from sklearn.decomposition import PCA

from feature.extractor import RGBNIRResNet34FeatureExtractor


# ---- Config --------------------------------------------------------------

DATA_DIR = os.path.join(
    _project_root, 'datasets', 'sync_data', '_2021-08-06-11-23-45'
)
LEFT_DIR = os.path.join(DATA_DIR, 'rgb', 'img_left')
RIGHT_DIR = os.path.join(DATA_DIR, 'nir', 'img_right')

WEIGHT_PATH = os.path.join(
    _project_root, 'feature', 'pretrained_weight', 'resnet34.bin'
)

OUT_DIR = os.path.join(_project_root, 'outputs', 'feature_sanity_check')

N_CHANNELS_TO_VIS = 8


# ---- Helpers -------------------------------------------------------------

def load_image_pair(index=0):
    """Load an RGB(left) + NIR(right) pair by index."""
    left_names = sorted(os.listdir(LEFT_DIR))
    right_names = sorted(os.listdir(RIGHT_DIR))
    assert left_names[index] == right_names[index], \
        f"Name mismatch at index {index}"

    fname = left_names[index]
    rgb = cv2.imread(os.path.join(LEFT_DIR, fname), cv2.IMREAD_COLOR)
    nir = cv2.imread(os.path.join(RIGHT_DIR, fname), cv2.IMREAD_GRAYSCALE)

    # To tensor: RGB [1, 3, H, W] float32 in [0, 1]
    rgb_t = torch.from_numpy(rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    nir_t = torch.from_numpy(nir).float().unsqueeze(0).unsqueeze(0) / 255.0

    return rgb_t, nir_t, fname


def visualise_channels(feature_map, tag, base_name, n_channels=N_CHANNELS_TO_VIS):
    """Save heatmaps of the top-N highest-variance channels.

    Args:
        feature_map: [1, C, H, W] tensor.
        tag:        'F_L' or 'F_R' label.
        base_name:  Source image stem (e.g., '000000') for file naming.
        n_channels: Number of channels to visualise.
    """
    feat = feature_map[0].cpu().numpy()         # [C, H, W]
    C = feat.shape[0]
    n = min(n_channels, C)

    # Pick channels with highest spatial variance (most informative)
    var = feat.reshape(C, -1).var(axis=1)       # [C]
    top_indices = np.argsort(var)[::-1][:n]      # descending

    for idx in top_indices:
        ch = feat[idx]
        ch_norm = (ch - ch.min()) / (ch.max() - ch.min() + 1e-8)
        ch_uint8 = (ch_norm * 255).astype(np.uint8)
        out_name = f'{base_name}_{tag}_ch{idx:02d}.png'
        cv2.imwrite(os.path.join(OUT_DIR, out_name), ch_uint8)


def visualise_pca(feature_map, tag, base_name, n_components=3):
    """PCA-compress [1, C, H, W] → [H, W, n_components] colour image.

    Fits PCA on this feature map alone — good for seeing internal structure,
    but colours are NOT comparable across F_L / F_R.
    """
    C, H, W = feature_map.shape[1], feature_map.shape[2], feature_map.shape[3]
    feat_flat = feature_map[0].permute(1, 2, 0).reshape(-1, C).cpu().numpy()

    pca = PCA(n_components=n_components)
    projected = pca.fit_transform(feat_flat)

    vis = np.zeros_like(projected)
    for c in range(n_components):
        pc = projected[:, c]
        vis[:, c] = (pc - pc.min()) / (pc.max() - pc.min() + 1e-8) * 255

    vis_img = vis.reshape(H, W, n_components).astype(np.uint8)
    if n_components == 1:
        vis_img = np.repeat(vis_img, 3, axis=2)
    out_name = f'{base_name}_pca_{tag}.png'
    cv2.imwrite(os.path.join(OUT_DIR, out_name),
                cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR))


def visualise_pca_joint(feature_map_L, feature_map_R, base_name, n_components=3):
    """Joint PCA: F_L and F_R share the same PCA fit.

    Concatenates F_L and F_R pixel samples in channel space,
    fits ONE PCA, then projects each feature map back individually.

    This makes colours directly comparable — same colour = same feature
    channel response pattern in both left and right views.
    """
    C = feature_map_L.shape[1]
    H, W = feature_map_L.shape[2], feature_map_L.shape[3]

    # Flatten both to [N, C] and stack → [2×H×W, C]
    flat_L = feature_map_L[0].permute(1, 2, 0).reshape(-1, C).cpu().numpy()  # [H×W, C]
    flat_R = feature_map_R[0].permute(1, 2, 0).reshape(-1, C).cpu().numpy()  # [H×W, C]
    all_feats = np.concatenate([flat_L, flat_R], axis=0)                     # [2H×W, C]

    # Fit ONE PCA on the combined pixel distribution
    pca = PCA(n_components=n_components)
    pca.fit(all_feats)

    # Project F_L and F_R separately through the SAME PCA
    for feat_flat, tag in [(flat_L, 'F_L'), (flat_R, 'F_R')]:
        projected = pca.transform(feat_flat)  # [H×W, n_components]

        # Min-max normalise each PC channel to [0, 255]
        vis = np.zeros_like(projected)
        for c in range(n_components):
            pc = projected[:, c]
            vis[:, c] = (pc - pc.min()) / (pc.max() - pc.min() + 1e-8) * 255

        vis_img = vis.reshape(H, W, n_components).astype(np.uint8)
        if n_components == 1:
            vis_img = np.repeat(vis_img, 3, axis=2)

        out_name = f'{base_name}_pca_joint_{tag}.png'
        cv2.imwrite(os.path.join(OUT_DIR, out_name),
                    cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR))

    # Also save a side-by-side comparison: F_L | F_R
    proj_L = pca.transform(flat_L)
    proj_R = pca.transform(flat_R)
    vis_L = np.zeros_like(proj_L)
    vis_R = np.zeros_like(proj_R)
    for c in range(n_components):
        # Normalise each component jointly over L+R so brightness is comparable
        all_c = np.concatenate([proj_L[:, c], proj_R[:, c]])
        lo, hi = all_c.min(), all_c.max()
        vis_L[:, c] = (proj_L[:, c] - lo) / (hi - lo + 1e-8) * 255
        vis_R[:, c] = (proj_R[:, c] - lo) / (hi - lo + 1e-8) * 255
    img_L = vis_L.reshape(H, W, n_components).astype(np.uint8)
    img_R = vis_R.reshape(H, W, n_components).astype(np.uint8)
    if n_components == 1:
        img_L = np.repeat(img_L, 3, axis=2)
        img_R = np.repeat(img_R, 3, axis=2)

    joined = np.hstack([img_L, img_R])
    out_name = f'{base_name}_pca_joint_sidebyside.png'
    cv2.imwrite(os.path.join(OUT_DIR, out_name),
                cv2.cvtColor(joined, cv2.COLOR_RGB2BGR))


# ---- Main ----------------------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 55)
    print("RGBNIRResNet34FeatureExtractor — Sanity Check")
    print("=" * 55)

    # ---- Build extractor ----
    print("\n[1] Building extractor ...")
    extractor = RGBNIRResNet34FeatureExtractor(WEIGHT_PATH, debug=False)
    extractor.eval()

    # ---- Load a random image pair ----
    total_pairs = len(os.listdir(LEFT_DIR))
    idx = random.randint(0, total_pairs - 1)
    print(f"\n[2] Loading random image pair  (index={idx} / {total_pairs}) ...")
    left_rgb, right_nir, fname = load_image_pair(index=idx)
    print(f"    File:       {fname}")
    print(f"    left_rgb:   {tuple(left_rgb.shape)}  [{left_rgb.dtype}]")
    print(f"    right_nir:  {tuple(right_nir.shape)}  [{right_nir.dtype}]")

    # ---- Forward ----
    print("\n[3] Forward pass ...")
    with torch.no_grad():
        F_L, F_R = extractor(left_rgb, right_nir)

    print(f"    F_L:  {tuple(F_L.shape)}")
    print(f"    F_R:  {tuple(F_R.shape)}")

    # ---- Statistics ----
    print("\n[4] Feature statistics:")
    for name, F in [('F_L', F_L), ('F_R', F_R)]:
        print(f"    {name}:  "
              f"min={F.min().item():.4f}  max={F.max().item():.4f}  "
              f"mean={F.mean().item():.4f}  std={F.std().item():.4f}")

    # ---- L2 norm check ----
    print("\n[5] L2 norm check:")
    for name, F in [('F_L', F_L), ('F_R', F_R)]:
        norms = torch.norm(F, p=2, dim=1)
        dev = (norms - 1.0).abs().max().item()
        status = "OK" if dev < 1e-4 else f"WARNING (dev={dev:.2e})"
        print(f"    {name}:  max deviation from 1.0 = {dev:.2e}  [{status}]")

    # ---- NaN / Inf check ----
    print("\n[6] Finite check:")
    for name, F in [('F_L', F_L), ('F_R', F_R)]:
        ok = torch.isfinite(F).all().item()
        print(f"    {name}:  all finite = {ok}")

    # ---- Save visualisations ----
    base_name = os.path.splitext(fname)[0]      # e.g., '000000'

    print(f"\n[7] Saving visualisations to {OUT_DIR}/ ...")
    print(f"    Image: {base_name}")
    print(f"    Individual channels (top {N_CHANNELS_TO_VIS} by variance) ...")
    visualise_channels(F_L, 'F_L', base_name)
    visualise_channels(F_R, 'F_R', base_name)

    print("    PCA (3 components, per-map) ...")
    visualise_pca(F_L, 'F_L', base_name, n_components=3)
    visualise_pca(F_R, 'F_R', base_name, n_components=3)

    print("    Joint PCA (3 components, shared fit) ...")
    visualise_pca_joint(F_L, F_R, base_name, n_components=3)

    print("\n" + "=" * 55)
    print("Sanity check complete.")
    print("=" * 55)


if __name__ == '__main__':
    main()