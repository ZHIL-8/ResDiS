"""Stereo dataset: rectified images + disparity labels.

    # Legacy auto-split:
    dataset = StereoDataset(crop_size=(256, 512))
    sample  = dataset[0]

    # Split-file-driven:
    dataset = StereoDataset(ids=train_ids, manifest_lookup=manifest, crop_size=(256, 512))
    sample  = dataset[0]

    # sample.left_rgb        [3,  H, W]  float32  (0-1)
    # sample.right_nir       [1,  H, W]  float32  (0-1)
    # sample.disp_filtered   [H, W]      float32  (px)
    # sample.valid_filtered  [H, W]      bool
    # sample.disp_single     [H, W]      float32  (px)
    # sample.valid_single    [H, W]      bool
    # sample.sample_id       str
"""

import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from utils.stereo_geometry import build_stereo_valid_mask, stereo_mask_stats


class StereoDataset(Dataset):
    def __init__(self, crop_size=None, debug=False,
                 left_dir=None, right_dir=None, label_dir=None,
                 ids=None, id_to_dirs=None,
                 manifest_lookup=None,
                 use_random_crop=True,
                 use_center_crop=False,
                 max_disp=None,
                 min_disp=0.0,
                 filter_right_oob=True):
        """
        Args:
            crop_size:       (H_crop, W_crop) or None for full image.
            debug:           if True, prints stats for the first __getitem__ call.
            left_dir:        explicit path (single-scene, legacy fallback).
            right_dir:       explicit path (single-scene, legacy fallback).
            label_dir:       explicit path (single-scene, legacy fallback).
            ids:             explicit list of sample IDs (e.g. "scene/000042").
            id_to_dirs:      dict: id -> (left_dir, right_dir, label_dir).
                             Legacy multi-scene directory map.
            manifest_lookup: dict: sample_id -> {"left_rgb_path": ..., "right_nir_path": ..., "label_path": ...}.
                             New split-file-driven path resolution.  Takes precedence over id_to_dirs.
            use_random_crop: if True (default), random-crop the image.
            use_center_crop: if True, center-crop the image (val mode).
                             If both False, return full image.
        """
        self.crop_size = crop_size
        self.debug = debug
        self._debug_done = False
        self.use_random_crop = use_random_crop
        self.use_center_crop = use_center_crop
        self.max_disp = max_disp
        self.min_disp = min_disp
        self.filter_right_oob = filter_right_oob

        # ---- Manifest lookup (new split-file-driven path) ----
        self.manifest_lookup = manifest_lookup  # None or dict

        # ---- Legacy single-scene default paths ----
        if left_dir is None and manifest_lookup is None:
            data_name = '_2021-08-06-11-23-45'
            sync_dir = os.path.join('datasets', 'sync_data', data_name)
            proj_dir = os.path.join('datasets', 'proj_data', data_name)
            left_dir = os.path.join(sync_dir, 'rgb', 'img_left')
            right_dir = os.path.join(sync_dir, 'nir', 'img_right')
            label_dir = os.path.join(proj_dir, 'rgb', 'label_rect_npz')

        self.left_dir = left_dir
        self.right_dir = right_dir
        self.label_dir = label_dir

        # ---- Legacy multi-scene directory map ----
        self.id_to_dirs = id_to_dirs  # None or dict

        # ---- Collect or accept sample IDs ----
        if ids is not None:
            self.ids = list(ids)
        elif manifest_lookup is not None:
            self.ids = sorted(manifest_lookup.keys())
        elif id_to_dirs is not None:
            self.ids = sorted(id_to_dirs.keys())
        else:
            left_files = sorted(os.listdir(self.left_dir))
            right_files = sorted(os.listdir(self.right_dir))
            label_files = sorted([f for f in os.listdir(self.label_dir)
                                  if f.endswith('_label.npz')])
            left_stems = {f.replace('.png', '') for f in left_files}
            right_stems = {f.replace('.png', '') for f in right_files}
            label_stems = {f.replace('_label.npz', '') for f in label_files}
            self.ids = sorted(left_stems & right_stems & label_stems)

        # Reporting
        n_scenes = 1
        if manifest_lookup is not None:
            scenes = set()
            for sid in self.ids:
                parts = sid.split("/")
                if len(parts) >= 2:
                    scenes.add(parts[0])
            n_scenes = len(scenes) if scenes else 1
            print(f"StereoDataset: {len(self.ids)} samples "
                  f"from {n_scenes} scene(s)  [split-file]")
        elif id_to_dirs is not None:
            n_scenes = len(set(d[0] for d in id_to_dirs.values()))
            print(f"StereoDataset: {len(self.ids)} samples "
                  f"from {n_scenes} scene(s)")
        else:
            n_left = len(os.listdir(self.left_dir))
            n_right = len(os.listdir(self.right_dir))
            n_label = len([f for f in os.listdir(self.label_dir)
                           if f.endswith('_label.npz')])
            print(f"StereoDataset: {len(self.ids)} samples  "
                  f"(left={n_left}, right={n_right}, labels={n_label})")
        if crop_size:
            mode = "center" if use_center_crop else ("random" if use_random_crop else "full")
            print(f"  crop: {crop_size[0]} x {crop_size[1]}  ({mode})")

    def _get_paths(self, sid):
        """Return (left_path, right_path, label_path) for a sample id."""
        if self.manifest_lookup is not None:
            info = self.manifest_lookup[sid]
            return (info["left_rgb_path"], info["right_nir_path"],
                    info["label_path"])

        # Legacy path
        left_d, right_d, label_d = self._get_dirs(sid)
        stem = sid.split("/")[-1] if "/" in sid else sid
        return (os.path.join(left_d, f"{stem}.png"),
                os.path.join(right_d, f"{stem}.png"),
                os.path.join(label_d, f"{stem}_label.npz"))

    def _get_dirs(self, sid):
        """Return (left_dir, right_dir, label_dir) for a sample id (legacy)."""
        if self.id_to_dirs is not None:
            return self.id_to_dirs[sid]
        return self.left_dir, self.right_dir, self.label_dir

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        sid = self.ids[index]

        left_path, right_path, label_path = self._get_paths(sid)
        stem = sid.split("/")[-1] if "/" in sid else sid

        # ---- Load images ----
        left_bgr = cv2.imread(left_path)
        right_gray = cv2.imread(right_path, cv2.IMREAD_GRAYSCALE)

        if left_bgr is None:
            raise FileNotFoundError(f"Left image not found: {left_path}")
        if right_gray is None:
            raise FileNotFoundError(f"Right image not found: {right_path}")

        # RGB, float32 [0, 1]
        left_rgb = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB)
        left_t   = torch.from_numpy(left_rgb).float().permute(2, 0, 1) / 255.0  # [3, H, W]

        # NIR, float32 [0, 1], single channel
        right_t  = torch.from_numpy(right_gray).float().unsqueeze(0) / 255.0     # [1, H, W]

        # ---- Load labels ----
        label_data = np.load(label_path)
        disp_f  = torch.from_numpy(label_data['disp_filtered_rect'].copy()).float()
        valid_f = torch.from_numpy(label_data['valid_filtered_mask'].copy()).bool()
        disp_s  = torch.from_numpy(label_data['disp_single_rect'].copy()).float()
        valid_s = torch.from_numpy(label_data['valid_single_mask'].copy()).bool()

        # ---- Crop ----
        if self.crop_size is not None:
            H_crop, W_crop = self.crop_size
            _, H, W = left_t.shape
            assert H >= H_crop and W >= W_crop, \
                f"Image ({H}x{W}) smaller than crop ({H_crop}x{W_crop})"

            if self.use_center_crop:
                top  = (H - H_crop) // 2
                left = (W - W_crop) // 2
            elif self.use_random_crop:
                top  = random.randint(0, H - H_crop)
                left = random.randint(0, W - W_crop)
            else:
                top, left = 0, 0  # should not reach here

            left_t  = left_t [:, top:top + H_crop, left:left + W_crop]
            right_t = right_t[:, top:top + H_crop, left:left + W_crop]
            disp_f  = disp_f [   top:top + H_crop, left:left + W_crop]
            valid_f = valid_f[   top:top + H_crop, left:left + W_crop]
            disp_s  = disp_s [   top:top + H_crop, left:left + W_crop]
            valid_s = valid_s[   top:top + H_crop, left:left + W_crop]

        valid_f_raw = valid_f.clone()
        valid_s_raw = valid_s.clone()
        if self.filter_right_oob:
            width = right_t.shape[-1]
            valid_f = build_stereo_valid_mask(
                disp_f, valid_f, max_disp=self.max_disp, width=width,
                scale=1.0, min_disp=self.min_disp,
            )
            valid_s = build_stereo_valid_mask(
                disp_s, valid_s, max_disp=self.max_disp, width=width,
                scale=1.0, min_disp=self.min_disp,
            )
        stats_f = stereo_mask_stats(valid_f_raw, valid_f)
        stats_s = stereo_mask_stats(valid_s_raw, valid_s)

        # ---- Debug ----
        if self.debug and not self._debug_done:
            self._debug_done = True
            print(f"\n[StereoDataset DEBUG]  first sample: {stem}")
            print(f"  left_rgb:         {tuple(left_t.shape)}  "
                  f"[{left_t.min():.3f}, {left_t.max():.3f}]")
            print(f"  right_nir:        {tuple(right_t.shape)}  "
                  f"[{right_t.min():.3f}, {right_t.max():.3f}]")
            print(f"  disp_filtered:    {tuple(disp_f.shape)}  "
                  f"valid={valid_f.sum().item():,} px  "
                  f"range=[{disp_f[valid_f].min().item():.1f}, "
                  f"{disp_f[valid_f].max().item():.1f}]")
            print(f"  disp_single:      {tuple(disp_s.shape)}  "
                  f"valid={valid_s.sum().item():,} px")
            print(f"  valid_filtered:   before={stats_f['valid_before']:,} "
                  f"after={stats_f['valid_after']:,} "
                  f"removed={stats_f['removed']:,}")
            print(f"  valid_single:     before={stats_s['valid_before']:,} "
                  f"after={stats_s['valid_after']:,} "
                  f"removed={stats_s['removed']:,}")
            print(f"  sample_id:        {sid}")

        return dict(
            left_rgb        = left_t,        # [3, H, W]  float32
            right_nir       = right_t,       # [1, H, W]  float32
            disp_filtered   = disp_f,        # [H, W]     float32
            valid_filtered  = valid_f,       # [H, W]     bool
            valid_filtered_raw = valid_f_raw,
            disp_single     = disp_s,        # [H, W]     float32
            valid_single    = valid_s,       # [H, W]     bool
            valid_single_raw = valid_s_raw,
            sample_id       = sid,
        )


def collate_fn(batch):
    """Stack a list of dicts returned by StereoDataset into a batch dict."""
    return dict(
        left_rgb        = torch.stack([s['left_rgb']        for s in batch]),
        right_nir       = torch.stack([s['right_nir']       for s in batch]),
        disp_filtered   = torch.stack([s['disp_filtered']   for s in batch]),
        valid_filtered  = torch.stack([s['valid_filtered']  for s in batch]),
        valid_filtered_raw = torch.stack([
            s.get('valid_filtered_raw', s['valid_filtered']) for s in batch
        ]),
        disp_single     = torch.stack([s['disp_single']     for s in batch]),
        valid_single    = torch.stack([s['valid_single']    for s in batch]),
        valid_single_raw = torch.stack([
            s.get('valid_single_raw', s['valid_single']) for s in batch
        ]),
        sample_id       = [s['sample_id'] for s in batch],
    )
