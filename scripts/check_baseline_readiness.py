"""Baseline readiness check: visualization + residual statistics for Stage 2 prep.

Saves per-sample visualizations (left_rgb, right_nir, disp_gt, valid_mask,
d0, abs_error) and computes feature-scale residual statistics to validate
the residual_clip_range hyperparameter.

Usage:
    python scripts/check_baseline_readiness.py
    python scripts/check_baseline_readiness.py --config config/baseline.yaml
    python scripts/check_baseline_readiness.py --checkpoint outputs/resdis_baseline/checkpoints/baseline_best_final.pt
    python scripts/check_baseline_readiness.py --max_viz 8 --max_eval 200
"""

import sys
import os
import json
import argparse
from collections import defaultdict

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import cv2
import numpy as np
import torch
from tqdm import tqdm

from utils.config import build_config
from data.build_dataloader import build_dataloaders
from model.build_model import build_stereo_baseline
from model.diffusion.residual_target import mask_aware_downsample_disparity


# ════════════════════════════════════════════════════════════
# Visualization helpers
# ════════════════════════════════════════════════════════════

def _to_np(t):
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().numpy()
    return t


def _save_heatmap(arr_2d, path, vmin=None, vmax=None):
    if vmin is None:
        vmin, vmax = arr_2d.min(), arr_2d.max()
    if vmax - vmin < 1e-8:
        norm = np.zeros_like(arr_2d, dtype=np.uint8)
    else:
        norm = ((np.clip(arr_2d, vmin, vmax) - vmin) /
                (vmax - vmin) * 255).astype(np.uint8)
    cv2.imwrite(path, cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO))


def _save_image(arr_3ch_hwc, path):
    if arr_3ch_hwc.dtype != np.uint8:
        arr_3ch_hwc = (np.clip(arr_3ch_hwc, 0, 1) * 255).astype(np.uint8)
    if arr_3ch_hwc.shape[2] == 3:
        arr_3ch_hwc = cv2.cvtColor(arr_3ch_hwc, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, arr_3ch_hwc)


def _save_binary_mask(arr_2d, path):
    """Save boolean mask as white-on-black PNG."""
    arr = _to_np(arr_2d).astype(np.uint8) * 255
    cv2.imwrite(path, arr)


def _make_panel(left_rgb, right_nir, disp_gt, valid_mask, d0, abs_err,
                vmin_disp=0, vmax_disp=30, vmin_err=0, vmax_err=5):
    """Compose a 2×3 panel image for one sample.

    Layout:
        row 1: left_rgb  | right_nir (×3) | disp_gt
        row 2: d0        | abs_error      | valid_mask
    """
    H, W = left_rgb.shape[:2]

    # Row 1
    left = left_rgb.copy()
    if left.dtype != np.uint8:
        left = (np.clip(left, 0, 1) * 255).astype(np.uint8)

    nir = right_nir.copy()
    if nir.ndim == 2:
        nir = np.stack([nir] * 3, axis=-1)
    elif nir.shape[2] == 1:
        nir = np.repeat(nir, 3, axis=2)
    if nir.dtype != np.uint8:
        nir = (np.clip(nir, 0, 1) * 255).astype(np.uint8)

    def _hm(arr, vmin, vmax):
        a = np.clip(_to_np(arr), vmin, vmax)
        norm = ((a - vmin) / max(vmax - vmin, 1e-8) * 255).astype(np.uint8)
        return cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)

    gt_hm = _hm(disp_gt, vmin_disp, vmax_disp)
    d0_hm = _hm(d0, vmin_disp, vmax_disp)
    err_hm = _hm(abs_err, vmin_err, vmax_err)

    mask_viz = (_to_np(valid_mask).astype(np.uint8) * 255)
    mask_viz = cv2.cvtColor(mask_viz, cv2.COLOR_GRAY2BGR)

    row1 = np.hstack([left, nir, gt_hm])
    row2 = np.hstack([d0_hm, err_hm, mask_viz])

    # Ensure same width
    if row1.shape[1] != row2.shape[1]:
        w = min(row1.shape[1], row2.shape[1])
        row1 = row1[:, :w]
        row2 = row2[:, :w]

    panel = np.vstack([row1, row2])
    return panel


# ════════════════════════════════════════════════════════════
# Residual statistics accumulator
# ════════════════════════════════════════════════════════════

class ResidualStatsAccumulator:
    """Accumulate feature-scale residual statistics across batches.

    Computes residual_low = disp_gt_low - d0_low using mask-aware downsample.
    """

    def __init__(self, feature_scale=4, min_valid_ratio=0.25):
        self.fs = feature_scale
        self.min_valid_ratio = min_valid_ratio
        self.all_abs_residuals = []       # list of float tensors (per batch)
        self.total_valid_low = 0
        self.total_pixels_low = 0
        self.n_samples = 0
        # Per-scene tracking
        self.scene_stats = defaultdict(lambda: {
            "abs_residuals": [], "valid_low": 0, "total_low": 0, "n": 0,
        })

    def update(self, disp_gt_full, valid_gt_mask, d0_low, scene_name="unknown"):
        """Accumulate statistics for one sample.

        Args:
            disp_gt_full:   [H, W] float32, full-res GT disparity.
            valid_gt_mask:  [H, W] bool.
            d0_low:         [Hf, Wf] float32, baseline prediction at feature scale.
            scene_name:     str.
        """
        # Mask-aware downsample GT
        disp_gt_low, valid_low = mask_aware_downsample_disparity(
            disp_gt_full.unsqueeze(0), valid_gt_mask.unsqueeze(0),
            feature_scale=self.fs, min_valid_ratio=self.min_valid_ratio,
        )
        disp_gt_low = disp_gt_low.squeeze(0)   # [Hf, Wf]
        valid_low = valid_low.squeeze(0)        # [Hf, Wf]

        # Residual
        residual_low = disp_gt_low - d0_low     # [Hf, Wf]

        if valid_low.any():
            abs_res = residual_low[valid_low].abs().cpu()
            self.all_abs_residuals.append(abs_res)
            self.total_valid_low += valid_low.sum().item()
            self.scene_stats[scene_name]["abs_residuals"].append(abs_res)
            self.scene_stats[scene_name]["valid_low"] += valid_low.sum().item()

        self.total_pixels_low += valid_low.numel()
        self.n_samples += 1
        self.scene_stats[scene_name]["total_low"] += valid_low.numel()
        self.scene_stats[scene_name]["n"] += 1

    def _compute_stats(self, abs_residuals_list):
        if not abs_residuals_list:
            return {
                "abs_residual_mean": float("nan"),
                "abs_residual_median": float("nan"),
                "abs_residual_p90": float("nan"),
                "abs_residual_p95": float("nan"),
                "abs_residual_p99": float("nan"),
                "ratio_gt_4": float("nan"),
                "ratio_gt_8": float("nan"),
                "ratio_gt_16": float("nan"),
                "valid_low_ratio": float("nan"),
                "n_valid_px": 0,
            }
        all_vals = torch.cat(abs_residuals_list)
        n = all_vals.numel()
        sorted_vals = all_vals.sort().values
        return {
            "abs_residual_mean": all_vals.mean().item(),
            "abs_residual_median": all_vals.median().item(),
            "abs_residual_p90": sorted_vals[int(n * 0.90)].item() if n > 0 else float("nan"),
            "abs_residual_p95": sorted_vals[int(n * 0.95)].item() if n > 0 else float("nan"),
            "abs_residual_p99": sorted_vals[int(n * 0.99)].item() if n > 0 else float("nan"),
            "ratio_gt_4": (all_vals > 4).sum().item() / n * 100 if n > 0 else float("nan"),
            "ratio_gt_8": (all_vals > 8).sum().item() / n * 100 if n > 0 else float("nan"),
            "ratio_gt_16": (all_vals > 16).sum().item() / n * 100 if n > 0 else float("nan"),
            "valid_low_ratio": self.total_valid_low / max(self.total_pixels_low, 1),
            "n_valid_px": n,
        }

    def summary(self):
        overall = self._compute_stats(self.all_abs_residuals)
        overall["n_samples"] = self.n_samples
        overall["total_pixels_low"] = self.total_pixels_low
        overall["total_valid_low"] = self.total_valid_low

        per_scene = {}
        for scene, data in sorted(self.scene_stats.items()):
            per_scene[scene] = self._compute_stats(data["abs_residuals"])
            per_scene[scene]["n_samples"] = data["n"]
            per_scene[scene]["valid_low_ratio"] = (
                data["valid_low"] / max(data["total_low"], 1)
            )

        return overall, per_scene


# ════════════════════════════════════════════════════════════
# EPE / bad-K accumulator (per-pixel weighted)
# ════════════════════════════════════════════════════════════

class EvalAccumulator:
    """Weighted EPE / bad-K accumulator."""

    def __init__(self):
        self.sum_epe_f = 0.0
        self.sum_bad1_f = 0
        self.sum_bad2_f = 0
        self.sum_bad3_f = 0
        self.count_f = 0
        self.n_samples = 0

    def update(self, disp_pred, disp_gt, valid_mask):
        with torch.no_grad():
            abs_err = (disp_pred - disp_gt).abs()
            if valid_mask.any():
                self.sum_epe_f += abs_err[valid_mask].sum().item()
                self.count_f += valid_mask.sum().item()
                self.sum_bad1_f += (abs_err[valid_mask] > 1).sum().item()
                self.sum_bad2_f += (abs_err[valid_mask] > 2).sum().item()
                self.sum_bad3_f += (abs_err[valid_mask] > 3).sum().item()
            self.n_samples += 1

    def summary(self):
        n = max(self.count_f, 1)
        return {
            "n_samples": self.n_samples,
            "valid_px": self.count_f,
            "epe_filtered_px": round(self.sum_epe_f / n, 4),
            "bad1_filtered_%": round(self.sum_bad1_f / n * 100, 2),
            "bad2_filtered_%": round(self.sum_bad2_f / n * 100, 2),
            "bad3_filtered_%": round(self.sum_bad3_f / n * 100, 2),
        }


# ════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Baseline readiness check for Stage 2")
    parser.add_argument("--config", default=None,
                        help="Config YAML path (default: config/baseline.yaml)")
    parser.add_argument("--checkpoint", default=None,
                        help="Baseline checkpoint path")
    parser.add_argument("--output_dir", default=None,
                        help="Output directory")
    parser.add_argument("--max_viz", type=int, default=12,
                        help="Max visualization samples (default: 12)")
    parser.add_argument("--max_eval", type=int, default=0,
                        help="Max eval samples (0 = all val)")
    parser.add_argument("--device", default="auto",
                        choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    # ── Config ─────────────────────────────────────────────
    config_path = args.config or os.path.join(
        _project_root, "config", "baseline.yaml")
    if not os.path.isabs(config_path):
        config_path = os.path.join(_project_root, config_path)
    cfg = build_config(config_path)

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
        print(f"ERROR: Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    # ── Device ─────────────────────────────────────────────
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # ── Output dir ─────────────────────────────────────────
    if args.output_dir:
        out_dir = args.output_dir
    else:
        ckpt_name = os.path.splitext(os.path.basename(ckpt_path))[0]
        out_dir = os.path.join(_project_root, "outputs", "baseline_readiness",
                               ckpt_name)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 60)
    print("Baseline Readiness Check — Stage 2 Preparation")
    print("=" * 60)
    print(f"Config:      {config_path}")
    print(f"Checkpoint:  {ckpt_path}")
    print(f"Device:      {device}")
    print(f"Output:      {out_dir}")
    print(f"Max viz:     {args.max_viz}")
    print(f"Max eval:    {args.max_eval if args.max_eval > 0 else 'all'}")

    # ── Data ───────────────────────────────────────────────
    print("\n[1] Building val dataloader ...")
    _, val_loader = build_dataloaders(cfg)
    if val_loader is None or len(val_loader) == 0:
        print("  ERROR: val loader is empty.")
        sys.exit(1)
    print(f"  Val batches: {len(val_loader)}")

    # ── Model ──────────────────────────────────────────────
    print("\n[2] Building model + loading checkpoint ...")
    model = build_stereo_baseline(cfg)
    model.to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_type = ckpt.get("checkpoint_type", "?")
    ckpt_epoch = ckpt.get("epoch", "?")
    ckpt_metrics = ckpt.get("metrics", {})

    if "model_state_dict" in ckpt:
        sd = ckpt["model_state_dict"]
        # Handle module. prefix
        model_is_parallel = isinstance(
            model, torch.nn.DataParallel) or isinstance(
            model, torch.nn.parallel.DistributedDataParallel)
        ckpt_has_prefix = any(k.startswith("module.") for k in sd.keys())
        if model_is_parallel and not ckpt_has_prefix:
            from collections import OrderedDict
            sd = OrderedDict((f"module.{k}", v) for k, v in sd.items())
        elif not model_is_parallel and ckpt_has_prefix:
            from collections import OrderedDict
            sd = OrderedDict((k[7:], v) for k, v in sd.items())
        model.load_state_dict(sd, strict=True)
    else:
        print("  ERROR: Checkpoint has no 'model_state_dict'.")
        sys.exit(1)

    print(f"  Checkpoint type:  {ckpt_type}")
    print(f"  Saved epoch:      {ckpt_epoch}")
    if ckpt_metrics:
        for k, v in ckpt_metrics.items():
            print(f"  Saved {k}: {v}")

    model.eval()

    # ── Prepare accumulators ───────────────────────────────
    eval_acc = EvalAccumulator()
    fs = cfg.geometry.get("feature_scale", 4)
    res_acc = ResidualStatsAccumulator(
        feature_scale=fs,
        min_valid_ratio=cfg.get("residual_target", {}).get("min_valid_ratio", 0.25),
    )

    # Scene tracking for visualization
    scene_viz_counts = defaultdict(int)
    viz_dir = os.path.join(out_dir, "visualizations")
    os.makedirs(viz_dir, exist_ok=True)
    best_samples = []   # (epe, stem, batch_data)
    worst_samples = []  # (epe, stem, batch_data)
    n_processed = 0

    # ── Eval loop ──────────────────────────────────────────
    print(f"\n[3] Evaluating + computing residual stats ...")
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Eval", unit="batch"):
            left = batch["left_rgb"].to(device)
            right = batch["right_nir"].to(device)
            disp_gt = batch["disp_filtered"].to(device)
            valid_gt = batch["valid_filtered"].to(device)
            stems = batch.get("sample_id", [f"sample_{i}" for i in range(left.shape[0])])

            out = model(left, right)
            d0 = out["disp_pred"]       # [B, H, W] full resolution
            d0_low = out["disp_low"]    # [B, Hf, Wf] feature scale

            B = d0.shape[0]
            for si in range(B):
                stem = stems[si]
                scene = stem.split("/")[0] if "/" in stem else stem.rsplit("_", 1)[0]

                d0_s = d0[si]
                d0_low_s = d0_low[si]
                gt_s = disp_gt[si]
                vf_s = valid_gt[si]

                # EPE / bad-K
                eval_acc.update(d0_s, gt_s, vf_s)

                # Residual stats (feature scale)
                res_acc.update(gt_s, vf_s, d0_low_s, scene_name=scene)

                # Track best/worst by EPE
                abs_err = (d0_s - gt_s).abs()
                if vf_s.any():
                    epe = abs_err[vf_s].mean().item()
                else:
                    epe = float("inf")
                entry = (epe, stem, si, left[si], right[si], gt_s, vf_s, d0_s, abs_err, scene)

                if len(best_samples) < args.max_viz // 2:
                    best_samples.append(entry)
                    best_samples.sort(key=lambda x: x[0])
                else:
                    if epe < best_samples[-1][0]:
                        best_samples.append(entry)
                        best_samples.sort(key=lambda x: x[0])
                        best_samples = best_samples[:args.max_viz // 2]

                if len(worst_samples) < args.max_viz // 2:
                    worst_samples.append(entry)
                    worst_samples.sort(key=lambda x: x[0], reverse=True)
                else:
                    if epe > worst_samples[-1][0]:
                        worst_samples.append(entry)
                        worst_samples.sort(key=lambda x: x[0], reverse=True)
                        worst_samples = worst_samples[:args.max_viz // 2]

                n_processed += 1
                if args.max_eval > 0 and n_processed >= args.max_eval:
                    break

            if args.max_eval > 0 and n_processed >= args.max_eval:
                break

    # ── Save visualizations ────────────────────────────────
    print(f"\n[4] Saving visualizations ({len(best_samples)} best + "
          f"{len(worst_samples)} worst) ...")

    for tag, samples in [("best", best_samples), ("worst", worst_samples)]:
        for rank, (epe, stem, si, left_s, right_s, gt_s, vf_s, d0_s, abs_err_s, scene) in enumerate(samples):
            scene_viz_counts[scene] += 1
            sub_dir = os.path.join(viz_dir, f"{tag}_{rank+1:02d}_{scene}")
            os.makedirs(sub_dir, exist_ok=True)

            # Individual images
            _save_image(_to_np(left_s.permute(1, 2, 0)),
                        os.path.join(sub_dir, "left_rgb.png"))
            # NIR: repeat to 3ch for visualization
            nir_np = _to_np(right_s)
            if nir_np.shape[0] == 1:
                nir_np = nir_np.repeat(3, axis=0)
            _save_image(nir_np.transpose(1, 2, 0),
                        os.path.join(sub_dir, "right_nir.png"))
            _save_heatmap(_to_np(gt_s),
                          os.path.join(sub_dir, "disp_filtered_gt.png"),
                          vmin=0, vmax=30)
            _save_binary_mask(_to_np(vf_s),
                              os.path.join(sub_dir, "valid_filtered_mask.png"))
            _save_heatmap(_to_np(d0_s),
                          os.path.join(sub_dir, "d0.png"),
                          vmin=0, vmax=30)
            # abs_error: zero out invalid regions
            err_np = _to_np(abs_err_s)
            err_np[~_to_np(vf_s)] = 0
            _save_heatmap(err_np,
                          os.path.join(sub_dir, "abs_error_d0.png"),
                          vmin=0, vmax=5)

            # Composite panel
            left_np = _to_np(left_s).transpose(1, 2, 0)
            right_viz = _to_np(right_s)
            if right_viz.ndim == 3 and right_viz.shape[0] == 1:
                right_viz = right_viz[0]
            gt_np = _to_np(gt_s)
            vf_np = _to_np(vf_s)
            d0_np = _to_np(d0_s)
            err_np_disp = _to_np(abs_err_s)
            err_np_disp[~vf_np] = 0
            panel = _make_panel(left_np, right_viz, gt_np, vf_np, d0_np, err_np_disp)
            cv2.imwrite(os.path.join(sub_dir, "panel.png"), panel)

            # Write metadata
            meta = {
                "stem": stem, "scene": scene, "rank": rank + 1,
                "epe_filtered_px": round(epe, 4), "tag": tag,
            }
            with open(os.path.join(sub_dir, "meta.json"), "w") as f:
                json.dump(meta, f, indent=2)

    print(f"  Viz saved to: {viz_dir}/")
    print(f"  Scene coverage: {dict(scene_viz_counts)}")

    # ── Evaluation summary ─────────────────────────────────
    print(f"\n[5] Evaluation Summary")
    eval_summary = eval_acc.summary()
    print(f"  Samples evaluated:  {eval_summary['n_samples']}")
    print(f"  Valid pixels:       {eval_summary['valid_px']:,}")
    print(f"  EPE filtered:       {eval_summary['epe_filtered_px']:.4f} px")
    print(f"  bad-1 filtered:     {eval_summary['bad1_filtered_%']:.2f} %")
    print(f"  bad-2 filtered:     {eval_summary['bad2_filtered_%']:.2f} %")
    print(f"  bad-3 filtered:     {eval_summary['bad3_filtered_%']:.2f} %")

    # ── Residual statistics ────────────────────────────────
    print(f"\n[6] Residual Statistics (feature scale, fs={fs})")
    overall_res, per_scene_res = res_acc.summary()

    print(f"\n  ── Overall ──")
    print(f"  Samples:              {overall_res['n_samples']}")
    print(f"  Valid px (low-res):   {overall_res['total_valid_low']:,} / "
          f"{overall_res['total_pixels_low']:,} "
          f"({overall_res['valid_low_ratio']*100:.1f}%)")
    print(f"  abs_residual_mean:    {overall_res['abs_residual_mean']:.4f} feature px")
    print(f"  abs_residual_median:  {overall_res['abs_residual_median']:.4f} feature px")
    print(f"  abs_residual_p90:     {overall_res['abs_residual_p90']:.4f} feature px")
    print(f"  abs_residual_p95:     {overall_res['abs_residual_p95']:.4f} feature px")
    print(f"  abs_residual_p99:     {overall_res['abs_residual_p99']:.4f} feature px")
    print(f"  ratio(|r| > 4):       {overall_res['ratio_gt_4']:.2f} %")
    print(f"  ratio(|r| > 8):       {overall_res['ratio_gt_8']:.2f} %")
    print(f"  ratio(|r| > 16):      {overall_res['ratio_gt_16']:.2f} %")

    for scene, s in sorted(per_scene_res.items()):
        print(f"\n  ── {scene} ──")
        print(f"    n_samples:            {s['n_samples']}")
        print(f"    valid_low_ratio:      {s['valid_low_ratio']*100:.1f}%")
        print(f"    abs_residual_mean:    {s['abs_residual_mean']:.4f}")
        print(f"    abs_residual_p90:     {s['abs_residual_p90']:.4f}")
        print(f"    abs_residual_p95:     {s['abs_residual_p95']:.4f}")
        print(f"    ratio(|r|>4):         {s['ratio_gt_4']:.2f}%")
        print(f"    ratio(|r|>8):         {s['ratio_gt_8']:.2f}%")
        print(f"    ratio(|r|>16):        {s['ratio_gt_16']:.2f}%")

    # ── R=8.0 assessment ───────────────────────────────────
    r_gt_8 = overall_res["ratio_gt_8"]
    print(f"\n[7] residual_clip_range Assessment (current R=8.0)")
    if r_gt_8 < 5.0:
        verdict = "R=8.0 is CONSERVATIVE — < 5% of valid pixels clipped. "
        verdict += "Consider reducing R to 4-6 or keeping 8 for safety."
    elif r_gt_8 < 20.0:
        verdict = "R=8.0 is REASONABLE — "
        verdict += f"{r_gt_8:.1f}% clipped. Monitor clip_ratio during training."
    else:
        verdict = f"R=8.0 is TOO SMALL — {r_gt_8:.1f}% clipped. "
        verdict += "Consider R=16 to preserve more residual information."
    print(f"  {verdict}")

    # ── Save report ────────────────────────────────────────
    report = {
        "checkpoint": ckpt_path,
        "checkpoint_epoch": ckpt_epoch,
        "checkpoint_type": ckpt_type,
        "config": config_path,
        "evaluation": eval_summary,
        "residual_stats_overall": {k: v for k, v in overall_res.items()
                                    if not isinstance(v, list)},
        "residual_stats_per_scene": {
            scene: {k: v for k, v in s.items() if not isinstance(v, list)}
            for scene, s in per_scene_res.items()
        },
        "R_assessment": {
            "current_R": 8.0,
            "ratio_gt_8_%": r_gt_8,
            "verdict": verdict,
        },
        "scene_viz_coverage": dict(scene_viz_counts),
        "n_viz_total": len(best_samples) + len(worst_samples),
    }
    report_path = os.path.join(out_dir, "readiness_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    # ── Markdown summary ───────────────────────────────────
    md_path = os.path.join(out_dir, "README.md")
    with open(md_path, "w") as f:
        f.write(f"# Baseline Readiness Report — Stage 2 Preparation\n\n")
        f.write(f"**Checkpoint**: `{ckpt_path}`\n")
        f.write(f"**Epoch**: {ckpt_epoch}\n\n")
        f.write(f"## Evaluation\n\n")
        f.write(f"| Metric | Value |\n")
        f.write(f"|--------|-------|\n")
        f.write(f"| EPE filtered | {eval_summary['epe_filtered_px']:.4f} px |\n")
        f.write(f"| bad-1 | {eval_summary['bad1_filtered_%']:.2f}% |\n")
        f.write(f"| bad-2 | {eval_summary['bad2_filtered_%']:.2f}% |\n")
        f.write(f"| bad-3 | {eval_summary['bad3_filtered_%']:.2f}% |\n")
        f.write(f"| Valid px | {eval_summary['valid_px']:,} |\n\n")
        f.write(f"## Residual Statistics (feature scale)\n\n")
        f.write(f"| Statistic | Value |\n")
        f.write(f"|-----------|-------|\n")
        f.write(f"| abs_residual_mean | {overall_res['abs_residual_mean']:.4f} |\n")
        f.write(f"| abs_residual_median | {overall_res['abs_residual_median']:.4f} |\n")
        f.write(f"| abs_residual_p90 | {overall_res['abs_residual_p90']:.4f} |\n")
        f.write(f"| abs_residual_p95 | {overall_res['abs_residual_p95']:.4f} |\n")
        f.write(f"| abs_residual_p99 | {overall_res['abs_residual_p99']:.4f} |\n")
        f.write(f"| ratio(\\|r\\|>4) | {overall_res['ratio_gt_4']:.2f}% |\n")
        f.write(f"| ratio(\\|r\\|>8) | {overall_res['ratio_gt_8']:.2f}% |\n")
        f.write(f"| ratio(\\|r\\|>16) | {overall_res['ratio_gt_16']:.2f}% |\n")
        f.write(f"| valid_low_ratio | {overall_res['valid_low_ratio']*100:.1f}% |\n\n")
        f.write(f"## R=8.0 Verdict\n\n{verdict}\n\n")
        f.write(f"## Scene Coverage\n\n")
        for scene, count in sorted(scene_viz_counts.items()):
            f.write(f"- {scene}: {count} samples\n")

    print(f"\n  Report saved: {report_path}")
    print(f"  Summary:      {md_path}")
    print(f"\n{'=' * 60}")
    print("Baseline readiness check complete.")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
