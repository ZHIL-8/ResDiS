"""Evaluate a trained StereoBaseline on val (or train) split.

Usage:
    python scripts/evaluate_baseline.py
    python scripts/evaluate_baseline.py --checkpoint path/to/baseline_best.pt
    python scripts/evaluate_baseline.py --split train --max_eval_samples 20
"""

import sys
import os
import json

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import cv2
import numpy as np
import torch
from tqdm import tqdm

from utils.config import build_config, save_config
from utils.checkpoint import load_model_weights_only
from data.build_dataloader import build_dataloaders
from model.build_model import build_stereo_baseline
from loss import build_disparity_loss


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


def save_image(arr_3ch_hwc, path):
    if arr_3ch_hwc.dtype != np.uint8:
        arr_3ch_hwc = (np.clip(arr_3ch_hwc, 0, 1) * 255).astype(np.uint8)
    if arr_3ch_hwc.shape[2] == 3:
        arr_3ch_hwc = cv2.cvtColor(arr_3ch_hwc, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, arr_3ch_hwc)


def _to_np(t):
    return t.detach().cpu().numpy()


# ── Metrics accumulator ─────────────────────────────────

class MetricsAccumulator:
    """Accumulate per-pixel metrics across batches."""

    def __init__(self):
        self.sum_epe_f = 0.0
        self.sum_epe_s = 0.0
        self.sum_bad1_f = 0.0
        self.sum_bad2_f = 0.0
        self.sum_bad3_f = 0.0
        self.sum_bad1_s = 0.0
        self.sum_bad2_s = 0.0
        self.sum_bad3_s = 0.0
        self.count_f = 0
        self.count_s = 0
        self.total_px = 0
        self.n_samples = 0

    def update(self, disp_pred, disp_f, valid_f, disp_s, valid_s):
        with torch.no_grad():
            abs_f = (disp_pred - disp_f).abs()
            abs_s = (disp_pred - disp_s).abs()

            if valid_f.any():
                self.sum_epe_f += abs_f[valid_f].sum().item()
                self.count_f += valid_f.sum().item()
                self.sum_bad1_f += (abs_f[valid_f] > 1).sum().item()
                self.sum_bad2_f += (abs_f[valid_f] > 2).sum().item()
                self.sum_bad3_f += (abs_f[valid_f] > 3).sum().item()

            if valid_s.any():
                self.sum_epe_s += abs_s[valid_s].sum().item()
                self.count_s += valid_s.sum().item()
                self.sum_bad1_s += (abs_s[valid_s] > 1).sum().item()
                self.sum_bad2_s += (abs_s[valid_s] > 2).sum().item()
                self.sum_bad3_s += (abs_s[valid_s] > 3).sum().item()

            self.total_px += valid_f.numel()
            self.n_samples += disp_pred.shape[0]

    def summary(self):
        return {
            "n_samples": self.n_samples,
            "total_pixels": self.total_px,
            "epe_filtered_px": round(self.sum_epe_f / max(self.count_f, 1), 4),
            "epe_single_px": round(self.sum_epe_s / max(self.count_s, 1), 4),
            "bad1_filtered_%": round(self.sum_bad1_f / max(self.count_f, 1) * 100, 2),
            "bad2_filtered_%": round(self.sum_bad2_f / max(self.count_f, 1) * 100, 2),
            "bad3_filtered_%": round(self.sum_bad3_f / max(self.count_f, 1) * 100, 2),
            "bad1_single_%": round(self.sum_bad1_s / max(self.count_s, 1) * 100, 2),
            "bad2_single_%": round(self.sum_bad2_s / max(self.count_s, 1) * 100, 2),
            "bad3_single_%": round(self.sum_bad3_s / max(self.count_s, 1) * 100, 2),
            "valid_ratio_f": round(self.count_f / max(self.total_px, 1), 4),
            "valid_ratio_s": round(self.count_s / max(self.total_px, 1), 4),
            "valid_px_filtered": self.count_f,
            "valid_px_single": self.count_s,
        }


# ── Main ────────────────────────────────────────────────

def main():
    # ── Parse CLI ─────────────────────────────────────────
    config_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    ckpt_path = None
    output_dir = None
    split = "val"
    max_eval_samples = 0
    viz_every = 1
    cli_args = []

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--config" and i + 1 < len(args):
            config_path = args[i + 1]; i += 2
        elif args[i] == "--checkpoint" and i + 1 < len(args):
            ckpt_path = args[i + 1]; i += 2
        elif args[i] == "--output_dir" and i + 1 < len(args):
            output_dir = args[i + 1]; i += 2
        elif args[i] == "--split" and i + 1 < len(args):
            split = args[i + 1]; i += 2
        elif args[i] == "--max_eval_samples" and i + 1 < len(args):
            max_eval_samples = int(args[i + 1]); i += 2
        elif args[i] == "--save_visualization_every" and i + 1 < len(args):
            viz_every = int(args[i + 1]); i += 2
        else:
            cli_args.append(args[i]); i += 1

    if not os.path.isabs(config_path):
        config_path = os.path.join(_project_root, config_path)

    # ── Auto-detect checkpoint ────────────────────────────
    if ckpt_path is None:
        guess = os.path.join(_project_root, "outputs",
                             "baseline_hourglass", "checkpoints",
                             "baseline_best_filtered.pt")
        if os.path.exists(guess):
            ckpt_path = guess
        else:
            print("ERROR: --checkpoint required (no default found).")
            sys.exit(1)
    if not os.path.isabs(ckpt_path):
        ckpt_path = os.path.join(_project_root, ckpt_path)

    # ── Config ────────────────────────────────────────────
    cfg = build_config(config_path, cli_args=cli_args or None)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Eval on specific split
    if split == "train":
        cfg.dataset.val_ratio = 0.0

    # ── Output dir ────────────────────────────────────────
    if output_dir:
        out_dir = output_dir
    else:
        ckpt_name = os.path.splitext(os.path.basename(ckpt_path))[0]
        out_dir = os.path.join(_project_root, "outputs", "eval",
                               cfg.experiment.name, ckpt_name)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 55)
    print("Evaluate Baseline")
    print("=" * 55)
    print(f"Checkpoint:  {ckpt_path}")
    print(f"Split:       {split}")
    print(f"Device:      {device}")
    print(f"Output:      {out_dir}")

    # ── Data ───────────────────────────────────────────────
    print("\n[1] Building dataloaders ...")
    train_loader, val_loader = build_dataloaders(cfg)
    loader = val_loader if split == "val" else train_loader
    if loader is None or len(loader) == 0:
        print(f"  ERROR: {split} loader is empty. "
              f"Check val_ratio or scene availability.")
        sys.exit(1)
    print(f"  {split} batches: {len(loader)}")

    # ── Model ──────────────────────────────────────────────
    print("\n[2] Building model + loading checkpoint ...")
    model = build_stereo_baseline(cfg)
    model.to(device)
    ckpt = load_model_weights_only(ckpt_path, model, map_location="cpu")

    ckpt_epoch = ckpt.get("epoch", "?")
    ckpt_metrics = ckpt.get("metrics", {})
    print(f"  Checkpoint epoch: {ckpt_epoch}")
    if ckpt_metrics:
        print(f"  Saved epe_filtered: {ckpt_metrics.get('epe_filtered', 'N/A')}")

    model.eval()

    # Save config
    save_config(cfg, os.path.join(out_dir, "config_used.yaml"))

    # ── Evaluate ───────────────────────────────────────────
    print(f"\n[3] Evaluating ...")
    accum = MetricsAccumulator()
    viz_dir = os.path.join(out_dir, "visualizations")
    n_processed = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(
            tqdm(loader, desc=f"Eval {split}", unit="batch")
        ):
            left = batch["left_rgb"].to(device)
            right = batch["right_nir"].to(device)
            df = batch["disp_filtered"].to(device)
            vf = batch["valid_filtered"].to(device)
            ds = batch["disp_single"].to(device)
            vs = batch["valid_single"].to(device)

            out = model(left, right)
            dp = out["disp_pred"]

            accum.update(dp, df, vf, ds, vs)
            n_processed += dp.shape[0]

            # Visualisation
            if viz_every > 0 and batch_idx % viz_every == 0 and n_processed <= (max_eval_samples or float("inf")):
                os.makedirs(viz_dir, exist_ok=True)
                for s in range(min(dp.shape[0], 2)):
                    stem = batch["sample_id"][s]
                    sub = os.path.join(viz_dir, stem)
                    os.makedirs(sub, exist_ok=True)

                    save_image(_to_np(left[s].permute(1, 2, 0)),
                               os.path.join(sub, "left_rgb.png"))
                    save_heatmap(_to_np(dp[s]),
                                 os.path.join(sub, "disp_pred.png"), vmin=0, vmax=30)
                    save_heatmap(_to_np(df[s]),
                                 os.path.join(sub, "disp_gt_filtered.png"), vmin=0, vmax=30)
                    if vf[s].any():
                        err_f = _to_np((dp[s] - df[s]).abs())
                        err_f[~_to_np(vf[s])] = 0
                        save_heatmap(err_f, os.path.join(sub, "abs_error_filtered.png"),
                                     vmin=0, vmax=5)

            if max_eval_samples > 0 and n_processed >= max_eval_samples:
                break

    # ── Summary ────────────────────────────────────────────
    summary = accum.summary()
    summary["checkpoint"] = ckpt_path
    summary["checkpoint_epoch"] = ckpt_epoch
    summary["checkpoint_metrics"] = ckpt_metrics
    summary["split"] = split

    print(f"\n[4] Results:")
    print(f"  Samples evaluated:    {summary['n_samples']}")
    print(f"  Total pixels:         {summary['total_pixels']:,}")
    print(f"  ──────────────────────────────────")
    print(f"  EPE filtered:         {summary['epe_filtered_px']:.4f} px")
    print(f"  EPE single:           {summary['epe_single_px']:.4f} px")
    print(f"  bad-1 filtered:       {summary['bad1_filtered_%']:.2f} %")
    print(f"  bad-2 filtered:       {summary['bad2_filtered_%']:.2f} %")
    print(f"  bad-3 filtered:       {summary['bad3_filtered_%']:.2f} %")
    print(f"  bad-1 single:         {summary['bad1_single_%']:.2f} %")
    print(f"  bad-2 single:         {summary['bad2_single_%']:.2f} %")
    print(f"  bad-3 single:         {summary['bad3_single_%']:.2f} %")
    print(f"  Valid ratio filtered: {summary['valid_ratio_f']:.4f} "
          f"({summary['valid_px_filtered']:,} px)")
    print(f"  Valid ratio single:   {summary['valid_ratio_s']:.4f} "
          f"({summary['valid_px_single']:,} px)")

    # Save summary
    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Summary saved: {summary_path}")

    if viz_every > 0:
        n_viz = len(os.listdir(viz_dir)) if os.path.isdir(viz_dir) else 0
        print(f"  Visualizations: {viz_dir}/ ({n_viz} samples)")

    print(f"\n{'=' * 55}")
    print("Evaluation complete.")
    print("=" * 55)


if __name__ == '__main__':
    main()
