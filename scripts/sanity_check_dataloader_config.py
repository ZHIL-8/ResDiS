"""Verify that cfg-driven dataloader produces correct batches.

Usage:
    python scripts/sanity_check_dataloader_config.py
    python scripts/sanity_check_dataloader_config.py --train.batch_size 1
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch

from utils.config import build_config
from data.build_dataloader import build_dataloaders


def main():
    # CLI overrides
    cli_args = sys.argv[1:]

    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path, cli_args=cli_args or None)

    print("=" * 55)
    print("Dataloader Config Sanity Check")
    print("=" * 55)
    print(f"scenes:       {cfg.dataset.scenes}")
    print(f"crop:         {cfg.dataset.crop_height}×{cfg.dataset.crop_width}")
    print(f"train_bs:     {cfg.train.batch_size}")
    print(f"val_ratio:    {cfg.dataset.val_ratio}")
    print(f"num_workers:  {cfg.dataset.num_workers}")

    # Build
    print("\n[1] Building dataloaders ...")
    train_loader, val_loader = build_dataloaders(cfg)

    # Train batch
    print(f"\n[2] Train loader: {len(train_loader)} batches")
    batch = next(iter(train_loader))
    print(f"\n{'Field':<22s} {'Shape':<20s} {'dtype':<12s} {'Stats'}")
    print("-" * 70)
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            if v.dtype == torch.bool:
                s = f"valid={v.sum().item():,} / {v.numel():,}  "
                s += f"({v.sum().item() / v.numel() * 100:.1f}%)"
            elif k.startswith("disp"):
                vf = v[v > 0]
                if len(vf) > 0:
                    s = f"range=[{vf.min():.1f}, {vf.max():.1f}]  "
                    s += f"mean={vf.mean():.1f}"
                else:
                    s = "all zeros"
            else:
                s = f"range=[{v.min():.3f}, {v.max():.3f}]"
            print(f"  {k:<20s} {str(tuple(v.shape)):<20s} {str(v.dtype):<12s} {s}")
        else:
            print(f"  {k:<20s} {'—':<20s} {'—':<12s} {v}")

    # Val batch
    if val_loader is not None:
        print(f"\n[3] Val loader: {len(val_loader)} batches")
        vbatch = next(iter(val_loader))
        for k, v in vbatch.items():
            if isinstance(v, torch.Tensor) and v.dtype == torch.bool:
                print(f"  {k:20s}  valid={v.sum().item():,} / {v.numel():,}  "
                      f"({v.sum().item()/v.numel()*100:.1f}%)")

    # Quick forward compat check
    print("\n[4] Forward compat: building model with same config ...")
    from model.build_model import build_stereo_baseline
    model = build_stereo_baseline(cfg)
    model.eval()
    with torch.no_grad():
        out = model(batch["left_rgb"], batch["right_nir"])
    for k in ["disp_pred", "disp_low", "cost", "prob", "gwc_volume"]:
        ok = torch.isfinite(out[k]).all().item()
        print(f"  {k}: shape={tuple(out[k].shape)}, finite={ok}")

    print(f"\n{'=' * 55}")
    print("Sanity check passed — dataloader + model are compatible.")
    print("=" * 55)


if __name__ == '__main__':
    main()
