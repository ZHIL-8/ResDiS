"""Verify that a saved checkpoint loads correctly and produces valid output.

Usage:
    python scripts/sanity_check_checkpoint.py \
        --checkpoint outputs/baseline_hourglass/checkpoints/baseline_best_filtered.pt
    python scripts/sanity_check_checkpoint.py \
        --checkpoint outputs/baseline_hourglass/checkpoints/baseline_last.pt \
        --mode full_resume
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch

from utils.config import build_config
from utils.checkpoint import get_checkpoint_metadata
from utils.baseline_checkpoint import (
    load_baseline_checkpoint,
    load_baseline_for_eval,
)
from data.build_dataloader import build_dataloaders
from model.build_model import build_stereo_baseline
from loss import build_disparity_loss


def main():
    # ── Parse CLI ───────────────────────────────────────────
    config_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    ckpt_path = None
    mode = "weights_only"
    cli_args = []

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--config" and i + 1 < len(args):
            config_path = args[i + 1]; i += 2
        elif args[i] == "--checkpoint" and i + 1 < len(args):
            ckpt_path = args[i + 1]; i += 2
        elif args[i] == "--mode" and i + 1 < len(args):
            mode = args[i + 1]; i += 2
        else:
            cli_args.append(args[i]); i += 1

    if not os.path.isabs(config_path):
        config_path = os.path.join(_project_root, config_path)

    if ckpt_path is None:
        # Auto-detect best checkpoint
        guess = os.path.join(_project_root, "outputs",
                             "baseline_hourglass", "checkpoints",
                             "baseline_best_filtered.pt")
        if os.path.exists(guess):
            ckpt_path = guess
        else:
            print("ERROR: --checkpoint not specified and no default found.")
            print("  Try: --checkpoint path/to/baseline_last.pt")
            sys.exit(1)

    if not os.path.isabs(ckpt_path):
        ckpt_path = os.path.join(_project_root, ckpt_path)

    # ── Load config & data ──────────────────────────────────
    cfg = build_config(config_path, cli_args=cli_args or None)
    train_loader, _ = build_dataloaders(cfg)
    batch = next(iter(train_loader))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("=" * 55)
    print("Checkpoint Sanity Check")
    print("=" * 55)
    print(f"Checkpoint:  {ckpt_path}")
    print(f"Mode:        {mode}")
    print(f"Config:      {config_path}")

    # ── Metadata ────────────────────────────────────────────
    print(f"\n[1] Checkpoint metadata ...")
    meta = get_checkpoint_metadata(ckpt_path)
    print(f"  checkpoint_type:    {meta.get('checkpoint_type', 'N/A')}")
    print(f"  checkpoint_version: {meta.get('checkpoint_version', 'N/A')}")
    print(f"  epoch:              {meta.get('epoch', 'N/A')}")
    print(f"  global_step:        {meta.get('global_step', 'N/A')}")
    print(f"  is_best:            {meta.get('is_best', 'N/A')}")
    print(f"  has_model:          {meta.get('has_model', False)}")
    print(f"  has_optimizer:      {meta.get('has_optimizer_state_dict', False)}")
    print(f"  has_scheduler:      {meta.get('has_scheduler_state_dict', False)}")
    print(f"  timestamp:          {meta.get('timestamp', 'N/A')}")

    metrics = meta.get("metrics", {})
    if metrics:
        print(f"\n  Saved metrics:")
        for k, v in metrics.items():
            if isinstance(v, float):
                print(f"    {k:<25s} {v:.4f}")
            else:
                print(f"    {k:<25s} {v}")

    # ── Build model ─────────────────────────────────────────
    print(f"\n[2] Building model ...")
    model = build_stereo_baseline(cfg)
    model.to(device)

    # ── Load checkpoint ─────────────────────────────────────
    print(f"\n[3] Loading checkpoint ({mode}) ...")

    if mode == "full_resume":
        import torch.optim as optim
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        ckpt = load_baseline_checkpoint(
            ckpt_path, model, optimizer=optimizer,
            map_location="cpu",
        )
        print(f"  Full resume OK.  epoch={ckpt.get('epoch')}, "
              f"step={ckpt.get('global_step')}")
    else:
        ckpt = load_baseline_for_eval(ckpt_path, model, map_location="cpu")
        print("  Weights-only load OK.")

    model.eval()

    # ── Forward ─────────────────────────────────────────────
    print(f"\n[4] Forward pass ...")
    left = batch["left_rgb"].to(device)
    right = batch["right_nir"].to(device)

    with torch.no_grad():
        out = model(left, right)

    print(f"  disp_pred:   {tuple(out['disp_pred'].shape)}")
    print(f"  disp_low:    {tuple(out['disp_low'].shape)}")
    print(f"  cost:        {tuple(out['cost'].shape)}")
    print(f"  prob:        {tuple(out['prob'].shape)}")
    print(f"  gwc_volume:  {tuple(out['gwc_volume'].shape)}")

    # ── Sanity checks ───────────────────────────────────────
    print(f"\n[5] Sanity checks ...")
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

    # Finite
    for key in ["disp_pred", "disp_low", "cost", "prob", "gwc_volume",
                "F_L", "F_R"]:
        ok = torch.isfinite(out[key]).all().item()
        check(ok, f"{key} all finite")

    # Shape vs GT
    dp = out["disp_pred"]
    gt = batch["disp_filtered"]
    check(dp.shape == gt.shape,
          f"disp_pred {tuple(dp.shape)} == GT {tuple(gt.shape)}")

    # Loss computable
    loss_fn = build_disparity_loss(cfg)
    df = batch["disp_filtered"].to(device)
    vf = batch["valid_filtered"].to(device)
    ds = batch["disp_single"].to(device)
    vs = batch["valid_single"].to(device)

    loss_out = loss_fn(dp, df, vf, ds, vs)
    check(torch.isfinite(loss_out.total_loss).item(),
          f"total_loss finite: {loss_out.total_loss.item():.4f}")
    print(f"  epe_filtered: {loss_out.epe_filtered:.2f} px")
    print(f"  epe_single:   {loss_out.epe_single:.2f} px")

    total = passed + failed
    print(f"\n{'=' * 55}")
    print(f"Results: {passed}/{total} passed")
    if failed:
        print(f"         {failed} FAILED")
        sys.exit(1)
    else:
        print("All checks passed — checkpoint is healthy.")
    print("=" * 55)


if __name__ == '__main__':
    main()
