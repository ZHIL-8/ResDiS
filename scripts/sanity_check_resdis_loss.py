"""Sanity check: ResDiSLoss with real data across all three training modes.

Full pipeline:  dataloader -> ResidualDiffusionStereo.forward
                -> ResDiSLoss.forward -> backward -> gradient check.

Usage:
    python scripts/sanity_check_resdis_loss.py
    python scripts/sanity_check_resdis_loss.py --config config/baseline_hourglass.yaml
"""

import sys
import os
import json

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch

from utils.config import build_config
from data.build_dataloader import build_dataloaders
from model.build_model import build_residual_diffusion_stereo
from model.residual_diffusion_stereo import count_parameters
from loss.resdis_loss import build_resdis_loss, flatten_loss_dict


# ============================================================
# Main
# ============================================================

def main():
    config_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cli_args = []

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--config" and i + 1 < len(args):
            config_path = args[i + 1]; i += 2
        else:
            cli_args.append(args[i]); i += 1

    if not os.path.isabs(config_path):
        config_path = os.path.join(_project_root, config_path)

    cfg = build_config(config_path, cli_args=cli_args or None)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = os.path.join(_project_root, "outputs", "resdis_loss_sanity")
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 55)
    print("ResDiSLoss — Full Pipeline Sanity Check")
    print("=" * 55)
    print(f"Device:      {device}")

    # ── 1. Data ────────────────────────────────────────────
    print("\n[1] Data ...")
    train_loader, _ = build_dataloaders(cfg)
    batch = next(iter(train_loader))

    print(f"  Sample:           {batch['sample_id']}")
    print(f"  left_rgb:         {tuple(batch['left_rgb'].shape)}")
    print(f"  right_nir:        {tuple(batch['right_nir'].shape)}")
    n_vf = batch["valid_filtered"].sum().item()
    ttl = batch["valid_filtered"].numel()
    print(f"  valid_filtered:   {n_vf:,} px  ({n_vf / ttl * 100:.1f}%)")

    # ── 2. Build model + loss ──────────────────────────────
    print("\n[2] Building ResidualDiffusionStereo + ResDiSLoss ...")
    model = build_residual_diffusion_stereo(cfg)
    model.to(device)
    loss_fn = build_resdis_loss(cfg)

    # ── Helpers ────────────────────────────────────────────
    passed = 0
    failed = 0

    def check(cond, msg):
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"    [PASS] {msg}")
        else:
            failed += 1
            print(f"    [FAIL] {msg}")

    def _has_grad(module):
        return any(p.grad is not None for p in module.parameters())

    def _all_grad(module):
        params = list(module.parameters())
        if not params:
            return False
        return all(p.grad is not None for p in params)

    def print_loss_row(r, stage_name):
        """Print a consistent loss summary row."""
        print(f"\n  ---- {stage_name} ----")
        show = [
            "total_loss", "loss_base", "loss_diff", "loss_final",
            "weighted_loss_base", "weighted_loss_diff", "weighted_loss_final",
            "base_epe_filtered", "base_epe_single", "base_bad1_filtered",
            "teacher_forced_final_epe_filtered",
            "teacher_forced_final_epe_single",
            "teacher_forced_final_bad1_filtered",
            "diff_loss", "diff_clip_ratio", "diff_abs_residual_mean",
            "timestep_min", "timestep_max",
        ]
        for key in show:
            val = r.get(key)
            if val is None:
                continue
            if isinstance(val, torch.Tensor):
                print(f"  {key:30s} {val.item():.6f}")
            elif isinstance(val, float):
                if key.endswith("_mean") or key.endswith("_ratio"):
                    print(f"  {key:30s} {val:.4f}")
                elif key.startswith("base_ep") or key.startswith("final_ep"):
                    print(f"  {key:30s} {val:.2f} px")
                elif key.startswith("base_") or key.startswith("final_"):
                    print(f"  {key:30s} {val:.2f}%")
                else:
                    print(f"  {key:30s} {val:.4f}")

    # ══════════════════════════════════════════════════════
    # 3. Mode: baseline
    # ══════════════════════════════════════════════════════

    print(f"\n{'=' * 55}")
    print("[3] Mode: baseline")
    print("=" * 55)

    model.set_stage("baseline")
    model.train()
    model.zero_grad()

    out_b = model(batch)
    r_b = loss_fn(out_b, batch)
    print_loss_row(r_b, "baseline")

    r_b["total_loss"].backward()
    bs_grad_b = _has_grad(model.baseline)

    check(torch.isfinite(r_b["total_loss"]).item(), "total_loss finite")
    check(r_b["loss_base"] is not None, "loss_base present")
    check(r_b["loss_diff"] is None, "loss_diff is None")
    check(bs_grad_b, "baseline has grad")

    # ══════════════════════════════════════════════════════
    # 4. Mode: diffusion_frozen
    # ══════════════════════════════════════════════════════

    print(f"\n{'=' * 55}")
    print("[4] Mode: diffusion_frozen")
    print("=" * 55)

    model.set_stage("diffusion_frozen")
    model.train()
    model.zero_grad()

    out_df = model(batch)
    r_df = loss_fn(out_df, batch)
    print_loss_row(r_df, "diffusion_frozen")

    r_df["total_loss"].backward()
    bs_grad_df = _has_grad(model.baseline)
    rf_grad_df = _all_grad(model.refiner.denoiser)

    check(torch.isfinite(r_df["total_loss"]).item(), "total_loss finite")
    check(r_df["loss_diff"] is not None, "loss_diff present")
    check(r_df["loss_final"] is not None, "loss_final present")
    check("base_epe_filtered" in r_df, "base_epe logged")
    check("teacher_forced_final_epe_filtered" in r_df,
          "teacher_forced_final_epe logged")
    check("diff_clip_ratio" in r_df, "diff_clip_ratio present")
    check("timestep_min" in r_df, "timestep stats present")
    check(not bs_grad_df, "baseline NO grad (frozen)")
    check(rf_grad_df, "refiner denoiser has grad")

    # ══════════════════════════════════════════════════════
    # 5. Mode: joint
    # ══════════════════════════════════════════════════════

    print(f"\n{'=' * 55}")
    print("[5] Mode: joint")
    print("=" * 55)

    model.set_stage("joint")
    model.train()
    model.zero_grad()

    out_j = model(batch)
    r_j = loss_fn(out_j, batch)
    print_loss_row(r_j, "joint")

    r_j["total_loss"].backward()
    bs_grad_j = _has_grad(model.baseline)
    rf_grad_j = _all_grad(model.refiner.denoiser)

    check(torch.isfinite(r_j["total_loss"]).item(), "total_loss finite")
    check(r_j["loss_base"] is not None, "loss_base present")
    check(r_j["loss_diff"] is not None, "loss_diff present")
    check(r_j["loss_final"] is not None, "loss_final present")
    check("base_epe_filtered" in r_j, "base_epe present")
    check("teacher_forced_final_epe_filtered" in r_j,
          "teacher_forced_final_epe present")
    check(bs_grad_j, "baseline has grad in joint")
    check(rf_grad_j, "refiner denoiser has grad in joint")

    # ══════════════════════════════════════════════════════
    # 6. Save loss output as JSON
    # ══════════════════════════════════════════════════════

    print(f"\n{'=' * 55}")
    print("[6] Save loss outputs")
    print("=" * 55)

    # Use joint mode output (richest) for the saved JSON
    flat_j = flatten_loss_dict(r_j)
    json_path = os.path.join(out_dir, "loss_outputs.json")
    with open(json_path, 'w') as f:
        json.dump(flat_j, f, indent=2)
    print(f"  Saved: {json_path}")
    print(f"  Keys:  {list(flat_j.keys())}")

    # ══════════════════════════════════════════════════════
    # Summary
    # ══════════════════════════════════════════════════════

    total = passed + failed
    print(f"\n{'=' * 55}")
    print(f"Results: {passed}/{total} checks passed")
    if failed:
        print(f"         {failed} FAILED")
    else:
        print("Sanity check passed — ResDiSLoss pipeline works across all modes.")
    print("=" * 55)


if __name__ == '__main__':
    main()
