"""Unit tests for ResDiSLoss and associated utilities.

Run from project root:
    python tests/test_resdis_loss.py
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch

from loss import (
    DisparityLoss,
    DisparityLossWrapper,
)
from loss.resdis_loss import (
    ResDiSLoss,
    build_resdis_loss,
    flatten_loss_dict,
)
from utils.config import build_config

_passed = 0
_failed = 0


def check(cond, msg):
    global _passed, _failed
    if cond:
        _passed += 1
        print(f"  [PASS] {msg}")
    else:
        _failed += 1
        print(f"  [FAIL] {msg}")
    return cond


B, H, W, Hf, Wf = 2, 256, 512, 64, 128


# ── Shared fixtures ──────────────────────────────────

def _build_loss(w_base=1.0, w_diff=1.0, w_final=0.5):
    disp_fn = DisparityLoss(lambda_single=0.1)
    wrapper = DisparityLossWrapper(disp_fn)
    return ResDiSLoss(wrapper, w_base=w_base, w_diff=w_diff, w_final=w_final)


def _make_batch():
    return {
        "disp_filtered":   torch.rand(B, H, W) * 30,
        "valid_filtered":  torch.ones(B, H, W, dtype=torch.bool),
        "disp_single":     torch.rand(B, H, W) * 30,
        "valid_single":    torch.ones(B, H, W, dtype=torch.bool),
    }


# ═══════════════════════════════════════════════════════
# Test 1: baseline mode
# ═══════════════════════════════════════════════════════

def test_baseline_mode():
    print("\n--- Test 1: baseline mode ---")
    loss_mod = _build_loss()
    outs = {"mode": "baseline", "d0": torch.rand(B, H, W) * 30}

    r = loss_mod(outs, _make_batch())

    check(torch.isfinite(r["total_loss"]).item(), "total_loss finite")
    check(r["total_loss"].dim() == 0, "total_loss is scalar")
    check(r["loss_base"] is not None, "loss_base present")
    check(r["loss_diff"] is None, "loss_diff is None")
    check(r["loss_final"] is None, "loss_final is None")
    check(r["mode"] == "baseline", "mode = baseline")
    check(r["weighted_loss_base"] is not None, "weighted_loss_base present")
    check(r["weighted_loss_diff"] is None, "weighted_loss_diff is None")
    check(r["weighted_loss_final"] is None, "weighted_loss_final is None")

    # Flat keys
    check("base_epe_filtered" in r, "base_epe_filtered present")
    check("baseline_epe_filtered" in r, "baseline_epe_filtered alias present")
    check("base_bad1_filtered" in r, "base_bad1_filtered present")
    check(isinstance(r["base_epe_filtered"], float), "base_epe_filtered is float")
    check("final_epe_filtered" not in r, "no final_epe_filtered in baseline")

    # total = w_base * loss_base (w_base=1.0)
    delta = abs(r["total_loss"].item() - r["weighted_loss_base"].item())
    check(delta < 1e-6, f"total_loss == weighted_loss_base (diff={delta:.2e})")


# ═══════════════════════════════════════════════════════
# Test 2: diffusion_frozen mode
# ═══════════════════════════════════════════════════════

def test_diffusion_frozen_mode():
    print("\n--- Test 2: diffusion_frozen mode ---")
    loss_mod = _build_loss(w_base=1.0, w_diff=1.0, w_final=0.5)

    outs = {
        "mode":      "diffusion_frozen",
        "d0":        torch.rand(B, H, W) * 30,
        "d_final":   torch.rand(B, H, W) * 30,
        "loss_diff": torch.tensor(1.5),
        "refiner": {
            "clip_ratio":         0.35,
            "abs_residual_mean":  2.1,
            "valid_low":          torch.ones(B, Hf, Wf, dtype=torch.bool),
            "timesteps":          torch.tensor([3, 7, 12]),
        },
    }

    r = loss_mod(outs, _make_batch())

    check(torch.isfinite(r["total_loss"]).item(), "total_loss finite")
    check(r["loss_base"] is None, "loss_base is None (not in total)")
    check(r["loss_diff"] is not None, "loss_diff present")
    check(r["loss_final"] is not None, "loss_final present")
    check(r["mode"] == "diffusion_frozen", "mode correct")

    # total = w_diff*loss_diff + w_final*loss_final
    expected = (1.0 * r["loss_diff"] + 0.5 * r["loss_final"]).item()
    check(abs(r["total_loss"].item() - expected) < 1e-6,
          f"total = 1.0*diff + 0.5*final (got {r['total_loss'].item():.4f})")

    # Base metrics logged but not in total
    check("base_epe_filtered" in r, "base_epe_filtered present (log-only)")
    check("teacher_forced_final_epe_filtered" in r,
          "teacher_forced_final_epe_filtered present")
    check("final_epe_filtered" not in r, "no leaked final_epe_filtered")
    check(r["infer_available"] is False, "infer_available=false")

    # Diffusion metrics
    check(abs(r["diff_clip_ratio"] - 0.35) < 1e-6, "diff_clip_ratio = 0.35")
    check(abs(r["diff_abs_residual_mean"] - 2.1) < 1e-6,
          "diff_abs_residual_mean = 2.1")
    check(r["timestep_min"] == 3, "timestep_min = 3")
    check(r["timestep_max"] == 12, "timestep_max = 12")

    # w_base inactive
    check(r["w_base"] == 0.0, "w_base = 0.0 (inactive)")
    check(r["w_diff"] == 1.0, "w_diff = 1.0")
    check(r["w_final"] == 0.5, "w_final = 0.5")


# ═══════════════════════════════════════════════════════
# Test 3: joint mode
# ═══════════════════════════════════════════════════════

def test_joint_mode():
    print("\n--- Test 3: joint mode ---")
    loss_mod = _build_loss(w_base=1.0, w_diff=1.0, w_final=0.5)

    outs = {
        "mode":      "joint",
        "d0":        torch.rand(B, H, W) * 30,
        "d_final":   torch.rand(B, H, W) * 30,
        "loss_diff": torch.tensor(0.8),
    }

    r = loss_mod(outs, _make_batch())

    check(torch.isfinite(r["total_loss"]).item(), "total_loss finite")
    check(r["loss_base"] is not None, "loss_base present")
    check(r["loss_diff"] is not None, "loss_diff present")
    check(r["loss_final"] is not None, "loss_final present")
    check(r["mode"] == "joint", "mode correct")

    # total = w_base*loss_base + w_diff*loss_diff + w_final*loss_final
    expected = (r["weighted_loss_base"] +
                r["weighted_loss_diff"] +
                r["weighted_loss_final"]).item()
    check(abs(r["total_loss"].item() - expected) < 1e-6,
          f"total = sum(weighted) (got {r['total_loss'].item():.4f})")

    # All three weighted
    check(r["weighted_loss_base"] is not None, "weighted_loss_base present")
    check(r["weighted_loss_diff"] is not None, "weighted_loss_diff present")
    check(r["weighted_loss_final"] is not None, "weighted_loss_final present")

    # Both base and final flat metrics
    check("base_epe_filtered" in r, "base_epe_filtered present")
    check("teacher_forced_final_epe_filtered" in r,
          "teacher_forced_final_epe_filtered present")
    check("base_bad1_filtered" in r, "base_bad1_filtered present")
    check("teacher_forced_final_bad1_filtered" in r,
          "teacher_forced_final_bad1_filtered present")
    check("base_valid_filtered_ratio" in r, "base_valid_filtered_ratio present")
    check("teacher_forced_final_valid_filtered_ratio" in r,
          "teacher_forced_final_valid_filtered_ratio present")
    check("final_epe_filtered" not in r, "no leaked final_epe_filtered")


# ═══════════════════════════════════════════════════════
# Test 4: missing field error
# ═══════════════════════════════════════════════════════

def test_missing_field():
    print("\n--- Test 4: missing field -> error ---")
    loss_mod = _build_loss()

    # joint without d_final
    outs_bad = {"mode": "joint", "d0": torch.rand(B, H, W) * 30,
                "loss_diff": torch.tensor(0.5)}
    try:
        loss_mod(outs_bad, _make_batch())
        check(False, "should raise KeyError for missing d_final")
    except KeyError as e:
        check("d_final" in str(e), f"correct KeyError: {str(e)[:60]}")

    # baseline without d0
    outs_bad2 = {"mode": "baseline"}
    try:
        loss_mod(outs_bad2, _make_batch())
        check(False, "should raise KeyError for missing d0")
    except KeyError as e:
        check("d0" in str(e), f"correct KeyError: {str(e)[:60]}")

    # diffusion_frozen without loss_diff
    outs_bad3 = {"mode": "diffusion_frozen",
                 "d0": torch.rand(B, H, W) * 30,
                 "d_final": torch.rand(B, H, W) * 30}
    try:
        loss_mod(outs_bad3, _make_batch())
        check(False, "should raise KeyError for missing loss_diff")
    except KeyError as e:
        check("loss_diff" in str(e), f"correct KeyError: {str(e)[:60]}")


# ═══════════════════════════════════════════════════════
# Test 5: unsupported mode error
# ═══════════════════════════════════════════════════════

def test_unsupported_mode():
    print("\n--- Test 5: unsupported mode -> error ---")
    loss_mod = _build_loss()

    try:
        loss_mod({"mode": "unknown"}, _make_batch())
        check(False, "should raise ValueError")
    except ValueError as e:
        check("unknown" in str(e) or "unsupported" in str(e),
              f"correct ValueError: {str(e)[:60]}")

    # No mode at all
    try:
        loss_mod({}, _make_batch())
        check(False, "should raise ValueError for no mode")
    except ValueError as e:
        check("mode" in str(e).lower(),
              f"correct error for no mode: {str(e)[:60]}")


# ═══════════════════════════════════════════════════════
# Test 6: finite check — all modes
# ═══════════════════════════════════════════════════════

def test_all_finite():
    print("\n--- Test 6: all losses finite across modes ---")
    loss_mod = _build_loss()

    outputs = [
        ("baseline", {"mode": "baseline", "d0": torch.rand(B, H, W) * 30}),
        ("diffusion_frozen", {"mode": "diffusion_frozen",
                               "d0": torch.rand(B, H, W) * 30,
                               "d_final": torch.rand(B, H, W) * 30,
                               "loss_diff": torch.tensor(1.0)}),
        ("joint", {"mode": "joint",
                    "d0": torch.rand(B, H, W) * 30,
                    "d_final": torch.rand(B, H, W) * 30,
                    "loss_diff": torch.tensor(1.0)}),
    ]

    for name, outs in outputs:
        r = loss_mod(outs, _make_batch())
        check(torch.isfinite(r["total_loss"]).item(),
              f"[{name}] total_loss finite")
        for k in ("loss_base", "loss_diff", "loss_final"):
            val = r.get(k)
            if val is not None:
                check(torch.isfinite(val).item(),
                      f"[{name}] {k} finite")


# ═══════════════════════════════════════════════════════
# Test 7: backward check
# ═══════════════════════════════════════════════════════

def test_backward():
    print("\n--- Test 7: backward ---")
    loss_mod = _build_loss()

    # Joint — both d0 and d_final as leaf tensors
    d0_g = torch.rand(B, H, W).mul_(30).requires_grad_(True)
    d_final_g = torch.rand(B, H, W).mul_(30).requires_grad_(True)
    outs = {
        "mode": "joint",
        "d0": d0_g, "d_final": d_final_g,
        "loss_diff": torch.tensor(1.0),
    }

    r = loss_mod(outs, _make_batch())
    r["total_loss"].backward()

    check(d0_g.grad is not None, "d0 has grad in joint")
    check(d_final_g.grad is not None, "d_final has grad in joint")
    check(torch.isfinite(d0_g.grad).all(), "d0 grad finite")
    check(torch.isfinite(d_final_g.grad).all(), "d_final grad finite")

    # Baseline mode — d0 only
    d0_b = torch.rand(B, H, W).mul_(30).requires_grad_(True)
    outs_b = {"mode": "baseline", "d0": d0_b}
    r_b = loss_mod(outs_b, _make_batch())
    r_b["total_loss"].backward()
    check(d0_b.grad is not None, "d0 has grad in baseline")
    check(torch.isfinite(d0_b.grad).all(), "d0 grad finite in baseline")


# ═══════════════════════════════════════════════════════
# Test 8: config-driven build
# ═══════════════════════════════════════════════════════

def test_config_build():
    print("\n--- Test 8: config-driven build ---")
    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)

    loss_mod = build_resdis_loss(cfg)
    check(isinstance(loss_mod, ResDiSLoss),
          f"returns ResDiSLoss (got {type(loss_mod).__name__})")

    # Config params match
    rdl_cfg = cfg.resdis_loss
    check(loss_mod.w_base == rdl_cfg.w_base,
          f"w_base = {rdl_cfg.w_base} (got {loss_mod.w_base})")
    check(loss_mod.w_diff == rdl_cfg.w_diff,
          f"w_diff = {rdl_cfg.w_diff} (got {loss_mod.w_diff})")
    check(loss_mod.w_final == rdl_cfg.w_final,
          f"w_final = {rdl_cfg.w_final} (got {loss_mod.w_final})")

    # Quick forward in all three modes
    for stage in ("baseline", "diffusion_frozen", "joint"):
        outs = {"mode": stage, "d0": torch.rand(B, H, W) * 30,
                "d_final": torch.rand(B, H, W) * 30,
                "loss_diff": torch.tensor(0.5)}
        r = loss_mod(outs, _make_batch())
        check(torch.isfinite(r["total_loss"]).item(),
              f"config-built [{stage}]: total_loss finite")


# ═══════════════════════════════════════════════════════
# Test 9: flatten_loss_dict
# ═══════════════════════════════════════════════════════

def test_flatten():
    print("\n--- Test 9: flatten_loss_dict ---")
    loss_mod = _build_loss()

    # Joint mode gives the richest output
    outs = {
        "mode": "joint",
        "d0": torch.rand(B, H, W) * 30,
        "d_final": torch.rand(B, H, W) * 30,
        "loss_diff": torch.tensor(1.0),
        "refiner": {
            "clip_ratio": 0.1,
            "abs_residual_mean": 1.5,
            "timesteps": torch.tensor([5, 15]),
        },
    }

    r = loss_mod(outs, _make_batch())
    flat = flatten_loss_dict(r)

    check(isinstance(flat, dict), "returns dict")
    check("total_loss" in flat, "total_loss present")
    check("mode" in flat, "mode present")
    check("base_epe_filtered" in flat, "base_epe_filtered present")
    check("teacher_forced_final_epe_filtered" in flat,
          "teacher_forced_final_epe_filtered present")
    check("final_epe_filtered" not in flat, "no leaked final_epe_filtered")
    check("diff_loss" in flat, "diff_loss present")
    check("timestep_min" in flat, "timestep_min present")

    # None values omitted — verify via baseline result which has loss_diff=None
    check("loss_base" in flat, "loss_base present (not None in joint)")
    check("loss_diff" in flat, "loss_diff present (not None in joint)")

    # All values plain types
    for k, v in flat.items():
        check(isinstance(v, (int, float, str, bool, type(None))),
              f"{k}: plain type (got {type(v).__name__})")

    # Baseline mode — check None values omitted
    r_b = loss_mod({"mode": "baseline", "d0": torch.rand(B, H, W) * 30},
                   _make_batch())
    flat_b = flatten_loss_dict(r_b)
    check("loss_diff" not in flat_b, "None loss_diff omitted")
    check("weighted_loss_diff" not in flat_b, "None weighted omitted")


# ═══════════════════════════════════════════════════════
# Test 10: w_base=0, w_diff=1, w_final=0 → correct total
# ═══════════════════════════════════════════════════════

def test_weight_zero():
    print("\n--- Test 10: zero-weight components ---")
    loss_mod = _build_loss(w_base=0.0, w_diff=1.0, w_final=0.0)

    outs = {
        "mode": "joint",
        "d0": torch.rand(B, H, W) * 30,
        "d_final": torch.rand(B, H, W) * 30,
        "loss_diff": torch.tensor(2.0),
    }

    r = loss_mod(outs, _make_batch())

    # total should equal just loss_diff (since w_diff=1, others 0)
    check(abs(r["total_loss"].item() - 2.0) < 1e-6,
          f"total = loss_diff when others zero (got {r['total_loss'].item():.4f})")

    # Weighted losses reflect zero weights
    check(r["weighted_loss_base"].item() == 0.0 or
          abs(r["weighted_loss_base"].item()) < 1e-6,
          "weighted_loss_base ~= 0")
    check(r["weighted_loss_final"].item() == 0.0 or
          abs(r["weighted_loss_final"].item()) < 1e-6,
          "weighted_loss_final ~= 0")
    # But raw losses still computed
    check(r["loss_base"] is not None, "loss_base still computed")
    check(r["loss_final"] is not None, "loss_final still computed")

    # Backward still works — use a real loss_diff from an upstream tensor
    ld = torch.rand(B, H, W, requires_grad=True).mean()
    outs2 = {"mode": "joint", "d0": torch.rand(B, H, W) * 30,
             "d_final": torch.rand(B, H, W) * 30,
             "loss_diff": ld}
    r2 = loss_mod(outs2, _make_batch())
    r2["total_loss"].backward()
    check(True, "backward with zero weights: no crash")


# ═══════════════════════════════════════════════════════
# Test 11: compute_d0_metrics_in_diffusion=False
# ═══════════════════════════════════════════════════════

def test_no_d0_metrics_in_diffusion():
    print("\n--- Test 11: compute_d0_metrics_in_diffusion=False ---")
    loss_mod = ResDiSLoss(
        DisparityLossWrapper(DisparityLoss(lambda_single=0.1)),
        w_base=1.0, w_diff=1.0, w_final=0.5,
        compute_d0_metrics_in_diffusion=False,
    )

    outs = {
        "mode": "diffusion_frozen",
        "d0": torch.rand(B, H, W) * 30,
        "d_final": torch.rand(B, H, W) * 30,
        "loss_diff": torch.tensor(0.5),
    }

    r = loss_mod(outs, _make_batch())
    check("base_epe_filtered" not in r,
          "no base_epe_filtered when compute_d0=False")
    check("teacher_forced_final_epe_filtered" in r,
          "teacher_forced_final_epe_filtered still present")
    check("final_epe_filtered" not in r, "no leaked final_epe_filtered")


# ═══════════════════════════════════════════════════════
# Runner
# ═══════════════════════════════════════════════════════

def main():
    print("=" * 55)
    print("ResDiSLoss — Unit Tests")
    print("=" * 55)

    test_baseline_mode()
    test_diffusion_frozen_mode()
    test_joint_mode()
    test_missing_field()
    test_unsupported_mode()
    test_all_finite()
    test_backward()
    test_config_build()
    test_flatten()
    test_weight_zero()
    test_no_d0_metrics_in_diffusion()

    total = _passed + _failed
    print(f"\n{'=' * 55}")
    print(f"Results: {_passed}/{total} passed")
    if _failed:
        print(f"         {_failed} FAILED")
        sys.exit(1)
    else:
        print("All tests passed.")
        sys.exit(0)


if __name__ == '__main__':
    main()
