"""Unit tests for CostContextBuilder and probability statistics.

Run from project root:
    python tests/test_cost_context.py
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch
import torch.nn.functional as F

from model.diffusion.cost_context import (
    compute_probability_statistics,
    normalize_probability_statistics,
    FeatureContextProjection,
    CostContextBuilder,
)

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


# ═══════════════════════════════════════════════════════
# Test 1: compute_probability_statistics shape
# ═══════════════════════════════════════════════════════

def test_prob_stats_shape():
    print("\n--- Test 1: probability statistics shape ---")
    B, D, H, W = 2, 48, 64, 128
    prob = F.softmax(torch.randn(B, D, H, W), dim=1)
    stats = compute_probability_statistics(prob)

    for key in ["expected_disp", "variance", "entropy",
                "max_prob", "argmax_disp", "top1_top2_margin"]:
        check(key in stats, f"'{key}' in stats dict")
        check(stats[key].shape == (B, 1, H, W),
              f"{key}: shape ({B},1,{H},{W})")
    check(len(stats) == 6, f"6 statistics (got {len(stats)})")


# ═══════════════════════════════════════════════════════
# Test 2: probability statistics value range
# ═══════════════════════════════════════════════════════

def test_prob_stats_ranges():
    print("\n--- Test 2: probability statistics value ranges ---")
    B, D, H, W = 2, 48, 64, 128
    prob = F.softmax(torch.randn(B, D, H, W), dim=1)
    stats = compute_probability_statistics(prob)

    check((stats["max_prob"] >= 0).all().item() and
          (stats["max_prob"] <= 1).all().item(),
          f"max_prob in [0,1] "
          f"({stats['max_prob'].min():.3f}, {stats['max_prob'].max():.3f})")
    check((stats["entropy"] >= 0).all().item(),
          f"entropy >= 0  (min={stats['entropy'].min():.4f})")
    check((stats["top1_top2_margin"] >= 0).all().item(),
          f"top1_top2_margin >= 0  (min={stats['top1_top2_margin'].min():.4f})")
    check((stats["expected_disp"] >= 0).all().item() and
          (stats["expected_disp"] <= D - 1).all().item(),
          f"expected_disp in [0,{D-1}]")
    check((stats["argmax_disp"] >= 0).all().item() and
          (stats["argmax_disp"] <= D - 1).all().item(),
          f"argmax_disp in [0,{D-1}]")
    check(torch.isfinite(stats["variance"]).all(),
          "variance finite")

    # One-hot edge case
    onehot = torch.zeros(1, D, 1, 1)
    onehot[0, 12, 0, 0] = 1.0
    s = compute_probability_statistics(onehot)
    check(abs(s["entropy"].item()) < 1e-5,
          f"one-hot entropy ~ 0 (got {s['entropy'].item():.2e})")
    check(abs(s["max_prob"].item() - 1.0) < 1e-5,
          f"one-hot max_prob = 1 (got {s['max_prob'].item():.4f})")
    check(abs(s["top1_top2_margin"].item() - 1.0) < 1e-5,
          f"one-hot margin = 1")

    # Uniform edge case
    uniform = torch.ones(1, D, 1, 1) / D
    import math
    s2 = compute_probability_statistics(uniform)
    check(abs(s2["entropy"].item() - math.log(D)) < 0.01,
          f"uniform entropy ~ log(D)={math.log(D):.4f}")
    check(abs(s2["max_prob"].item() - 1.0 / D) < 0.01,
          f"uniform max_prob ~ 1/D")
    check(s2["top1_top2_margin"].item() < 1e-5,
          "uniform margin ~ 0")


# ═══════════════════════════════════════════════════════
# Test 3: normalize_probability_statistics
# ═══════════════════════════════════════════════════════

def test_normalize():
    print("\n--- Test 3: normalize_probability_statistics ---")
    B, D, H, W = 2, 48, 32, 64
    prob = F.softmax(torch.randn(B, D, H, W), dim=1)
    stats = compute_probability_statistics(prob)
    norm = normalize_probability_statistics(stats, max_disp_feat=D)

    for key in ["expected_disp_norm", "argmax_disp_norm",
                "variance_norm", "entropy_norm"]:
        check(key in norm, f"'{key}' in normalized dict")
        check(norm[key].shape == (B, 1, H, W),
              f"{key}: shape ({B},1,{H},{W})")

    check((norm["expected_disp_norm"] >= 0).all().item() and
          (norm["expected_disp_norm"] <= 1).all().item(),
          "expected_disp_norm in [0,1]")
    check((norm["argmax_disp_norm"] >= 0).all().item() and
          (norm["argmax_disp_norm"] <= 1).all().item(),
          "argmax_disp_norm in [0,1]")
    check((norm["entropy_norm"] >= 0).all().item() and
          (norm["entropy_norm"].max().item() < 1.1),
          f"entropy_norm roughly in [0,1] "
          f"(max={norm['entropy_norm'].max().item():.4f})")
    check(torch.isfinite(norm["variance_norm"]).all(),
          "variance_norm finite")

    # max_prob and top1_top2_margin preserved
    check(torch.equal(norm["max_prob"], stats["max_prob"]),
          "max_prob preserved")
    check(torch.equal(norm["top1_top2_margin"], stats["top1_top2_margin"]),
          "top1_top2_margin preserved")


# ═══════════════════════════════════════════════════════
# Test 4: FeatureContextProjection
# ═══════════════════════════════════════════════════════

def test_feature_projection():
    print("\n--- Test 4: FeatureContextProjection ---")
    B, C, H, W = 2, 64, 64, 128
    proj = FeatureContextProjection(in_channels=64, out_channels=16,
                                     norm_type="gn")
    F_L = torch.randn(B, C, H, W)
    F_ctx = proj(F_L)

    check(F_ctx.shape == (B, 16, H, W),
          f"F_ctx shape ({B},16,{H},{W}) (got {tuple(F_ctx.shape)})")
    check(torch.isfinite(F_ctx).all(), "F_ctx all finite")

    # Backward
    loss = F_ctx.mean()
    loss.backward()
    grad_ok = all(p.grad is not None for p in proj.parameters())
    check(grad_ok, "backward OK — all params have grad")

    n_p = sum(p.numel() for p in proj.parameters())
    check(n_p < 5000, f"lightweight: {n_p:,} < 5000")


# ═══════════════════════════════════════════════════════
# Test 5: CostContextBuilder full (C_ctx=23)
# ═══════════════════════════════════════════════════════

def test_cost_context_full():
    print("\n--- Test 5: CostContextBuilder full (C_ctx=23) ---")
    B, D, H, W = 2, 48, 64, 128
    prob = F.softmax(torch.randn(B, D, H, W), dim=1)
    disp_low = torch.rand(B, H, W) * (D - 1)
    F_L = torch.randn(B, 64, H, W)

    builder = CostContextBuilder(
        feature_channels=64, feature_context_channels=16,
        norm_type="gn",
    )
    ctx = builder(prob, disp_low, F_L)

    expected_C = 6 + 1 + 16  # 23
    check(ctx.shape == (B, expected_C, H, W),
          f"context shape ({B},{expected_C},{H},{W}) (got {tuple(ctx.shape)})")
    check(torch.isfinite(ctx).all(), "context all finite")

    n_p = sum(p.numel() for p in builder.parameters())
    print(f"  CostContextBuilder params: {n_p:,}")


# ═══════════════════════════════════════════════════════
# Test 6: disable feature context (C_ctx=7)
# ═══════════════════════════════════════════════════════

def test_cost_context_no_feature():
    print("\n--- Test 6: disable feature context (C_ctx=7) ---")
    B, D, H, W = 2, 48, 64, 128
    prob = F.softmax(torch.randn(B, D, H, W), dim=1)
    disp_low = torch.rand(B, H, W) * (D - 1)
    F_L = torch.randn(B, 64, H, W)

    builder = CostContextBuilder(
        use_feature_context=False, norm_type="gn",
    )
    ctx = builder(prob, disp_low, F_L)

    expected_C = 6 + 1  # 7
    check(ctx.shape == (B, expected_C, H, W),
          f"C_ctx=7 (got {tuple(ctx.shape)})")
    check(torch.isfinite(ctx).all(), "context all finite")


# ═══════════════════════════════════════════════════════
# Test 7: disable probability stats (C_ctx=17)
# ═══════════════════════════════════════════════════════

def test_cost_context_no_prob():
    print("\n--- Test 7: disable probability stats (C_ctx=17) ---")
    B, D, H, W = 2, 48, 64, 128
    prob = F.softmax(torch.randn(B, D, H, W), dim=1)
    disp_low = torch.rand(B, H, W) * (D - 1)
    F_L = torch.randn(B, 64, H, W)

    builder = CostContextBuilder(
        use_probability_stats=False, norm_type="gn",
    )
    ctx = builder(prob, disp_low, F_L)

    expected_C = 1 + 16  # 17
    check(ctx.shape == (B, expected_C, H, W),
          f"C_ctx=17 (got {tuple(ctx.shape)})")
    check(torch.isfinite(ctx).all(), "context all finite")


# ═══════════════════════════════════════════════════════
# Test 8: finite check on all code paths
# ═══════════════════════════════════════════════════════

def test_finite_all_paths():
    print("\n--- Test 8: finite check — all code paths ---")
    B, D, H, W = 2, 48, 32, 48
    prob = F.softmax(torch.randn(B, D, H, W), dim=1)
    disp_low = torch.rand(B, H, W) * (D - 1)
    F_L = torch.randn(B, 64, H, W)

    combinations = [
        (True,  True,  True,  23),
        (True,  True,  False, 7),
        (True,  False, True,  22),
        (True,  False, False, 6),
        (False, True,  True,  17),
        (False, True,  False, 1),
        (False, False, True,  16),
    ]
    for prob_on, disp_on, feat_on, expected_C in combinations:
        builder = CostContextBuilder(
            use_probability_stats=prob_on,
            use_disp_context=disp_on,
            use_feature_context=feat_on,
            norm_type="gn",
        )
        ctx = builder(prob, disp_low, F_L)
        check(ctx.shape == (B, expected_C, H, W),
              f"prob={int(prob_on)} disp={int(disp_on)} feat={int(feat_on)} "
              f"→ C_ctx={expected_C} (got {ctx.shape[1]})")
        check(torch.isfinite(ctx).all(),
              f"prob={int(prob_on)} disp={int(disp_on)} feat={int(feat_on)} "
              f"→ finite")


# ═══════════════════════════════════════════════════════
# Test 9: backward
# ═══════════════════════════════════════════════════════

def test_backward():
    print("\n--- Test 9: backward through CostContextBuilder ---")
    B, D, H, W = 1, 24, 16, 32
    cost = torch.randn(B, D, H, W, requires_grad=True)
    prob = F.softmax(cost, dim=1)
    disp_low = torch.rand(B, H, W) * (D - 1)
    F_L = torch.randn(B, 64, H, W, requires_grad=True)

    builder = CostContextBuilder(norm_type="gn")
    ctx = builder(prob, disp_low, F_L)
    loss = ctx.mean()
    loss.backward()

    check(cost.grad is not None,
          "backward: cost has grad (through prob stats)")
    check(F_L.grad is not None,
          "backward: F_L has grad (through feature projection)")
    check(all(p.grad is not None for p in builder.parameters()),
          "backward: builder params all have grad")


# ═══════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════

def main():
    global _passed, _failed

    print("=" * 55)
    print("CostContextBuilder — Unit Tests")
    print("=" * 55)

    tests = [
        test_prob_stats_shape,
        test_prob_stats_ranges,
        test_normalize,
        test_feature_projection,
        test_cost_context_full,
        test_cost_context_no_feature,
        test_cost_context_no_prob,
        test_finite_all_paths,
        test_backward,
    ]

    for t in tests:
        t()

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
