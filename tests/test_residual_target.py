"""Unit tests for ResidualTargetBuilder and mask-aware downsample.

Run from project root:
    python tests/test_residual_target.py
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch

from model.diffusion.residual_target import (
    mask_aware_downsample_disparity,
    build_residual_target,
    ResidualTargetBuilder,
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
# Test 1: mask_aware_downsample_disparity shape
# ═══════════════════════════════════════════════════════

def test_mask_aware_shape():
    print("\n--- Test 1: mask_aware_downsample_disparity shape ---")
    B, H, W, fs = 2, 256, 512, 4
    disp = torch.rand(B, H, W) * 20
    mask = torch.ones(B, H, W, dtype=torch.bool)
    dl, vl = mask_aware_downsample_disparity(disp, mask, feature_scale=fs)

    check(dl.shape == (B, 64, 128),
          f"disp_low ({B},64,128) (got {tuple(dl.shape)})")
    check(vl.shape == (B, 64, 128),
          f"valid_low ({B},64,128) (got {tuple(vl.shape)})")
    check(dl.dtype == torch.float32, "disp_low float32")
    check(vl.dtype == torch.bool, "valid_low bool")
    check(torch.isfinite(dl).all(), "disp_low all finite")


# ═══════════════════════════════════════════════════════
# Test 2: constant all-valid
# ═══════════════════════════════════════════════════════

def test_mask_aware_constant():
    print("\n--- Test 2: all-valid, constant 40px → 10 feat px ---")
    disp = torch.ones(1, 8, 8) * 40.0
    mask = torch.ones(1, 8, 8, dtype=torch.bool)
    dl, vl = mask_aware_downsample_disparity(disp, mask, feature_scale=4)

    check(dl.shape == (1, 2, 2), f"shape (1,2,2) (got {tuple(dl.shape)})")
    check(torch.allclose(dl, torch.tensor(10.0)),
          f"40/4=10.0 (got {dl[0,0,0].item():.4f})")
    check(vl.all(), "all valid_low True")


# ═══════════════════════════════════════════════════════
# Test 3: partial valid
# ═══════════════════════════════════════════════════════

def test_mask_aware_partial():
    print("\n--- Test 3: partial valid — 50% → only valid avg'd ---")
    disp = torch.ones(1, 4, 4) * 80.0
    mask = torch.zeros(1, 4, 4, dtype=torch.bool)
    mask[0, :2, :] = True              # 8/16 = 50% valid
    dl, vl = mask_aware_downsample_disparity(
        disp, mask, feature_scale=4, min_valid_ratio=0.25,
    )
    # Only valid pixels (all 80) averaged → 80/4 = 20
    check(dl.shape == (1, 1, 1), f"shape (1,1,1) (got {tuple(dl.shape)})")
    check(abs(dl[0, 0, 0].item() - 20.0) < 0.01,
          f"80/4=20.0 (got {dl[0,0,0].item():.4f})")
    check(vl[0, 0, 0].item(), "50% ≥ 25% → valid_low=True")


# ═══════════════════════════════════════════════════════
# Test 4: invalid block (too few valid)
# ═══════════════════════════════════════════════════════

def test_mask_aware_invalid():
    print("\n--- Test 4: too few valid → valid_low=False ---")
    disp = torch.ones(1, 4, 4) * 80.0
    mask = torch.zeros(1, 4, 4, dtype=torch.bool)
    mask[0, 0, 0] = True               # 1/16 = 6.25% valid
    dl, vl = mask_aware_downsample_disparity(
        disp, mask, feature_scale=4, min_valid_ratio=0.25,
    )
    check(not vl[0, 0, 0].item(),
          f"6.25% < 25% → valid_low=False (got {vl[0,0,0].item()})")
    check(dl[0, 0, 0].item() == 0.0,
          f"invalid → disp_low=0 (got {dl[0,0,0].item():.4f})")


# ═══════════════════════════════════════════════════════
# Test 5: build_residual_target shape
# ═══════════════════════════════════════════════════════

def test_build_shape():
    print("\n--- Test 5: build_residual_target shape ---")
    B, H, W, fs = 2, 256, 512, 4
    disp = torch.rand(B, H, W) * 20
    mask = torch.ones(B, H, W, dtype=torch.bool)
    d0 = torch.rand(B, 64, 128) * 47

    out = build_residual_target(disp, mask, d0, feature_scale=fs,
                                 residual_clip_range=8.0)

    expected = [
        ("disp_gt_low",   (B, 64, 128)),
        ("valid_low",     (B, 64, 128)),
        ("residual_low",  (B, 64, 128)),
        ("x0",            (B, 1, 64, 128)),
        ("clip_mask",     (B, 64, 128)),
    ]
    for key, exp in expected:
        check(out[key].shape == exp,
              f"{key}: {tuple(out[key].shape)} (expected {exp})")
    check(out["valid_low"].dtype == torch.bool, "valid_low bool")
    check(torch.isfinite(out["x0"]).all(), "x0 finite")
    check(isinstance(out["clip_ratio"], float), "clip_ratio float")
    check(isinstance(out["abs_residual_mean"], float),
          "abs_residual_mean float")


# ═══════════════════════════════════════════════════════
# Test 6: residual numerical
# ═══════════════════════════════════════════════════════

def test_build_numerical():
    print("\n--- Test 6: build_residual_target numerical ---")
    disp = torch.ones(1, 256, 512) * 40.0
    mask = torch.ones(1, 256, 512, dtype=torch.bool)
    d0 = torch.ones(1, 64, 128) * 8.0

    out = build_residual_target(disp, mask, d0, feature_scale=4,
                                 residual_clip_range=8.0)

    valid = out["valid_low"]
    check(torch.allclose(out["disp_gt_low"][valid], torch.tensor(10.0), atol=0.01),
          "valid disp_gt_low=10")
    check(torch.allclose(out["residual_low"][valid], torch.tensor(2.0), atol=0.01),
          "valid residual_low=2")
    check(torch.allclose(out["x0"].squeeze(1)[valid], torch.tensor(0.25), atol=0.01),
          "valid x0=0.25")
    check(torch.all(out["disp_gt_low"][~valid] == 0),
          "invalid disp_gt_low=0")
    check(torch.all(out["residual_low"][~valid] == 0),
          "invalid residual_low=0")
    check(torch.all(out["x0"].squeeze(1)[~valid] == 0),
          "invalid x0=0")
    check(out["clip_ratio"] == 0.0,
          f"clip_ratio=0 (got {out['clip_ratio']})")
    check(abs(out["abs_residual_mean"] - 2.0) < 0.01,
          f"abs_residual_mean=2 (got {out['abs_residual_mean']:.4f})")


# ═══════════════════════════════════════════════════════
# Test 7: clipping
# ═══════════════════════════════════════════════════════

def test_invalid_low_residual_is_zero():
    print("\n--- Test 6b: invalid low-res positions have zero residual/x0 ---")
    B, H, W, fs = 1, 32, 32, 4
    disp = torch.ones(B, H, W) * 4.0
    mask = torch.ones(B, H, W, dtype=torch.bool)
    mask[:, :4, :4] = False
    d0 = torch.ones(B, H // fs, W // fs) * 8.0

    out = build_residual_target(
        disp, mask, d0,
        feature_scale=fs,
        residual_clip_range=4.0,
        min_valid_ratio=0.25,
    )

    invalid = ~out["valid_low"]
    check(invalid.any(), "test setup contains invalid low-res positions")
    check(torch.all(out["residual_low"][invalid] == 0),
          "invalid residual_low is zero")
    check(torch.all(out["x0"].squeeze(1)[invalid] == 0),
          "invalid x0 is zero")


def test_build_clipping():
    print("\n--- Test 7: clipping — residual beyond R → clamped ---")
    disp = torch.zeros(1, 256, 512)
    mask = torch.ones(1, 256, 512, dtype=torch.bool)
    d0 = torch.ones(1, 64, 128) * 40.0

    out = build_residual_target(disp, mask, d0, feature_scale=4,
                                 residual_clip_range=8.0)

    check(torch.allclose(out["x0"], torch.tensor(-1.0), atol=0.01),
          f"x0=-1 (clipped) (got {out['x0'][0,0,0,0].item():.4f})")
    check(abs(out["clip_ratio"] - 1.0) < 0.01,
          f"clip_ratio=1.0 (got {out['clip_ratio']:.4f})")


# ═══════════════════════════════════════════════════════
# Test 8: detach_d0 gradient isolation
# ═══════════════════════════════════════════════════════

def test_detach_d0():
    print("\n--- Test 8: detach_d0 gradient isolation ---")
    disp = torch.ones(1, 256, 512) * 40.0
    mask = torch.ones(1, 256, 512, dtype=torch.bool)

    # detach_d0=True → no grad on d0
    d0_a = torch.full((1, 64, 128), 8.0, requires_grad=True)
    out_a = build_residual_target(disp, mask, d0_a, feature_scale=4,
                                   residual_clip_range=8.0, detach_d0=True)
    check(d0_a.grad is None,
          "detach_d0=True: d0 has no grad (as expected)")

    # detach_d0=False → grad flows
    d0_b = torch.full((1, 64, 128), 8.0, requires_grad=True)
    d0_b.retain_grad()
    out_b = build_residual_target(disp, mask, d0_b, feature_scale=4,
                                   residual_clip_range=8.0, detach_d0=False)
    loss = out_b["x0"].mean()
    loss.backward()
    check(d0_b.grad is not None,
          f"detach_d0=False: d0 has grad (grad_mean={d0_b.grad.mean().item():.6f})")


# ═══════════════════════════════════════════════════════
# Test 9: ResidualTargetBuilder full forward
# ═══════════════════════════════════════════════════════

def test_builder_full():
    print("\n--- Test 9: ResidualTargetBuilder full forward ---")
    B, H, W, fs = 2, 256, 512, 4
    builder = ResidualTargetBuilder(
        feature_scale=fs, residual_clip_range=8.0,
    )
    disp_f = torch.rand(B, H, W) * 20
    valid_f = torch.ones(B, H, W, dtype=torch.bool)
    d0 = torch.rand(B, 64, 128) * 47
    disp_s = torch.rand(B, H, W) * 10
    valid_s = torch.rand(B, H, W) > 0.5

    out = builder(disp_f, valid_f, d0, disp_s, valid_s)

    for key in ["disp_gt_low", "valid_low", "residual_low", "x0",
                "clip_mask", "clip_ratio", "abs_residual_mean",
                "valid_low_ratio"]:
        check(key in out, f"'{key}' in output dict")

    check(out["x0"].shape == (B, 1, 64, 128),
          f"x0 ({B},1,64,128) (got {tuple(out['x0'].shape)})")
    check(out["valid_low"].dtype == torch.bool, "valid_low bool")
    check(isinstance(out["valid_low_ratio"], float), "valid_low_ratio float")


# ═══════════════════════════════════════════════════════
# Test 10: finite check
# ═══════════════════════════════════════════════════════

def test_finite():
    print("\n--- Test 10: finite check — all outputs ---")
    B, H, W = 2, 256, 512
    builder = ResidualTargetBuilder()
    disp_f = torch.rand(B, H, W) * 20
    valid_f = torch.ones(B, H, W, dtype=torch.bool)
    d0 = torch.rand(B, 64, 128) * 47
    out = builder(disp_f, valid_f, d0)

    for key, t in out.items():
        if isinstance(t, torch.Tensor):
            check(torch.isfinite(t).all(),
                  f"{key} all finite")
        else:
            check(True, f"{key} (scalar) OK")


# ═══════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════

def main():
    global _passed, _failed

    print("=" * 55)
    print("ResidualTargetBuilder — Unit Tests")
    print("=" * 55)

    tests = [
        test_mask_aware_shape,
        test_mask_aware_constant,
        test_mask_aware_partial,
        test_mask_aware_invalid,
        test_build_shape,
        test_build_numerical,
        test_invalid_low_residual_is_zero,
        test_build_clipping,
        test_detach_d0,
        test_builder_full,
        test_finite,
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
