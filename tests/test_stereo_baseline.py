"""Unit tests for non-diffusion StereoBaseline pipeline.

Covers CostAggregation3D, SoftArgminRegression, upsample_disparity,
and the full StereoBaseline end-to-end forward + backward.

Run from project root:
    python tests/test_stereo_baseline.py
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch

from model.cost_aggregation_3d import CostAggregation3D
from model.disparity_regression import SoftArgminRegression, upsample_disparity
from model.stereo_baseline import StereoBaseline

from feature.extractor import RGBNIRResNet34FeatureExtractor
from cost_volume.gwc_volume import GWCVolumeBuilder


_WEIGHT_PATH = os.path.join(
    _project_root, 'feature', 'pretrained_weight', 'resnet34.bin'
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


# ═══════════════════════════════════════════════════════════════════════
# Test 1: CostAggregation3D shape
# ═══════════════════════════════════════════════════════════════════════

def test_cost_aggregation_shape():
    print("\n--- Test 1: CostAggregation3D shape ---")
    model = CostAggregation3D(in_channels=8, base_channels=16)
    model.eval()

    gwc = torch.randn(2, 8, 48, 64, 128)
    with torch.no_grad():
        cost = model(gwc)

    check(cost.shape == (2, 48, 64, 128),
          f"cost.shape == (2, 48, 64, 128)  (got {tuple(cost.shape)})")
    check(torch.isfinite(cost).all(), "cost all finite")


# ═══════════════════════════════════════════════════════════════════════
# Test 2: SoftArgminRegression shape + prob sum
# ═══════════════════════════════════════════════════════════════════════

def test_disparity_regression():
    print("\n--- Test 2: SoftArgminRegression ---")
    module = SoftArgminRegression(max_disp=192, feature_scale=4)

    cost = torch.randn(2, 48, 64, 128, requires_grad=True)
    prob, disp_low = module(cost)

    check(prob.shape == (2, 48, 64, 128),
          f"prob.shape == (2, 48, 64, 128)  (got {tuple(prob.shape)})")
    check(disp_low.shape == (2, 64, 128),
          f"disp_low.shape == (2, 64, 128)  (got {tuple(disp_low.shape)})")

    # prob sums to 1 along disparity dim
    prob_sum = prob.sum(dim=1)
    ok = torch.allclose(prob_sum, torch.ones_like(prob_sum), atol=1e-5)
    max_dev = (prob_sum - 1.0).abs().max().item()
    check(ok, f"prob.sum(dim=1) ≈ 1.0  (max dev: {max_dev:.2e})")

    check(torch.isfinite(prob).all(), "prob all finite")
    check(torch.isfinite(disp_low).all(), "disp_low all finite")

    # disp_low in [0, D-1]
    lo, hi = disp_low.min().item(), disp_low.max().item()
    check(0 <= lo <= hi <= 47,
          f"disp_low in [0, 47]  (range [{lo:.2f}, {hi:.2f}])")


# ═══════════════════════════════════════════════════════════════════════
# Test 3: upsample_disparity
# ═══════════════════════════════════════════════════════════════════════

def test_upsample_disparity():
    print("\n--- Test 3: upsample_disparity ---")

    # Random
    disp_low = torch.rand(2, 64, 128) * 47.0
    disp_full = upsample_disparity(disp_low, target_size=(256, 512), feature_scale=4)

    check(disp_full.shape == (2, 256, 512),
          f"disp_full.shape == (2, 256, 512)  (got {tuple(disp_full.shape)})")
    check(torch.isfinite(disp_full).all(), "disp_full all finite")

    # Constant 10 → ~40
    disp_const = torch.full((1, 64, 128), 10.0)
    disp_full_c = upsample_disparity(disp_const, target_size=(256, 512),
                                     feature_scale=4)
    mean_val = disp_full_c.mean().item()
    check(abs(mean_val - 40.0) < 0.5,
          f"constant 10.0 → mean {mean_val:.2f} ≈ 40.0")

    # Backward
    disp_low_g = disp_const.clone().requires_grad_(True)
    disp_full_g = upsample_disparity(disp_low_g, (256, 512), feature_scale=4)
    disp_full_g.mean().backward()
    check(disp_low_g.grad is not None, "backward has grad")


# ═══════════════════════════════════════════════════════════════════════
# Test 4: Full StereoBaseline forward shapes
# ═══════════════════════════════════════════════════════════════════════

def test_stereo_baseline_shapes():
    print("\n--- Test 4: StereoBaseline forward shapes ---")

    extractor = RGBNIRResNet34FeatureExtractor(_WEIGHT_PATH, debug=False)
    volume_builder = GWCVolumeBuilder(max_disp=192, feature_scale=4, num_groups=8)
    aggregation = CostAggregation3D(in_channels=8, base_channels=16)
    regression = SoftArgminRegression(max_disp=192, feature_scale=4)

    model = StereoBaseline(
        feature_extractor=extractor,
        volume_builder=volume_builder,
        cost_aggregation=aggregation,
        disparity_regression=regression,
        max_disp=192,
        feature_scale=4,
        debug=False,
    )
    model.eval()

    left_rgb = torch.randn(2, 3, 256, 512).clamp(0, 1)
    right_nir = torch.randn(2, 1, 256, 512).clamp(0, 1)

    with torch.no_grad():
        out = model(left_rgb, right_nir)

    expected = [
        ("disp_pred",   (2, 256, 512)),
        ("disp_low",    (2, 64, 128)),
        ("prob",        (2, 48, 64, 128)),
        ("cost",        (2, 48, 64, 128)),
        ("gwc_volume",  (2, 8, 48, 64, 128)),
        ("F_L",         (2, 64, 64, 128)),
        ("F_R",         (2, 64, 64, 128)),
    ]

    for key, exp_shape in expected:
        check(key in out, f"'{key}' in output dict")
        if key in out:
            check(out[key].shape == exp_shape,
                  f"{key}: {tuple(out[key].shape)} (expected {exp_shape})")


# ═══════════════════════════════════════════════════════════════════════
# Test 5: Finite check on all outputs
# ═══════════════════════════════════════════════════════════════════════

def test_finite():
    print("\n--- Test 5: finite check ---")

    extractor = RGBNIRResNet34FeatureExtractor(_WEIGHT_PATH, debug=False)
    volume_builder = GWCVolumeBuilder(max_disp=192, feature_scale=4, num_groups=8)
    aggregation = CostAggregation3D(in_channels=8, base_channels=16)
    regression = SoftArgminRegression(max_disp=192, feature_scale=4)

    model = StereoBaseline(
        feature_extractor=extractor,
        volume_builder=volume_builder,
        cost_aggregation=aggregation,
        disparity_regression=regression,
        max_disp=192,
        feature_scale=4,
        debug=False,
    )
    model.eval()

    left_rgb = torch.randn(2, 3, 256, 512).clamp(0, 1)
    right_nir = torch.randn(2, 1, 256, 512).clamp(0, 1)

    with torch.no_grad():
        out = model(left_rgb, right_nir)

    all_ok = True
    for key, t in out.items():
        if not torch.isfinite(t).all():
            check(False, f"{key}: contains NaN / Inf")
            all_ok = False
    if all_ok:
        check(True, "all {n} outputs finite".format(n=len(out)))


# ═══════════════════════════════════════════════════════════════════════
# Test 6: Backward through full pipeline
# ═══════════════════════════════════════════════════════════════════════

def test_backward():
    print("\n--- Test 6: backward ---")

    extractor = RGBNIRResNet34FeatureExtractor(_WEIGHT_PATH, debug=False)
    volume_builder = GWCVolumeBuilder(max_disp=192, feature_scale=4, num_groups=8)
    aggregation = CostAggregation3D(in_channels=8, base_channels=16)
    regression = SoftArgminRegression(max_disp=192, feature_scale=4)

    model = StereoBaseline(
        feature_extractor=extractor,
        volume_builder=volume_builder,
        cost_aggregation=aggregation,
        disparity_regression=regression,
        max_disp=192,
        feature_scale=4,
        debug=False,
    )
    model.train()

    left_rgb = torch.randn(1, 3, 256, 512).clamp(0, 1)
    right_nir = torch.randn(1, 1, 256, 512).clamp(0, 1)

    out = model(left_rgb, right_nir)
    loss = out["disp_pred"].mean()
    loss.backward()

    # Check that trainable params got gradients
    params_with_grad = 0
    params_total = 0
    for name, p in model.named_parameters():
        params_total += 1
        if p.grad is not None:
            params_with_grad += 1

    check(params_with_grad > 0,
          f"{params_with_grad}/{params_total} params have grad after backward")

    # Specifically cost_aggregation should have grad
    agg_has_grad = all(
        p.grad is not None for p in model.cost_aggregation.parameters()
    )
    check(agg_has_grad, "cost_aggregation params all have grad")

    # grads should be finite
    grad_finite = all(
        p.grad is None or torch.isfinite(p.grad).all()
        for p in model.parameters()
    )
    check(grad_finite, "all gradients finite")


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    global _passed, _failed

    print("=" * 55)
    print("StereoBaseline — Unit Tests")
    print("=" * 55)

    tests = [
        test_cost_aggregation_shape,
        test_disparity_regression,
        test_upsample_disparity,
        test_stereo_baseline_shapes,
        test_finite,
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
