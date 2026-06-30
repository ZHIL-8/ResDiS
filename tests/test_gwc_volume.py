"""Unit tests for group-wise correlation cost volume.

Coverage:
    - groupwise_correlation: shape, numerical correctness
    - build_gwc_volume:      shape, d=0, d>0, padding, contiguity, NaN
    - GWCVolumeBuilder:      zero parameters, output matches functional
    - Input validation:      shape mismatches, divisibility errors

Run from project root:
    python tests/test_gwc_volume.py
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch

from cost_volume.gwc_volume import (
    groupwise_correlation,
    build_gwc_volume,
    GWCVolumeBuilder,
)


# ---- Helpers -------------------------------------------------------------

def check(cond, msg):
    if cond:
        print(f"  [PASS] {msg}")
        return True
    else:
        print(f"  [FAIL] {msg}")
        return False


# ---- Test 1: groupwise_correlation shape ---------------------------------

def test_groupwise_correlation_shape():
    print("\n--- Test 1: groupwise_correlation shape ---")
    fea_l = torch.randn(2, 64, 64, 128)
    fea_r = torch.randn(2, 64, 64, 128)
    corr = groupwise_correlation(fea_l, fea_r, num_groups=8)
    return check(corr.shape == (2, 8, 64, 128),
                 f"corr.shape == (2, 8, 64, 128)  (got {tuple(corr.shape)})")


# ---- Test 2: groupwise_correlation numerical correctness ------------------

def test_groupwise_correlation_numerical():
    print("\n--- Test 2: groupwise_correlation numerical correctness ---")
    # fea_l: [1, 4, 1, 1], fea_r: [1, 4, 1, 1], num_groups=2
    # Group 0: ch 0,1   Group 1: ch 2,3
    fea_l = torch.tensor([[[[1.0]], [[2.0]], [[3.0]], [[4.0]]]])  # [1,4,1,1]
    fea_r = torch.tensor([[[[2.0]], [[3.0]], [[4.0]], [[5.0]]]])

    corr = groupwise_correlation(fea_l, fea_r, num_groups=2)  # [1, 2, 1, 1]

    expected_g0 = (1.0 * 2.0 + 2.0 * 3.0) / 2.0   # mean of ch 0,1: (2+6)/2 = 4.0
    expected_g1 = (3.0 * 4.0 + 4.0 * 5.0) / 2.0   # mean of ch 2,3: (12+20)/2 = 16.0

    ok0 = torch.allclose(corr[0, 0, 0, 0], torch.tensor(expected_g0), atol=1e-6)
    ok1 = torch.allclose(corr[0, 1, 0, 0], torch.tensor(expected_g1), atol=1e-6)

    passed = True
    passed &= check(ok0, f"group 0: expected {expected_g0}, got {corr[0, 0, 0, 0].item()}")
    passed &= check(ok1, f"group 1: expected {expected_g1}, got {corr[0, 1, 0, 0].item()}")
    return passed


# ---- Test 3: build_gwc_volume shape --------------------------------------

def test_build_gwc_volume_shape():
    print("\n--- Test 3: build_gwc_volume shape ---")
    F_L = torch.randn(2, 64, 64, 128)
    F_R = torch.randn(2, 64, 64, 128)
    volume = build_gwc_volume(F_L, F_R, max_disp=192, feature_scale=4, num_groups=8)
    expected = (2, 8, 48, 64, 128)
    return check(volume.shape == expected,
                 f"volume.shape == {expected}  (got {tuple(volume.shape)})")


# ---- Test 4: d=0 correctness ---------------------------------------------

def test_build_gwc_volume_d0():
    print("\n--- Test 4: d=0 correctness ---")
    F_L = torch.randn(2, 64, 32, 64)
    F_R = torch.randn(2, 64, 32, 64)
    volume = build_gwc_volume(F_L, F_R, max_disp=192, feature_scale=4, num_groups=8)

    corr_direct = groupwise_correlation(F_L, F_R, num_groups=8)
    corr_d0 = volume[:, :, 0, :, :]

    ok = torch.allclose(corr_d0, corr_direct, atol=1e-6)
    diff = (corr_d0 - corr_direct).abs().max().item()
    return check(ok, f"volume[:,:,0] == groupwise_correlation(F_L, F_R)  (max diff: {diff:.2e})")


# ---- Test 5: d>0 correctness ---------------------------------------------

def test_build_gwc_volume_d_gt_0():
    print("\n--- Test 5: d>0 correctness (d=5) ---")
    F_L = torch.randn(2, 64, 32, 64)
    F_R = torch.randn(2, 64, 32, 64)
    volume = build_gwc_volume(F_L, F_R, max_disp=192, feature_scale=4, num_groups=8)

    d_test = 5
    corr_vol = volume[:, :, d_test, :, d_test:]            # valid region from volume
    left_crop = F_L[:, :, :, d_test:]
    right_crop = F_R[:, :, :, :-d_test]
    corr_manual = groupwise_correlation(left_crop, right_crop, num_groups=8)

    ok = torch.allclose(corr_vol, corr_manual, atol=1e-6)
    diff = (corr_vol - corr_manual).abs().max().item()
    return check(ok,
                 f"volume[:,:,5,:,5:] == groupwise_correlation(crop_L, crop_R)  "
                 f"(max diff: {diff:.2e})")


# ---- Test 6: invalid region is zeros -------------------------------------

def test_build_gwc_volume_invalid_zeros():
    print("\n--- Test 6: invalid region is zeros (d=5) ---")
    F_L = torch.randn(2, 64, 32, 64)
    F_R = torch.randn(2, 64, 32, 64)
    volume = build_gwc_volume(F_L, F_R, max_disp=192, feature_scale=4, num_groups=8)

    d_test = 5
    invalid = volume[:, :, d_test, :, :d_test]
    all_zero = (invalid == 0).all()

    return check(all_zero,
                 f"volume[:,:,5,:,:5] should be all zeros  "
                 f"(got {(invalid == 0).sum().item()}/{invalid.numel()} zeros)")


# ---- Test 7: no NaN / Inf ------------------------------------------------

def test_build_gwc_volume_finite():
    print("\n--- Test 7: no NaN / Inf ---")
    F_L = torch.randn(2, 64, 32, 64)
    F_R = torch.randn(2, 64, 32, 64)
    volume = build_gwc_volume(F_L, F_R, max_disp=192, feature_scale=4, num_groups=8)

    all_finite = torch.isfinite(volume).all().item()
    return check(all_finite, f"volume all finite: {all_finite}")


# ---- Test 8: contiguous --------------------------------------------------

def test_build_gwc_volume_contiguous():
    print("\n--- Test 8: contiguous ---")
    F_L = torch.randn(2, 64, 32, 64)
    F_R = torch.randn(2, 64, 32, 64)
    volume = build_gwc_volume(F_L, F_R, max_disp=192, feature_scale=4, num_groups=8)

    return check(volume.is_contiguous(),
                 f"volume.is_contiguous() == {volume.is_contiguous()}")


# ---- Test 9: input validation --------------------------------------------

def test_input_validation():
    print("\n--- Test 9: input validation ---")
    passed = 0
    total = 3

    # 9a. fea_l != fea_r shape
    try:
        groupwise_correlation(torch.randn(2, 64, 32, 64),
                              torch.randn(2, 64, 32, 50), num_groups=8)
        check(False, "9a: should reject shape mismatch")
    except AssertionError:
        passed += 1
        check(True, "9a: rejects fea_l != fea_r shape")

    # 9b. C % num_groups != 0
    try:
        groupwise_correlation(torch.randn(2, 64, 32, 64),
                              torch.randn(2, 64, 32, 64), num_groups=7)
        check(False, "9b: should reject num_groups=7 for C=64")
    except AssertionError:
        passed += 1
        check(True, "9b: rejects indivisible num_groups (64 % 7 != 0)")

    # 9c. max_disp % feature_scale != 0
    try:
        build_gwc_volume(torch.randn(2, 64, 32, 64),
                         torch.randn(2, 64, 32, 64),
                         max_disp=193, feature_scale=4, num_groups=8)
        check(False, "9c: should reject max_disp=193 with feature_scale=4")
    except AssertionError:
        passed += 1
        check(True, "9c: rejects max_disp=193 (193 % 4 != 0)")

    return passed == total


# ---- Test 10: GWCVolumeBuilder zero parameters & output match -------------

def test_gwc_volume_builder():
    print("\n--- Test 10: GWCVolumeBuilder ---")
    F_L = torch.randn(2, 64, 32, 64)
    F_R = torch.randn(2, 64, 32, 64)

    builder = GWCVolumeBuilder(max_disp=192, feature_scale=4, num_groups=8)
    volume_nn = builder(F_L, F_R)
    volume_fn = build_gwc_volume(F_L, F_R, max_disp=192, feature_scale=4, num_groups=8)

    passed = True
    passed &= check(len(list(builder.parameters())) == 0,
                    f"GWCVolumeBuilder has 0 learnable parameters")
    passed &= check(torch.equal(volume_nn, volume_fn),
                    "GWCVolumeBuilder output == build_gwc_volume output")
    return passed


# ---- Test 11: train / eval mode does not affect output --------------------

def test_train_eval_invariance():
    print("\n--- Test 11: train/eval invariance ---")
    F_L = torch.randn(1, 64, 16, 32)
    F_R = torch.randn(1, 64, 16, 32)

    builder = GWCVolumeBuilder(max_disp=192, feature_scale=4, num_groups=8)

    builder.eval()
    with torch.no_grad():
        vol_eval = builder(F_L, F_R).clone()

    builder.train()
    vol_train = builder(F_L, F_R)   # no dropout / BN → should be identical

    ok = torch.equal(vol_eval, vol_train)
    return check(ok, "train mode == eval mode output (parameter-free)")


# ---- Test 12: disparity direction correctness -----------------------------

def test_disparity_direction():
    r"""Verify the left-view disparity convention:  x_right = x_left - d.

    Constructs a minimal controlled case:

        B = 1, C = 8, H = 1, W = 10, num_groups = 2, max_disp_feat = 4

    F_L[:, :, 0, 5] = 1.0   (a distinctive feature at x=5 in the left image)
    F_R[:, :, 0, 3] = 1.0   (the SAME feature at x=3 in the right image)

    The true disparity is:  5 - 3 = 2.

    At left-image pixel x=5, the similarity curve sim(d) across
    d = 0..3 should peak at d = 2.

    If the direction were reversed (comparing the wrong slices), the
    peak would land elsewhere and this test would fail.
    """
    print("\n--- Test 12: disparity direction ---")

    B, C, H, W = 1, 8, 1, 10
    num_groups = 2
    max_disp_feat = 4

    # --- Build controlled features ---
    F_L = torch.zeros(B, C, H, W)
    F_R = torch.zeros(B, C, H, W)

    F_L[:, :, 0, 5] = 1.0    # distinctive pattern at left  x=5
    F_R[:, :, 0, 3] = 1.0    # same pattern at           right x=3
    # true disparity = 5 - 3 = 2

    # --- Build volume ---
    max_disp = max_disp_feat * 4   # feature_scale = 4
    volume = build_gwc_volume(F_L, F_R, max_disp=max_disp,
                              feature_scale=4, num_groups=num_groups)
    # volume: [1, 2, 4, 1, 10]

    # --- Extract similarity curve at left pixel x=5 ---
    # Average over groups for a single scalar per disparity
    sim = volume[0].mean(dim=0)[:, 0, 5]   # [D_feat] = [4]

    print(f"    sim(d) at left-pixel x=5:  "
          f"d=0: {sim[0].item():.4f}  "
          f"d=1: {sim[1].item():.4f}  "
          f"d=2: {sim[2].item():.4f}  "
          f"d=3: {sim[3].item():.4f}")

    argmax_d = sim.argmax().item()
    print(f"    argmax_d = {argmax_d}  (expected 2)")

    passed = True

    # d=2 must be the highest
    passed &= check(argmax_d == 2,
                    f"argmax_d == 2  (got {argmax_d})")

    # d=2 must be strictly greater than d=0, d=1, d=3
    for d in [0, 1, 3]:
        passed &= check(sim[2] > sim[d],
                        f"sim(2)={sim[2].item():.4f} > sim({d})={sim[d].item():.4f}")

    # d != 2 values should be near zero
    passed &= check(torch.allclose(sim[0], torch.tensor(0.0), atol=1e-6),
                    f"sim(0) ≈ 0.0  (got {sim[0].item():.6f})")
    passed &= check(torch.allclose(sim[1], torch.tensor(0.0), atol=1e-6),
                    f"sim(1) ≈ 0.0  (got {sim[1].item():.6f})")
    passed &= check(torch.allclose(sim[3], torch.tensor(0.0), atol=1e-6),
                    f"sim(3) ≈ 0.0  (got {sim[3].item():.6f})")
    # d=2 should be non-zero
    passed &= check(sim[2] > 0.01,
                    f"sim(2) > 0  (got {sim[2].item():.4f})")

    return passed


# ---- Test 13: check_finite flag triggers on NaN ---------------------------

def test_check_finite_nan():
    """Verify check_finite=True catches NaN in inputs / outputs."""
    print("\n--- Test 13: check_finite flag ---")

    clean = torch.randn(1, 8, 4, 10)
    passed = True

    # 13a. check_finite=False silently passes with NaN input
    bad = clean.clone()
    bad[0, 0, 0, 0] = float('nan')

    try:
        groupwise_correlation(bad, clean, num_groups=2, check_finite=False)
        passed &= check(True, "13a: check_finite=False passes (does not crash on NaN)")
    except AssertionError:
        passed &= check(False, "13a: check_finite=False should NOT crash")

    # 13b. check_finite=True raises on NaN in fea_l
    try:
        groupwise_correlation(bad, clean, num_groups=2, check_finite=True)
        passed &= check(False, "13b: should have raised on NaN in fea_l")
    except AssertionError as e:
        passed &= check('NaN' in str(e) or 'finite' in str(e),
                        f"13b: raises on NaN in fea_l  ({e})")

    # 13c. check_finite=True raises on NaN in fea_r
    try:
        groupwise_correlation(clean, bad, num_groups=2, check_finite=True)
        passed &= check(False, "13c: should have raised on NaN in fea_r")
    except AssertionError as e:
        passed &= check('NaN' in str(e) or 'finite' in str(e),
                        f"13c: raises on NaN in fea_r  ({e})")

    # 13d. build_gwc_volume with check_finite=True catches NaN input
    try:
        build_gwc_volume(bad, clean, max_disp=8, feature_scale=4,
                         num_groups=2, check_finite=True)
        passed &= check(False, "13d: should have raised on NaN in volume input")
    except AssertionError as e:
        passed &= check('NaN' in str(e) or 'finite' in str(e),
                        f"13d: raises on NaN in fea_l for volume  ({e})")

    # 13e. Default behaviour: check_finite=False (no crash)
    try:
        groupwise_correlation(clean, clean, num_groups=2)
        passed &= check(True, "13e: default check_finite=False, clean input passes")
    except AssertionError:
        passed &= check(False, "13e: default should pass on clean input")

    return passed


# ---- Main ----------------------------------------------------------------

def main():
    print("=" * 55)
    print("GWC Volume — Unit Tests")
    print("=" * 55)

    tests = [
        test_groupwise_correlation_shape,
        test_groupwise_correlation_numerical,
        test_build_gwc_volume_shape,
        test_build_gwc_volume_d0,
        test_build_gwc_volume_d_gt_0,
        test_build_gwc_volume_invalid_zeros,
        test_build_gwc_volume_finite,
        test_build_gwc_volume_contiguous,
        test_input_validation,
        test_gwc_volume_builder,
        test_train_eval_invariance,
        test_disparity_direction,
        test_check_finite_nan,
    ]

    passed = sum(1 for t in tests if t())
    total = len(tests)

    print(f"\n{'=' * 55}")
    print(f"Results: {passed}/{total} passed")
    if passed < total:
        print(f"         {total - passed} FAILED")
        sys.exit(1)
    else:
        print("All tests passed.")
        sys.exit(0)


if __name__ == '__main__':
    main()
