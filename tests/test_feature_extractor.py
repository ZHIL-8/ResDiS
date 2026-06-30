"""Unit tests for RGBNIRResNet34FeatureExtractor.

No external test framework required — plain Python asserts.

Run from project root:
    python tests/test_feature_extractor.py
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch

from feature.extractor import RGBNIRResNet34FeatureExtractor


_WEIGHT_PATH = os.path.join(
    _project_root, 'feature', 'pretrained_weight', 'resnet34.bin'
)


def run_all_tests():
    print("=" * 55)
    print("RGBNIRResNet34FeatureExtractor — Unit Tests")
    print("=" * 55)

    # ---- Build ----
    print("\n[Setup] Building extractor (debug=False) ...")
    extractor = RGBNIRResNet34FeatureExtractor(_WEIGHT_PATH, debug=False)
    extractor.eval()

    left_rgb = torch.randn(2, 3, 256, 512)
    right_nir = torch.randn(2, 1, 256, 512)
    B, _, H, W = left_rgb.shape

    with torch.no_grad():
        F_L, F_R = extractor(left_rgb, right_nir)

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

    # ---- 1. Output shapes ----
    print("\n--- Output shapes ---")
    check(F_L.shape == (B, 64, H // 4, W // 4),
          f"F_L shape: expected ({B}, 64, {H//4}, {W//4}), got {tuple(F_L.shape)}")
    check(F_R.shape == (B, 64, H // 4, W // 4),
          f"F_R shape: expected ({B}, 64, {H//4}, {W//4}), got {tuple(F_R.shape)}")
    check(F_L.shape == F_R.shape,
          f"F_L {tuple(F_L.shape)} == F_R {tuple(F_R.shape)}")

    # ---- 2. Finite values ----
    print("\n--- Finite values ---")
    check(torch.isfinite(F_L).all().item(), "F_L: all finite")
    check(torch.isfinite(F_R).all().item(), "F_R: all finite")

    # ---- 3. L2 norm ----
    print("\n--- L2 norm ---")
    for name, F in [('F_L', F_L), ('F_R', F_R)]:
        norms = torch.norm(F, p=2, dim=1)
        ok = torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
        dev = (norms - 1.0).abs().max().item()
        check(ok, f"{name}: channel-wise L2 norm ≈ 1.0  (max dev = {dev:.2e})")

    # ---- 4. Debug mode ----
    print("\n--- Debug mode ---")
    F_L_base = F_L.clone()
    F_R_base = F_R.clone()

    extractor.debug = True
    with torch.no_grad():
        F_L_dbg, F_R_dbg = extractor(left_rgb, right_nir)
    extractor.debug = False

    check(torch.equal(F_L_base, F_L_dbg), "debug=True does not change F_L")
    check(torch.equal(F_R_base, F_R_dbg), "debug=True does not change F_R")

    # ---- 5. Input validation ----
    print("\n--- Input validation ---")
    try:
        extractor(torch.randn(2, 1, 256, 512), right_nir)
        check(False, "should reject 1-channel left_rgb")
    except AssertionError:
        check(True, "correctly rejects 1-channel left_rgb")

    try:
        extractor(left_rgb, torch.randn(2, 3, 256, 512))
        check(False, "should reject 3-channel right_nir")
    except AssertionError:
        check(True, "correctly rejects 3-channel right_nir")

    # ---- 6. Channel config ----
    print("\n--- Channel config ---")
    check(extractor.rgb_branch.conv1.in_channels == 3,
          f"RGB conv1.in_channels = {extractor.rgb_branch.conv1.in_channels}")
    check(extractor.nir_branch.conv1.in_channels == 1,
          f"NIR conv1.in_channels = {extractor.nir_branch.conv1.in_channels}")
    check(extractor.nir_branch.conv1.weight.shape == (64, 1, 7, 7),
          f"NIR conv1.weight shape = {tuple(extractor.nir_branch.conv1.weight.shape)}")

    # ---- 7. Gradient flow ----
    print("\n--- Gradient flow ---")
    extractor.train()
    left_g = torch.randn(1, 3, 128, 256)
    right_g = torch.randn(1, 1, 128, 256)
    F_L_g, F_R_g = extractor(left_g, right_g)
    loss = F_L_g.sum() + F_R_g.sum()
    loss.backward()

    check(extractor.rgb_branch.projection.weight.grad is not None,
          "rgb_branch.projection has grad")
    check(extractor.nir_branch.projection.weight.grad is not None,
          "nir_branch.projection has grad")
    extractor.eval()

    # ---- Summary ----
    total = passed + failed
    print(f"\n{'=' * 55}")
    print(f"Results: {passed}/{total} passed")
    if failed:
        print(f"         {failed} FAILED")
        sys.exit(1)
    else:
        print("All tests passed.")
        sys.exit(0)


if __name__ == '__main__':
    run_all_tests()