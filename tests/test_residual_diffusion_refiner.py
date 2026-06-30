"""Unit tests for ResidualDiffusionRefiner and its utility functions.

Run from project root:
    python tests/test_residual_diffusion_refiner.py
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch

from model.diffusion.residual_diffusion_refiner import (
    masked_mse_loss,
    decode_residual_prediction,
    ResidualDiffusionRefiner,
    build_residual_diffusion_refiner,
)
from model.diffusion.cost_context import CostContextBuilder
from model.diffusion.residual_target import ResidualTargetBuilder
from model.diffusion.diffusion_encoder import ResidualDiffusionEncoder
from model.diffusion.residual_denoiser import ResidualUNetDenoiser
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


# ═══════════════════════════════════════════════════════
# Test 1: masked_mse_loss -- basic
# ═══════════════════════════════════════════════════════

def test_masked_mse_loss_basic():
    print("\n--- Test 1: masked_mse_loss basic ---")
    B, Hf, Wf = 2, 64, 128
    pred = torch.randn(B, 1, Hf, Wf)
    target = torch.randn(B, 1, Hf, Wf)
    mask = torch.ones(B, Hf, Wf, dtype=torch.bool)

    loss = masked_mse_loss(pred, target, mask)
    check(loss.dim() == 0, f"scalar (dim={loss.dim()})")
    check(loss.item() > 0, f"loss > 0 (got {loss.item():.4f})")
    check(torch.isfinite(loss).item(), "loss finite")


# ═══════════════════════════════════════════════════════
# Test 2: masked_mse_loss -- full mask equals plain MSE
# ═══════════════════════════════════════════════════════

def test_masked_mse_loss_equals_plain():
    print("\n--- Test 2: masked_mse_loss equals plain MSE ---")
    B, Hf, Wf = 2, 64, 128
    pred = torch.randn(B, 1, Hf, Wf)
    target = torch.randn(B, 1, Hf, Wf)
    mask = torch.ones(B, Hf, Wf, dtype=torch.bool)

    loss_masked = masked_mse_loss(pred, target, mask)
    loss_plain = masked_mse_loss(pred, target)
    diff = abs(loss_masked.item() - loss_plain.item())
    check(diff < 1e-6, f"masked ~= plain (diff={diff:.2e})")


# ═══════════════════════════════════════════════════════
# Test 3: masked_mse_loss -- all-False mask -> 0
# ═══════════════════════════════════════════════════════

def test_masked_mse_loss_all_false():
    print("\n--- Test 3: masked_mse_loss all-False mask -> 0 ---")
    B, Hf, Wf = 2, 64, 128
    pred = torch.randn(B, 1, Hf, Wf)
    target = torch.randn(B, 1, Hf, Wf)
    zero_mask = torch.zeros(B, Hf, Wf, dtype=torch.bool)

    loss = masked_mse_loss(pred, target, zero_mask)
    check(loss.item() == 0.0, f"all-False -> 0.0 (got {loss.item():.6f})")
    check(torch.isfinite(loss).item(), "loss finite")


# ═══════════════════════════════════════════════════════
# Test 4: masked_mse_loss -- partial mask
# ═══════════════════════════════════════════════════════

def test_masked_mse_loss_partial():
    print("\n--- Test 4: masked_mse_loss partial mask ---")
    B, Hf, Wf = 2, 64, 128
    pred = torch.randn(B, 1, Hf, Wf)
    target = torch.randn(B, 1, Hf, Wf)
    partial = torch.zeros(B, Hf, Wf, dtype=torch.bool)
    partial[:, :, :Wf // 2] = True

    loss = masked_mse_loss(pred, target, partial)
    check(loss.dim() == 0, "scalar")
    check(loss.item() > 0, f"loss > 0 (got {loss.item():.4f})")
    check(torch.isfinite(loss).item(), "finite")


# ═══════════════════════════════════════════════════════
# Test 5: masked_mse_loss -- 4-D mask
# ═══════════════════════════════════════════════════════

def test_masked_mse_loss_4d_mask():
    print("\n--- Test 5: masked_mse_loss 4-D mask ---")
    B, Hf, Wf = 2, 64, 128
    pred = torch.randn(B, 1, Hf, Wf)
    target = torch.randn(B, 1, Hf, Wf)
    mask_4d = torch.ones(B, 1, Hf, Wf, dtype=torch.bool)

    loss_4d = masked_mse_loss(pred, target, mask_4d)
    loss_plain = masked_mse_loss(pred, target)
    check(abs(loss_4d.item() - loss_plain.item()) < 1e-6,
          "4-D mask ~= plain MSE")


# ═══════════════════════════════════════════════════════
# Test 6: masked_mse_loss -- backward
# ═══════════════════════════════════════════════════════

def test_masked_mse_loss_backward():
    print("\n--- Test 6: masked_mse_loss backward ---")
    B, Hf, Wf = 2, 64, 128
    pred = torch.randn(B, 1, Hf, Wf, requires_grad=True)
    target = torch.randn(B, 1, Hf, Wf)
    mask = torch.ones(B, Hf, Wf, dtype=torch.bool)

    loss = masked_mse_loss(pred, target, mask)
    loss.backward()
    check(pred.grad is not None, "pred has grad")
    check(torch.isfinite(pred.grad).all(), "grad finite")


# ═══════════════════════════════════════════════════════
# Test 7: masked_mse_loss -- exact value
# ═══════════════════════════════════════════════════════

def test_masked_mse_loss_exact():
    print("\n--- Test 7: masked_mse_loss exact value ---")
    pred = torch.full((1, 1, 2, 2), 3.0)
    target = torch.full((1, 1, 2, 2), 1.0)
    mask = torch.ones(1, 2, 2, dtype=torch.bool)

    loss = masked_mse_loss(pred, target, mask)
    check(abs(loss.item() - 4.0) < 1e-6,
          f"(3-1)^2 = 4 (got {loss.item():.6f})")


# ═══════════════════════════════════════════════════════
# Test 8: decode_residual_prediction -- numerical
# ═══════════════════════════════════════════════════════

def test_decode_numerical():
    print("\n--- Test 8: decode_residual_prediction numerical ---")
    H, W, fs, Hf, Wf = 256, 512, 4, 64, 128
    R = 8.0

    x0_pred = torch.full((1, 1, Hf, Wf), 0.25)
    d0_low = torch.full((1, Hf, Wf), 8.0)

    result = decode_residual_prediction(
        x0_pred, d0_low, R, (H, W), fs, clamp_x0=False,
    )

    check(torch.allclose(result["residual_pred_low"],
                         torch.tensor(2.0), atol=1e-4),
          f"residual = 8*0.25 = 2 (got {result['residual_pred_low'][0,0,0]:.4f})")
    check(torch.allclose(result["d_final_low"],
                         torch.tensor(10.0), atol=1e-4),
          f"d_final_low = 8+2 = 10 (got {result['d_final_low'][0,0,0]:.4f})")
    check(torch.allclose(result["d_final"],
                         torch.tensor(40.0), atol=1e-2),
          f"d_final = 10*4 = 40 (got {result['d_final'][0,0,0]:.4f})")


# ═══════════════════════════════════════════════════════
# Test 9: decode_residual_prediction -- shapes
# ═══════════════════════════════════════════════════════

def test_decode_shapes():
    print("\n--- Test 9: decode_residual_prediction shapes ---")
    B, H, W, fs, Hf, Wf = 2, 256, 512, 4, 64, 128
    R = 8.0

    x0_pred = torch.randn(B, 1, Hf, Wf)
    d0_low = torch.rand(B, Hf, Wf) * 47

    result = decode_residual_prediction(x0_pred, d0_low, R, (H, W), fs)

    check(result["residual_pred_low"].shape == (B, Hf, Wf), "residual_pred_low")
    check(result["d_final_low"].shape == (B, Hf, Wf), "d_final_low")
    check(result["d_final"].shape == (B, H, W), "d_final")


# ═══════════════════════════════════════════════════════
# Test 10: decode -- d0_low 4-D input
# ═══════════════════════════════════════════════════════

def test_decode_d0_4d():
    print("\n--- Test 10: decode d0_low 4-D input ---")
    H, W, fs, Hf, Wf = 256, 512, 4, 64, 128
    R = 8.0

    x0_pred = torch.full((1, 1, Hf, Wf), 0.5)
    d0_4d = torch.full((1, 1, Hf, Wf), 10.0)

    result = decode_residual_prediction(x0_pred, d0_4d, R, (H, W), fs)
    # residual = 4, d_final_low = 14, d_final = 56
    check(torch.allclose(result["d_final_low"], torch.tensor(14.0), atol=1e-4),
          f"4-D d0: d_final_low=14 (got {result['d_final_low'][0,0,0]:.4f})")
    check(torch.allclose(result["d_final"], torch.tensor(56.0), atol=1e-2),
          f"4-D d0: d_final=56 (got {result['d_final'][0,0,0]:.4f})")


# ═══════════════════════════════════════════════════════
# Test 11: decode -- clamp_x0
# ═══════════════════════════════════════════════════════

def test_decode_clamp():
    print("\n--- Test 11: decode clamp_x0=True ---")
    H, W, fs, Hf, Wf = 256, 512, 4, 64, 128
    R = 8.0

    x0_big = torch.full((1, 1, Hf, Wf), 5.0)
    d0 = torch.full((1, Hf, Wf), 8.0)

    r_clamp = decode_residual_prediction(x0_big, d0, R, (H, W), fs,
                                          clamp_x0=True)
    r_noclamp = decode_residual_prediction(x0_big, d0, R, (H, W), fs,
                                            clamp_x0=False)

    check(torch.allclose(r_clamp["residual_pred_low"],
                         torch.tensor(8.0), atol=1e-4),
          "clamp: x0=5->1, residual=8")
    check(torch.allclose(r_noclamp["residual_pred_low"],
                         torch.tensor(40.0), atol=1e-4),
          "no-clamp: x0=5, residual=40")


# ═══════════════════════════════════════════════════════
# Test 12: decode -- gradient
# ═══════════════════════════════════════════════════════

def test_decode_gradient():
    print("\n--- Test 12: decode gradient ---")
    H, W, fs, Hf, Wf = 256, 512, 4, 64, 128
    R = 8.0

    x0 = torch.randn(1, 1, Hf, Wf, requires_grad=True)
    d0 = torch.full((1, Hf, Wf), 8.0)

    result = decode_residual_prediction(x0, d0, R, (H, W), fs,
                                         clamp_x0=False)
    loss = result["d_final_low"].mean()
    loss.backward()

    check(x0.grad is not None, "x0_pred has grad")
    expected_grad_mean = R / (Hf * Wf)
    actual = x0.grad.mean().item()
    check(abs(actual - expected_grad_mean) < 1e-6,
          f"grad mean = {expected_grad_mean:.6f} (got {actual:.6f})")


# ═══════════════════════════════════════════════════════
# Test 13: ResidualDiffusionRefiner -- dummy forward shapes
# ═══════════════════════════════════════════════════════

def _build_mini_refiner():
    """Build a small refiner for testing (fast init, low mem)."""
    ctx = CostContextBuilder(
        feature_channels=64, feature_context_channels=16,
        norm_type="gn",
    )
    target = ResidualTargetBuilder(feature_scale=4, residual_clip_range=8.0)
    enc = ResidualDiffusionEncoder(num_timesteps=100, beta_schedule="cosine")
    denoiser = ResidualUNetDenoiser(
        context_channels=23, base_channels=32,
        channel_mults=(1, 2, 4),
        num_res_blocks=1, attention_levels=(2,),
    )
    return ResidualDiffusionRefiner(
        context_builder=ctx, target_builder=target,
        diffusion_encoder=enc, denoiser=denoiser,
        residual_clip_range=8.0, feature_scale=4, max_disp=192,
        clamp_x0_pred=True, debug=False,
    )


def _dummy_baseline_outputs(B=2):
    H, W, fs = 256, 512, 4
    Hf, Wf, D = H // fs, W // fs, 48
    return {
        "disp_pred":   torch.rand(B, H, W) * 30,
        "disp_low":    torch.rand(B, Hf, Wf) * (D - 1),
        "prob":        torch.softmax(torch.randn(B, D, Hf, Wf), dim=1),
        "cost":        torch.randn(B, D, Hf, Wf),
        "F_L":         torch.randn(B, 64, Hf, Wf),
        "F_R":         torch.randn(B, 64, Hf, Wf),
        "gwc_volume":  torch.randn(B, 8, D, Hf, Wf),
    }


def _dummy_batch(B=2):
    H, W = 256, 512
    return {
        "disp_filtered_rect":   torch.rand(B, H, W) * 30,
        "valid_filtered_mask":  torch.ones(B, H, W, dtype=torch.bool),
        "disp_single_rect":     torch.rand(B, H, W) * 30,
        "valid_single_mask":    torch.ones(B, H, W, dtype=torch.bool),
        "sample_id":            [f"test_{i}" for i in range(B)],
    }


def test_refiner_forward_shapes():
    print("\n--- Test 13: ResidualDiffusionRefiner forward shapes ---")
    B = 2
    refiner = _build_mini_refiner()
    baseline_out = _dummy_baseline_outputs(B)
    batch = _dummy_batch(B)

    refiner.eval()
    with torch.no_grad():
        out = refiner.forward_train(baseline_out, batch)

    H, W, fs = 256, 512, 4
    Hf, Wf = H // fs, W // fs

    expected = [
        ("context",            (B, 23, Hf, Wf)),
        ("x0",                 (B, 1, Hf, Wf)),
        ("x_t",                (B, 1, Hf, Wf)),
        ("noise",              (B, 1, Hf, Wf)),
        ("eps_pred",           (B, 1, Hf, Wf)),
        ("x0_pred",            (B, 1, Hf, Wf)),
        ("residual_pred_low",  (B, Hf, Wf)),
        ("d_final_low",        (B, Hf, Wf)),
        ("d_final",            (B, H, W)),
        ("valid_low",          (B, Hf, Wf)),
        ("d0_low",             (B, Hf, Wf)),
        ("d0",                 (B, H, W)),
    ]
    for key, exp in expected:
        check(out[key].shape == exp,
              f"{key}: {exp} (got {tuple(out[key].shape)})")

    check(out["timesteps"].shape == (B,),
          f"timesteps: ({B},) (got {tuple(out['timesteps'].shape)})")
    check(out["loss_diff"].dim() == 0, "loss_diff is scalar")
    check(out["loss_diff"].item() > 0, "loss_diff > 0")


# ═══════════════════════════════════════════════════════
# Test 14: ResidualDiffusionRefiner -- all finite
# ═══════════════════════════════════════════════════════

def test_refiner_all_finite():
    print("\n--- Test 14: ResidualDiffusionRefiner all finite ---")
    refiner = _build_mini_refiner()
    baseline_out = _dummy_baseline_outputs()
    batch = _dummy_batch()

    refiner.eval()
    with torch.no_grad():
        out = refiner.forward_train(baseline_out, batch)

    for key, t in out.items():
        if isinstance(t, torch.Tensor) and t.numel() > 0:
            check(torch.isfinite(t).all(), f"{key} finite")


# ═══════════════════════════════════════════════════════
# Test 15: ResidualDiffusionRefiner -- backward
# ═══════════════════════════════════════════════════════

def test_refiner_backward():
    print("\n--- Test 15: ResidualDiffusionRefiner backward ---")
    refiner = _build_mini_refiner()
    baseline_out = _dummy_baseline_outputs()
    batch = _dummy_batch()

    refiner.train()
    out = refiner.forward_train(baseline_out, batch)
    loss = out["loss_diff"] + out["d_final_low"].mean()
    refiner.zero_grad()
    loss.backward()

    denoiser_grad = all(
        p.grad is not None for p in refiner.denoiser.parameters()
    )
    check(denoiser_grad, "all denoiser params have grad")

    ctx_grad = all(
        p.grad is not None for p in refiner.context_builder.parameters()
    )
    check(ctx_grad, "all context_builder params have grad")

    grad_finite = all(
        p.grad is None or torch.isfinite(p.grad).all()
        for p in refiner.parameters()
    )
    check(grad_finite, "all gradients finite")


# ═══════════════════════════════════════════════════════
# Test 16: ResidualDiffusionRefiner -- B=1
# ═══════════════════════════════════════════════════════

def test_refiner_batch_size_1():
    print("\n--- Test 16: ResidualDiffusionRefiner B=1 ---")
    refiner = _build_mini_refiner()
    baseline_out = _dummy_baseline_outputs(B=1)
    batch = _dummy_batch(B=1)

    refiner.eval()
    with torch.no_grad():
        out = refiner.forward_train(baseline_out, batch)

    check(out["eps_pred"].shape[0] == 1, "eps_pred batch = 1")
    check(out["d_final"].shape[0] == 1, "d_final batch = 1")
    check(torch.isfinite(out["loss_diff"]).item(), "loss_diff finite")


# ═══════════════════════════════════════════════════════
# Test 17: ResidualDiffusionRefiner -- partial valid mask
# ═══════════════════════════════════════════════════════

def test_refiner_partial_mask():
    print("\n--- Test 17: ResidualDiffusionRefiner partial valid mask ---")
    B = 2
    refiner = _build_mini_refiner()
    baseline_out = _dummy_baseline_outputs(B)
    batch = _dummy_batch(B)

    H, W = 256, 512
    partial = torch.zeros(B, H, W, dtype=torch.bool)
    partial[:, :, :W // 2] = True
    batch["valid_filtered_mask"] = partial
    batch["valid_single_mask"] = partial

    refiner.eval()
    with torch.no_grad():
        out = refiner.forward_train(baseline_out, batch)

    check(torch.isfinite(out["loss_diff"]).item(), "loss_diff finite")
    check(out["loss_diff"].item() >= 0, "loss_diff >= 0")


# ═══════════════════════════════════════════════════════
# Test 18: ResidualDiffusionRefiner -- deterministic
# ═══════════════════════════════════════════════════════

def test_refiner_deterministic():
    print("\n--- Test 18: ResidualDiffusionRefiner deterministic ---")
    refiner = _build_mini_refiner()
    baseline_out = _dummy_baseline_outputs()
    batch = _dummy_batch()

    torch.manual_seed(42)
    refiner.eval()
    with torch.no_grad():
        out_a = refiner.forward_train(baseline_out, batch)

    torch.manual_seed(42)
    with torch.no_grad():
        out_b = refiner.forward_train(baseline_out, batch)

    same = torch.allclose(out_a["loss_diff"], out_b["loss_diff"])
    check(same, f"same seed -> same loss_diff "
          f"({out_a['loss_diff']:.6f} vs {out_b['loss_diff']:.6f})")


# ═══════════════════════════════════════════════════════
# Test 19: ResidualDiffusionRefiner -- debug mode
# ═══════════════════════════════════════════════════════

def test_refiner_debug_mode():
    print("\n--- Test 19: ResidualDiffusionRefiner debug mode ---")
    ctx = CostContextBuilder(norm_type="gn")
    target = ResidualTargetBuilder(feature_scale=4, residual_clip_range=8.0)
    enc = ResidualDiffusionEncoder(num_timesteps=50, beta_schedule="cosine")
    denoiser = ResidualUNetDenoiser(
        context_channels=23, base_channels=32,
        channel_mults=(1, 2, 4),
        num_res_blocks=1, attention_levels=(2,),
    )
    refiner = ResidualDiffusionRefiner(
        context_builder=ctx, target_builder=target,
        diffusion_encoder=enc, denoiser=denoiser,
        residual_clip_range=8.0, feature_scale=4, max_disp=192,
        debug=True,
    )

    baseline_out = _dummy_baseline_outputs()
    batch = _dummy_batch()

    refiner.eval()
    with torch.no_grad():
        out = refiner.forward_train(baseline_out, batch)

    B = 2
    Hf, Wf = 64, 128
    check(out["eps_pred"].shape == (B, 1, Hf, Wf), "debug: eps_pred shape")
    check(torch.isfinite(out["loss_diff"]).item(), "debug: loss_diff finite")


# ═══════════════════════════════════════════════════════
# Test 20: ResidualDiffusionRefiner -- clamp_x0_pred=False
# ═══════════════════════════════════════════════════════

def test_refiner_no_clamp():
    print("\n--- Test 20: ResidualDiffusionRefiner clamp_x0_pred=False ---")
    ctx = CostContextBuilder(norm_type="gn")
    target = ResidualTargetBuilder(feature_scale=4, residual_clip_range=8.0)
    enc = ResidualDiffusionEncoder(num_timesteps=100, beta_schedule="cosine")
    denoiser = ResidualUNetDenoiser(
        context_channels=23, base_channels=32,
        channel_mults=(1, 2, 4),
        num_res_blocks=1, attention_levels=(2,),
    )
    refiner = ResidualDiffusionRefiner(
        context_builder=ctx, target_builder=target,
        diffusion_encoder=enc, denoiser=denoiser,
        residual_clip_range=8.0, feature_scale=4, max_disp=192,
        clamp_x0_pred=False,
    )

    baseline_out = _dummy_baseline_outputs()
    batch = _dummy_batch()

    refiner.eval()
    with torch.no_grad():
        out = refiner.forward_train(baseline_out, batch)

    check(out["x0_pred"].shape == (2, 1, 64, 128), "x0_pred shape")
    check(torch.isfinite(out["x0_pred"]).all(), "x0_pred finite")


# ═══════════════════════════════════════════════════════
# Test 21: build_residual_diffusion_refiner from config
# ═══════════════════════════════════════════════════════

def test_build_from_config():
    print("\n--- Test 21: build_residual_diffusion_refiner from config ---")
    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)

    refiner = build_residual_diffusion_refiner(cfg)

    check(isinstance(refiner, ResidualDiffusionRefiner),
          f"returns ResidualDiffusionRefiner (got {type(refiner).__name__})")

    n_p = sum(p.numel() for p in refiner.parameters())
    check(n_p > 0, f"has trainable params ({n_p:,})")

    # Forward with dummy data
    baseline_out = _dummy_baseline_outputs(B=1)
    batch = _dummy_batch(B=1)

    refiner.eval()
    with torch.no_grad():
        out = refiner.forward_train(baseline_out, batch)

    H, W = 256, 512
    check(out["d_final"].shape == (1, H, W),
          f"d_final: (1,{H},{W}) (got {tuple(out['d_final'].shape)})")
    check(out["d_final_low"].shape == (1, 64, 128),
          f"d_final_low: (1,64,128) (got {tuple(out['d_final_low'].shape)})")
    check(out["eps_pred"].shape == (1, 1, 64, 128), "eps_pred shape")
    check(torch.isfinite(out["loss_diff"]).item(), "loss_diff finite")

    # Config params match
    check(refiner.residual_clip_range == cfg.refiner.residual_clip_range,
          f"R: {refiner.residual_clip_range}")
    check(refiner.feature_scale == cfg.refiner.feature_scale,
          f"fs: {refiner.feature_scale}")
    check(refiner.max_disp == cfg.refiner.max_disp,
          f"max_disp: {refiner.max_disp}")


# ═══════════════════════════════════════════════════════
# Test 22: config-build backward
# ═══════════════════════════════════════════════════════

def test_config_build_backward():
    print("\n--- Test 22: config-build backward ---")
    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)

    refiner = build_residual_diffusion_refiner(cfg)
    baseline_out = _dummy_baseline_outputs(B=1)
    batch = _dummy_batch(B=1)

    refiner.train()
    out = refiner.forward_train(baseline_out, batch)
    loss = out["loss_diff"]
    refiner.zero_grad()
    loss.backward()

    denoiser_grad = all(
        p.grad is not None for p in refiner.denoiser.parameters()
    )
    check(denoiser_grad, "config-built: denoiser params have grad")


# ═══════════════════════════════════════════════════════
# Runner
# ═══════════════════════════════════════════════════════

def main():
    print("=" * 55)
    print("ResidualDiffusionRefiner & utilities -- Unit Tests")
    print("=" * 55)

    test_masked_mse_loss_basic()
    test_masked_mse_loss_equals_plain()
    test_masked_mse_loss_all_false()
    test_masked_mse_loss_partial()
    test_masked_mse_loss_4d_mask()
    test_masked_mse_loss_backward()
    test_masked_mse_loss_exact()

    test_decode_numerical()
    test_decode_shapes()
    test_decode_d0_4d()
    test_decode_clamp()
    test_decode_gradient()

    test_refiner_forward_shapes()
    test_refiner_all_finite()
    test_refiner_backward()
    test_refiner_batch_size_1()
    test_refiner_partial_mask()
    test_refiner_deterministic()
    test_refiner_debug_mode()
    test_refiner_no_clamp()

    test_build_from_config()
    test_config_build_backward()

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
