"""Unit tests for ResidualDiffusionEncoder.

Run from project root:
    python tests/test_diffusion_encoder.py
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch

from model.diffusion.diffusion_encoder import (
    ResidualDiffusionEncoder,
    linear_beta_schedule,
    cosine_beta_schedule,
    extract_by_timestep,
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
# Test 1: linear_beta_schedule
# ═══════════════════════════════════════════════════════

def test_linear_schedule():
    print("\n--- Test 1: linear_beta_schedule ---")
    T = 100
    betas = linear_beta_schedule(T, beta_start=1e-4, beta_end=0.02)
    check(betas.shape == (T,), f"shape ({T},) (got {tuple(betas.shape)})")
    check(betas.dtype == torch.float32, "dtype float32")
    check((betas > 0).all().item() and (betas < 1).all().item(),
          f"all in (0,1) [{betas.min():.6f}, {betas.max():.6f}]")
    check(betas[0].item() < betas[-1].item(),
          "beta[0] < beta[-1] (strictly increasing)")


# ═══════════════════════════════════════════════════════
# Test 2: cosine_beta_schedule
# ═══════════════════════════════════════════════════════

def test_cosine_schedule():
    print("\n--- Test 2: cosine_beta_schedule ---")
    T = 200
    betas = cosine_beta_schedule(T)
    check(betas.shape == (T,), f"shape ({T},) (got {tuple(betas.shape)})")
    check((betas > 0).all().item() and (betas < 1).all().item(),
          f"all in (0,1) [{betas.min():.6f}, {betas.max():.6f}]")


# ═══════════════════════════════════════════════════════
# Test 3: alpha_bar monotonic
# ═══════════════════════════════════════════════════════

def test_alpha_bar_monotonic():
    print("\n--- Test 3: alpha_bar monotonically decreasing ---")
    for sched in ["linear", "cosine"]:
        enc = ResidualDiffusionEncoder(num_timesteps=500,
                                       beta_schedule=sched)
        ab = enc.alpha_bars
        diffs = ab[1:] - ab[:-1]
        check((diffs <= 0).all().item(),
              f"{sched}: monotonically decreasing "
              f"(max diff={diffs.max():.6f})")


# ═══════════════════════════════════════════════════════
# Test 4: extract_by_timestep
# ═══════════════════════════════════════════════════════

def test_extract_by_timestep():
    print("\n--- Test 4: extract_by_timestep ---")
    enc = ResidualDiffusionEncoder(num_timesteps=500)
    T = enc.num_timesteps
    B = 3
    ts = torch.tensor([0, T // 2, T - 1], dtype=torch.long)

    coeff = extract_by_timestep(enc.sqrt_alpha_bars, ts)
    check(coeff.shape == (B, 1, 1, 1),
          f"shape ({B},1,1,1) (got {tuple(coeff.shape)})")

    # Verify correct indexing
    c0 = coeff[0, 0, 0, 0].item()
    expected0 = enc.sqrt_alpha_bars[0].item()
    check(abs(c0 - expected0) < 1e-8,
          f"t=0: coeff matches (got {c0:.6f}, expected {expected0:.6f})")

    # Broadcast multiply
    x0 = torch.randn(B, 1, 64, 128)
    result = coeff * x0
    check(result.shape == (B, 1, 64, 128),
          f"broadcast: ({B},1,64,128) (got {tuple(result.shape)})")
    check(torch.isfinite(result).all(), "broadcast result finite")


# ═══════════════════════════════════════════════════════
# Test 5: q_sample shape
# ═══════════════════════════════════════════════════════

def test_q_sample_shape():
    print("\n--- Test 5: q_sample shape ---")
    enc = ResidualDiffusionEncoder(num_timesteps=1000)
    B, Hf, Wf = 2, 64, 128
    x0 = torch.randn(B, 1, Hf, Wf)
    t = torch.randint(0, 1000, (B,))
    x_t, noise = enc.q_sample(x0, t)

    check(x_t.shape == (B, 1, Hf, Wf),
          f"x_t ({B},1,{Hf},{Wf}) (got {tuple(x_t.shape)})")
    check(noise.shape == (B, 1, Hf, Wf),
          f"noise ({B},1,{Hf},{Wf})")
    check(torch.isfinite(x_t).all(), "x_t finite")
    check(torch.isfinite(noise).all(), "noise finite")


# ═══════════════════════════════════════════════════════
# Test 6: q_sample t=0
# ═══════════════════════════════════════════════════════

def test_q_sample_t0():
    print("\n--- Test 6: q_sample t=0 → x_t ≈ x0 ---")
    enc = ResidualDiffusionEncoder(num_timesteps=1000)
    x0 = torch.ones(1, 1, 8, 8) * 2.0
    zero_noise = torch.zeros(1, 1, 8, 8)
    t0 = torch.tensor([0], dtype=torch.long)
    x_t, _ = enc.q_sample(x0, t0, noise=zero_noise)
    diff = (x_t - x0).abs().max().item()
    check(diff < 0.01,
          f"t=0: x_t ≈ x0 (max|diff|={diff:.6f})")


# ═══════════════════════════════════════════════════════
# Test 7: q_sample high t
# ═══════════════════════════════════════════════════════

def test_q_sample_high_t():
    print("\n--- Test 7: q_sample t=T-1 → dominated by noise ---")
    enc = ResidualDiffusionEncoder(num_timesteps=1000)
    T = enc.num_timesteps
    x0 = torch.ones(1, 1, 16, 16) * 3.0
    t_big = torch.tensor([T - 1], dtype=torch.long)
    x_t, _ = enc.q_sample(x0, t_big)
    diff = (x_t - x0).abs().mean().item()
    check(diff > 0.5,
          f"t=T-1: x_t far from x0 (mean|diff|={diff:.4f})")


# ═══════════════════════════════════════════════════════
# Test 8: sample_timesteps
# ═══════════════════════════════════════════════════════

def test_sample_timesteps():
    print("\n--- Test 8: sample_timesteps ---")
    enc = ResidualDiffusionEncoder(num_timesteps=500)
    ts = enc.sample_timesteps(128)
    check(ts.shape == (128,), f"shape (128,) (got {tuple(ts.shape)})")
    check(ts.dtype == torch.int64, "dtype long")
    check((ts >= 0).all().item() and (ts < 500).all().item(),
          f"all in [0,499] (got [{ts.min().item()}, {ts.max().item()}])")


# ═══════════════════════════════════════════════════════
# Test 9: prepare_training_noisy_residual
# ═══════════════════════════════════════════════════════

def test_sample_timesteps_respects_max_timestep():
    print("\n--- Test 8b: sample_timesteps max_timestep ---")
    enc = ResidualDiffusionEncoder(num_timesteps=1000)
    ts = enc.sample_timesteps(512, max_timestep=749)

    check(ts.shape == (512,), f"shape (512,) (got {tuple(ts.shape)})")
    check((ts >= 0).all().item(), "all timesteps >= 0")
    check((ts <= 749).all().item(),
          f"all timesteps <= 749 (got max={ts.max().item()})")


def test_prepare_training():
    print("\n--- Test 9: prepare_training_noisy_residual ---")
    enc = ResidualDiffusionEncoder(num_timesteps=500)
    B, Hf, Wf = 2, 64, 128
    x0 = torch.randn(B, 1, Hf, Wf)
    mask = torch.ones(B, Hf, Wf, dtype=torch.bool)

    out = enc.prepare_training_noisy_residual(x0, mask)
    for key in ["x_t", "noise", "timesteps", "valid_mask_low"]:
        check(key in out, f"'{key}' in output dict")

    check(out["x_t"].shape == (B, 1, Hf, Wf), "x_t shape")
    check(out["noise"].shape == (B, 1, Hf, Wf), "noise shape")
    check(out["timesteps"].shape == (B,), "timesteps shape")
    check(out["valid_mask_low"].shape == (B, 1, Hf, Wf),
          "mask unsqueezed to 4D")

    # No mask
    out2 = enc.prepare_training_noisy_residual(x0)
    check(out2["valid_mask_low"] is None, "no mask → valid_mask_low=None")


# ═══════════════════════════════════════════════════════
# Test 10: predict_x0_from_epsilon reconstruction
# ═══════════════════════════════════════════════════════

def test_predict_x0():
    print("\n--- Test 10: predict_x0_from_epsilon reconstruction ---")
    enc = ResidualDiffusionEncoder(num_timesteps=1000)
    B, Hf, Wf = 2, 16, 32
    x0 = torch.randn(B, 1, Hf, Wf)
    t = torch.randint(10, 500, (B,))
    noise = torch.randn_like(x0)
    x_t, _ = enc.q_sample(x0, t, noise=noise)

    # With true noise → should recover x0
    x0_pred = enc.predict_x0_from_epsilon(x_t, t, noise)
    diff = (x0_pred - x0).abs().max().item()
    check(diff < 1e-3,
          f"x0 recovery: max|diff|={diff:.6f} (should be ~0)")

    check(x0_pred.shape == (B, 1, Hf, Wf),
          f"x0_pred ({B},1,{Hf},{Wf}) (got {tuple(x0_pred.shape)})")


# ═══════════════════════════════════════════════════════
# Test 11: no trainable parameters
# ═══════════════════════════════════════════════════════

def test_prediction_type_sample_uses_x0_target():
    print("\n--- Test 10b: prediction_type=sample uses x0 target ---")
    enc = ResidualDiffusionEncoder(num_timesteps=1000,
                                   prediction_type="sample")
    x0 = torch.randn(2, 1, 8, 12).clamp(-1.0, 1.0)
    noise = torch.randn_like(x0)
    timesteps = torch.tensor([50, 500], dtype=torch.long)
    x_t, _ = enc.q_sample(x0, timesteps, noise=noise)

    target = enc.training_target(x0, noise)
    x0_pred = enc.predict_x0_from_model_output(
        x_t, timesteps, target, clamp_output=False)
    eps = enc.predict_epsilon_from_x0(x_t, timesteps, x0_pred)

    check(torch.allclose(target, x0), "sample target is x0")
    check(torch.allclose(x0_pred, x0, atol=1e-6),
          "sample model output decodes to x0")
    check(torch.allclose(eps, noise, atol=1e-5),
          "epsilon recovered from x0 prediction")


def test_no_params():
    print("\n--- Test 11: no trainable parameters ---")
    enc = ResidualDiffusionEncoder()
    n = sum(p.numel() for p in enc.parameters())
    check(n == 0, f"0 learnable params (got {n})")
    # Buffers exist
    n_buf = sum(b.numel() for b in enc.buffers())
    check(n_buf > 0, f"buffers exist: {n_buf} elements")


def test_ddim_sampling_timesteps():
    enc = ResidualDiffusionEncoder(num_timesteps=100)
    timesteps = enc.make_sampling_timesteps(7)

    assert timesteps.dtype == torch.long
    assert timesteps[0].item() == 99
    assert timesteps[-1].item() == 0
    assert timesteps.numel() == 7
    assert torch.all(timesteps[:-1] > timesteps[1:])


def test_ddim_sampling_timesteps_respects_max_timestep():
    enc = ResidualDiffusionEncoder(num_timesteps=1000)
    timesteps = enc.make_sampling_timesteps(8, max_timestep=749)

    assert timesteps.dtype == torch.long
    assert timesteps[0].item() == 749
    assert timesteps[-1].item() == 0
    assert timesteps.numel() == 8
    assert torch.all(timesteps[:-1] > timesteps[1:])
    assert timesteps.max().item() <= 749


def test_ddim_final_step_recovers_x0_with_true_epsilon():
    enc = ResidualDiffusionEncoder(num_timesteps=100)
    x0 = torch.randn(2, 1, 8, 12).clamp(-1.0, 1.0)
    noise = torch.randn_like(x0)
    timesteps = torch.full((2,), 47, dtype=torch.long)
    x_t, _ = enc.q_sample(x0, timesteps, noise=noise)

    x_prev, x0_pred = enc.ddim_step(
        x_t,
        timesteps,
        previous_timestep=-1,
        eps_pred=noise,
        eta=0.0,
        clamp_x0=False,
    )

    assert torch.allclose(x0_pred, x0, atol=1e-5)
    assert torch.allclose(x_prev, x0, atol=1e-5)


# ═══════════════════════════════════════════════════════
# Test 12: finite check
# ═══════════════════════════════════════════════════════

def test_finite():
    print("\n--- Test 12: finite check — all outputs ---")
    enc = ResidualDiffusionEncoder(num_timesteps=500)
    B, Hf, Wf = 2, 32, 48
    x0 = torch.randn(B, 1, Hf, Wf)
    mask = torch.ones(B, Hf, Wf, dtype=torch.bool)
    t = enc.sample_timesteps(B)

    x_t, noise = enc.q_sample(x0, t)
    check(torch.isfinite(x_t).all(), "q_sample: x_t finite")
    check(torch.isfinite(noise).all(), "q_sample: noise finite")

    out = enc.prepare_training_noisy_residual(x0, mask)
    check(torch.isfinite(out["x_t"]).all(), "prepare: x_t finite")
    check(torch.isfinite(out["noise"]).all(), "prepare: noise finite")

    x0_pred = enc.predict_x0_from_epsilon(x_t, t, noise)
    check(torch.isfinite(x0_pred).all(), "predict_x0: finite")


# ═══════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════

def main():
    global _passed, _failed

    print("=" * 55)
    print("ResidualDiffusionEncoder — Unit Tests")
    print("=" * 55)

    tests = [
        test_linear_schedule,
        test_cosine_schedule,
        test_alpha_bar_monotonic,
        test_extract_by_timestep,
        test_q_sample_shape,
        test_q_sample_t0,
        test_q_sample_high_t,
        test_sample_timesteps,
        test_sample_timesteps_respects_max_timestep,
        test_prepare_training,
        test_predict_x0,
        test_prediction_type_sample_uses_x0_target,
        test_no_params,
        test_ddim_sampling_timesteps,
        test_ddim_sampling_timesteps_respects_max_timestep,
        test_ddim_final_step_recovers_x0_with_true_epsilon,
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
