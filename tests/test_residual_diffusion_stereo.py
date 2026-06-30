"""Unit tests for ResidualDiffusionStereo.

Run from project root:
    python tests/test_residual_diffusion_stereo.py
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import tempfile
import torch

from model.residual_diffusion_stereo import (
    ResidualDiffusionStereo,
    set_requires_grad,
    freeze_module,
    unfreeze_module,
    count_parameters,
    summarize_trainable_modules,
)
from model.build_model import (
    build_stereo_baseline,
    build_residual_diffusion_stereo,
)
from model.diffusion.cost_context import CostContextBuilder
from model.diffusion.residual_target import ResidualTargetBuilder
from model.diffusion.diffusion_encoder import ResidualDiffusionEncoder
from model.diffusion.residual_denoiser import ResidualUNetDenoiser
from model.diffusion.residual_diffusion_refiner import ResidualDiffusionRefiner
from utils.checkpoint import save_checkpoint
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


# ── Shared test fixtures ──────────────────────────────

def _build_refiner():
    return ResidualDiffusionRefiner(
        context_builder=CostContextBuilder(
            feature_channels=64, feature_context_channels=16,
            norm_type="gn",
        ),
        target_builder=ResidualTargetBuilder(
            feature_scale=4, residual_clip_range=8.0,
        ),
        diffusion_encoder=ResidualDiffusionEncoder(
            num_timesteps=100, beta_schedule="cosine",
        ),
        denoiser=ResidualUNetDenoiser(
            context_channels=23, base_channels=32,
            channel_mults=(1, 2, 4),
            num_res_blocks=1, attention_levels=(2,),
        ),
        residual_clip_range=8.0, feature_scale=4, max_disp=192,
        clamp_x0_pred=True,
    )


def _dummy_batch(B=2):
    H, W = 256, 512
    return {
        "left_rgb":            torch.rand(B, 3, H, W).clamp(0, 1),
        "right_nir":           torch.rand(B, 1, H, W).clamp(0, 1),
        "disp_filtered":       torch.rand(B, H, W) * 30,
        "valid_filtered":      torch.ones(B, H, W, dtype=torch.bool),
        "disp_single":         torch.rand(B, H, W) * 30,
        "valid_single":        torch.ones(B, H, W, dtype=torch.bool),
        "sample_id":           [f"test_{i}" for i in range(B)],
    }


# ═══════════════════════════════════════════════════════
# Test 1: build from config
# ═══════════════════════════════════════════════════════

def test_build_from_config():
    print("\n--- Test 1: build from config ---")
    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)

    model = build_residual_diffusion_stereo(cfg)
    check(type(model).__name__ == "ResidualDiffusionStereo",
          f"returns ResidualDiffusionStereo (got {type(model).__name__})")

    total, trainable = count_parameters(model)
    check(total > 3_000_000,
          f"total > 3M ({total:,})")
    # Default stage="diffusion_frozen" from config -> baseline frozen
    check(trainable > 0,
          f"has trainable params ({trainable:,})")


# ═══════════════════════════════════════════════════════
# Test 2: baseline mode forward
# ═══════════════════════════════════════════════════════

def test_baseline_mode_forward():
    print("\n--- Test 2: baseline mode forward ---")
    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)
    baseline = build_stereo_baseline(cfg)
    refiner = _build_refiner()

    model = ResidualDiffusionStereo(baseline, refiner, stage="baseline")
    model.eval()

    B, H, W, fs = 2, 256, 512, 4
    Hf, Wf = H // fs, W // fs
    batch = _dummy_batch(B)

    with torch.no_grad():
        out = model(batch)

    check(out["mode"] == "baseline",
          f"mode = 'baseline' (got '{out['mode']}')")
    check(out["d0"].shape == (B, H, W),
          f"d0: ({B},{H},{W}) (got {tuple(out['d0'].shape)})")
    check(out["d0_low"].shape == (B, Hf, Wf),
          f"d0_low: ({B},{Hf},{Wf})")
    check("loss_diff" not in out, "no loss_diff in baseline mode")
    check("d_final" not in out, "no d_final in baseline mode")
    check(torch.isfinite(out["d0"]).all(), "d0 finite")
    check(torch.isfinite(out["d0_low"]).all(), "d0_low finite")


# ═══════════════════════════════════════════════════════
# Test 3: diffusion_frozen mode forward
# ═══════════════════════════════════════════════════════

def test_diffusion_frozen_forward():
    print("\n--- Test 3: diffusion_frozen mode forward ---")
    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)
    baseline = build_stereo_baseline(cfg)
    refiner = _build_refiner()

    model = ResidualDiffusionStereo(baseline, refiner, stage="diffusion_frozen")
    model.eval()

    B, H, W = 2, 256, 512
    batch = _dummy_batch(B)

    with torch.no_grad():
        out = model(batch)

    check(out["mode"] == "diffusion_frozen",
          f"mode = 'diffusion_frozen' (got '{out['mode']}')")
    check(out["d0"].shape == (B, H, W), f"d0: ({B},{H},{W})")
    check(out["d_final"].shape == (B, H, W),
          f"d_final: ({B},{H},{W}) (got {tuple(out['d_final'].shape)})")
    check(out["d_final_low"].shape == (B, 64, 128), "d_final_low shape")
    check(out["loss_diff"].dim() == 0, "loss_diff is scalar")
    check(out["loss_diff"].item() > 0, f"loss_diff > 0 (got {out['loss_diff']:.4f})")
    check("refiner" in out, "refiner outputs present")
    check("baseline" in out, "baseline outputs present")


# ═══════════════════════════════════════════════════════
# Test 4: joint mode forward
# ═══════════════════════════════════════════════════════

def test_joint_forward():
    print("\n--- Test 4: joint mode forward ---")
    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)
    baseline = build_stereo_baseline(cfg)
    refiner = _build_refiner()

    model = ResidualDiffusionStereo(baseline, refiner, stage="joint")
    model.eval()

    B, H, W = 2, 256, 512
    batch = _dummy_batch(B)

    with torch.no_grad():
        out = model(batch)

    check(out["mode"] == "joint",
          f"mode = 'joint' (got '{out['mode']}')")
    check(out["d0"].shape == (B, H, W), f"d0: ({B},{H},{W})")
    check(out["d_final"].shape == (B, H, W), "d_final shape")
    check(out["loss_diff"].dim() == 0, "loss_diff is scalar")


# ═══════════════════════════════════════════════════════
# Test 5: baseline gradient isolation (freeze)
# ═══════════════════════════════════════════════════════

def test_diffusion_frozen_freeze():
    print("\n--- Test 5: diffusion_frozen freeze state ---")
    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)
    baseline = build_stereo_baseline(cfg)
    refiner = _build_refiner()

    model = ResidualDiffusionStereo(baseline, refiner, stage="diffusion_frozen")

    bs_frozen = all(not p.requires_grad for p in model.baseline.parameters())
    check(bs_frozen, "baseline all requires_grad=False")

    rf_trainable = all(p.requires_grad for p in model.refiner.parameters())
    check(rf_trainable, "refiner all requires_grad=True")


# ═══════════════════════════════════════════════════════
# Test 6: baseline trainable test
# ═══════════════════════════════════════════════════════

def test_baseline_trainable():
    print("\n--- Test 6: baseline stage trainable state ---")
    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)
    baseline = build_stereo_baseline(cfg)
    refiner = _build_refiner()

    model = ResidualDiffusionStereo(baseline, refiner, stage="baseline")

    bs_trainable = all(p.requires_grad for p in model.baseline.parameters())
    check(bs_trainable, "baseline all requires_grad=True")

    rf_frozen = all(not p.requires_grad for p in model.refiner.parameters())
    check(rf_frozen, "refiner all requires_grad=False")


# ═══════════════════════════════════════════════════════
# Test 7: joint trainable test
# ═══════════════════════════════════════════════════════

def test_joint_trainable():
    print("\n--- Test 7: joint stage trainable state ---")
    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)
    baseline = build_stereo_baseline(cfg)
    refiner = _build_refiner()

    model = ResidualDiffusionStereo(baseline, refiner, stage="joint")

    bs_trainable = all(p.requires_grad for p in model.baseline.parameters())
    check(bs_trainable, "baseline all requires_grad=True")

    rf_trainable = all(p.requires_grad for p in model.refiner.parameters())
    check(rf_trainable, "refiner all requires_grad=True")


# ═══════════════════════════════════════════════════════
# Test 8: sample/infer mode -> no-GT identity inference
# ═══════════════════════════════════════════════════════

def test_sample_mode_infer():
    print("\n--- Test 8: sample/infer mode -> no-GT identity inference ---")
    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)
    baseline = build_stereo_baseline(cfg)
    refiner = _build_refiner()

    model = ResidualDiffusionStereo(baseline, refiner, stage="sample")
    check(model.stage == "sample", "constructor accepts sample stage")
    check(all(not p.requires_grad for p in model.baseline.parameters()),
          "sample stage freezes baseline")
    check(all(not p.requires_grad for p in model.refiner.parameters()),
          "sample stage freezes refiner")

    batch = _dummy_batch()
    with torch.no_grad():
        out_sample = model(batch)
        out_infer = model(batch, mode="infer")

    for name, out in (("sample", out_sample), ("infer", out_infer)):
        check(out["mode"] == name, f"{name}: mode is set")
        check(out["infer_available"], f"{name}: infer_available=True")
        check(not out["used_gt_in_infer"], f"{name}: no GT used")
        check(out["sampling_steps"] == 0, f"{name}: zero sampling steps")
        check(out["sampling_mode"] == "identity_zero_residual",
              f"{name}: identity residual mode")
        check(torch.allclose(out["d_final"], out["d0"]),
              f"{name}: d_final equals d0 identity decode")


# ═══════════════════════════════════════════════════════
# Test 9: finite check
# ═══════════════════════════════════════════════════════

def test_all_finite():
    print("\n--- Test 9: all outputs finite ---")
    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)
    baseline = build_stereo_baseline(cfg)
    refiner = _build_refiner()
    batch = _dummy_batch()

    for stage_name in ("baseline", "diffusion_frozen", "joint"):
        model = ResidualDiffusionStereo(baseline, refiner, stage=stage_name)
        model.eval()
        with torch.no_grad():
            out = model(batch)
        for key, t in out.items():
            if isinstance(t, torch.Tensor) and t.numel() > 0:
                ok = torch.isfinite(t).all()
                check(ok, f"[{stage_name}] {key} finite")


# ═══════════════════════════════════════════════════════
# Test 10: backward — diffusion_frozen
# ═══════════════════════════════════════════════════════

def test_backward_diffusion_frozen():
    print("\n--- Test 10: backward in diffusion_frozen ---")
    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)
    baseline = build_stereo_baseline(cfg)
    refiner = _build_refiner()

    model = ResidualDiffusionStereo(baseline, refiner, stage="diffusion_frozen")
    model.train()
    batch = _dummy_batch()

    out = model(batch)
    loss = out["loss_diff"] + out["d_final"].mean()
    model.zero_grad()
    loss.backward()

    # Refiner must have grad
    ref_grad = all(
        p.grad is not None for p in model.refiner.denoiser.parameters()
    )
    check(ref_grad, "refiner denoiser params have grad")

    # Baseline must NOT have grad
    bs_grad = any(
        p.grad is not None for p in model.baseline.parameters()
    )
    check(not bs_grad, "baseline params have NO grad")

    # Gradients finite
    grad_finite = all(
        p.grad is None or torch.isfinite(p.grad).all()
        for p in model.refiner.parameters()
    )
    check(grad_finite, "refiner gradients finite")


# ═══════════════════════════════════════════════════════
# Test 11: backward — joint
# ═══════════════════════════════════════════════════════

def test_backward_joint():
    print("\n--- Test 11: backward in joint ---")
    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)
    baseline = build_stereo_baseline(cfg)
    refiner = _build_refiner()

    model = ResidualDiffusionStereo(baseline, refiner, stage="joint")
    model.train()
    batch = _dummy_batch()

    out = model(batch)
    loss = out["loss_diff"] + out["d_final"].mean()
    model.zero_grad()
    loss.backward()

    # Refiner must have grad
    ref_grad = all(
        p.grad is not None for p in model.refiner.denoiser.parameters()
    )
    check(ref_grad, "refiner denoiser params have grad")

    # Baseline must also have grad in joint mode
    bs_grad = any(
        p.grad is not None for p in model.baseline.parameters()
    )
    check(bs_grad, "baseline params have grad in joint mode")

    # Gradients finite
    grad_finite = all(
        p.grad is None or torch.isfinite(p.grad).all()
        for p in model.parameters()
        if hasattr(p, 'grad')
    )
    check(grad_finite, "all gradients finite")


# ═══════════════════════════════════════════════════════
# Test 12: get_trainable_parameter_groups
# ═══════════════════════════════════════════════════════

def test_parameter_groups():
    print("\n--- Test 12: get_trainable_parameter_groups ---")
    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)
    baseline = build_stereo_baseline(cfg)
    refiner = _build_refiner()

    model = ResidualDiffusionStereo(baseline, refiner, stage="baseline")

    # ── baseline stage ──
    model.set_stage("baseline")
    g1 = model.get_trainable_parameter_groups()
    n1 = [g["name"] for g in g1]
    check("baseline" in n1 and "refiner" not in n1,
          f"baseline stage: only 'baseline' group (got {n1})")
    check(len(g1) == 1, f"1 group (got {len(g1)})")

    bs_count = sum(p.numel() for p in g1[0]["params"])
    check(bs_count == count_parameters(model.baseline)[0],
          f"covers all baseline params ({bs_count:,})")

    # ── diffusion_frozen stage ──
    model.set_stage("diffusion_frozen")
    g2 = model.get_trainable_parameter_groups()
    n2 = [g["name"] for g in g2]
    check("refiner" in n2 and "baseline" not in n2,
          f"diffusion_frozen stage: only 'refiner' group (got {n2})")
    check(len(g2) == 1, f"1 group (got {len(g2)})")

    rf_count = sum(p.numel() for p in g2[0]["params"])
    check(rf_count == count_parameters(model.refiner)[0],
          f"covers all refiner params ({rf_count:,})")

    # ── joint stage ──
    model.set_stage("joint")
    g3 = model.get_trainable_parameter_groups()
    n3 = [g["name"] for g in g3]
    check("baseline" in n3 and "refiner" in n3,
          f"joint stage: both groups (got {n3})")
    check(len(g3) == 2, f"2 groups (got {len(g3)})")


# ═══════════════════════════════════════════════════════
# Test 13: set_stage toggles correctly
# ═══════════════════════════════════════════════════════

def test_set_stage_toggle():
    print("\n--- Test 13: set_stage toggles correctly ---")
    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)
    baseline = build_stereo_baseline(cfg)
    refiner = _build_refiner()

    model = ResidualDiffusionStereo(baseline, refiner, stage="baseline")

    # baseline -> diffusion_frozen
    model.set_stage("diffusion_frozen")
    check(model.stage == "diffusion_frozen", "stage changed to diffusion_frozen")
    check(all(not p.requires_grad for p in model.baseline.parameters()),
          "baseline frozen after switch")
    check(all(p.requires_grad for p in model.refiner.parameters()),
          "refiner trainable after switch")

    # diffusion_frozen -> joint
    model.set_stage("joint")
    check(model.stage == "joint", "stage changed to joint")
    check(all(p.requires_grad for p in model.baseline.parameters()),
          "baseline trainable after switch to joint")
    check(all(p.requires_grad for p in model.refiner.parameters()),
          "refiner trainable after switch to joint")

    # joint -> baseline
    model.set_stage("baseline")
    check(model.stage == "baseline", "stage changed back to baseline")
    check(all(p.requires_grad for p in model.baseline.parameters()),
          "baseline trainable after switch back")


# ═══════════════════════════════════════════════════════
# Test 14: load_baseline_weights
# ═══════════════════════════════════════════════════════

def test_load_baseline_weights():
    print("\n--- Test 14: load_baseline_weights ---")
    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)
    baseline = build_stereo_baseline(cfg)
    refiner = _build_refiner()

    model = ResidualDiffusionStereo(baseline, refiner, stage="baseline")

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "baseline_test.pt")
        save_checkpoint(
            ckpt_path, model.baseline,
            epoch=42, global_step=1000,
            metrics={"epe_filtered": 1.23, "epe_single": 4.56},
            checkpoint_type="baseline",
        )

        # Corrupt baseline
        for p in model.baseline.parameters():
            p.data.add_(torch.randn_like(p) * 50)

        # Load
        meta = model.load_baseline_weights(ckpt_path)
        check(meta["epoch"] == 42, f"epoch = 42 (got {meta['epoch']})")
        check(meta["global_step"] == 1000,
              f"global_step = 1000 (got {meta['global_step']})")
        check(meta["metrics"]["epe_filtered"] == 1.23,
              f"epe_filtered = 1.23 (got {meta['metrics']['epe_filtered']})")
        check(meta["checkpoint_type"] == "baseline",
              f"checkpoint_type = baseline (got {meta['checkpoint_type']})")


# ═══════════════════════════════════════════════════════
# Test 15: load_refiner_weights
# ═══════════════════════════════════════════════════════

def test_load_refiner_weights():
    print("\n--- Test 15: load_refiner_weights ---")
    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)
    baseline = build_stereo_baseline(cfg)
    refiner = _build_refiner()

    model = ResidualDiffusionStereo(baseline, refiner, stage="diffusion_frozen")

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "refiner_test.pt")
        denoiser_sd = {
            k: v.clone()
            for k, v in model.refiner.denoiser.state_dict().items()
        }
        torch.save({
            "checkpoint_type": "diffusion_refiner",
            "checkpoint_version": 2,
            "denoiser_state_dict": denoiser_sd,
            "epoch": 7, "global_step": 240,
            "metrics": {"loss_diff": 0.012, "d0_epe_filtered": 1.85},
        }, ckpt_path)

        # Corrupt
        for p in model.refiner.denoiser.parameters():
            p.data.add_(torch.randn_like(p) * 50)

        w_before = next(iter(model.refiner.denoiser.parameters())).clone()

        meta = model.load_refiner_weights(ckpt_path)
        check(meta["epoch"] == 7, f"epoch = 7 (got {meta['epoch']})")
        check(meta["checkpoint_type"] == "diffusion_refiner",
              f"checkpoint_type = diffusion_refiner (got {meta['checkpoint_type']})")

        w_after = next(iter(model.refiner.denoiser.parameters()))
        diff = (w_before - w_after).abs().max().item()
        check(diff > 10, f"weights restored (max diff from corrupt={diff:.1f})")


# ═══════════════════════════════════════════════════════
# Test 16: load_refiner from baseline ckpt -> error
# ═══════════════════════════════════════════════════════

def test_load_refiner_from_baseline_ckpt():
    print("\n--- Test 16: load_refiner from baseline ckpt -> error ---")
    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)
    baseline = build_stereo_baseline(cfg)
    refiner = _build_refiner()

    model = ResidualDiffusionStereo(baseline, refiner, stage="diffusion_frozen")

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "bsl_only.pt")
        torch.save({
            "checkpoint_type": "baseline",
            "model_state_dict": {},
            "epoch": 1, "global_step": 10,
        }, ckpt_path)

        try:
            model.load_refiner_weights(ckpt_path)
            check(False, "should raise ValueError")
        except ValueError as e:
            check("no refiner" in str(e).lower() or
                  "baseline" in str(e).lower(),
                  f"correct error: {str(e)[:60]}")


# ═══════════════════════════════════════════════════════
# Test 17: forward mode override
# ═══════════════════════════════════════════════════════

def test_forward_mode_override():
    print("\n--- Test 17: forward mode override ---")
    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)
    baseline = build_stereo_baseline(cfg)
    refiner = _build_refiner()

    model = ResidualDiffusionStereo(baseline, refiner, stage="baseline")
    model.eval()
    batch = _dummy_batch()

    # Override to diffusion_frozen
    with torch.no_grad():
        out = model(batch, mode="diffusion_frozen")
    check(out["mode"] == "diffusion_frozen",
          "override to diffusion_frozen works")
    check("d_final" in out, "d_final present after override")
    # self.stage should not have changed
    check(model.stage == "baseline",
          f"self.stage unchanged ({model.stage})")


# ═══════════════════════════════════════════════════════
# Test 18: B=1 works for all stages
# ═══════════════════════════════════════════════════════

def test_batch_size_1():
    print("\n--- Test 18: batch size B=1 for all stages ---")
    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)
    baseline = build_stereo_baseline(cfg)
    refiner = _build_refiner()
    batch = _dummy_batch(B=1)

    for stage in ("baseline", "diffusion_frozen", "joint"):
        model = ResidualDiffusionStereo(baseline, refiner, stage=stage)
        model.eval()
        with torch.no_grad():
            out = model(batch)
        check(out["d0"].shape[0] == 1,
              f"[{stage}] B=1: d0 batch dim = 1")
        if stage != "baseline":
            check(out["d_final"].shape[0] == 1,
                  f"[{stage}] B=1: d_final batch dim = 1")


# ═══════════════════════════════════════════════════════
# Runner
# ═══════════════════════════════════════════════════════

def main():
    print("=" * 55)
    print("ResidualDiffusionStereo — Unit Tests")
    print("=" * 55)

    test_build_from_config()
    test_baseline_mode_forward()
    test_diffusion_frozen_forward()
    test_joint_forward()
    test_diffusion_frozen_freeze()
    test_baseline_trainable()
    test_joint_trainable()
    test_sample_mode_error()
    test_all_finite()
    test_backward_diffusion_frozen()
    test_backward_joint()
    test_parameter_groups()
    test_set_stage_toggle()
    test_load_baseline_weights()
    test_load_refiner_weights()
    test_load_refiner_from_baseline_ckpt()
    test_forward_mode_override()
    test_batch_size_1()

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
