"""Diffusion noise prediction loss and residual decoding utilities.

    from model.diffusion.residual_diffusion_refiner import (
        masked_mse_loss,
        decode_residual_prediction,
    )

    loss = masked_mse_loss(eps_pred, noise, valid_low)
    result = decode_residual_prediction(x0_pred, d0_low, R, (H, W))
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch
import torch.nn as nn


def masked_mse_loss(pred, target, valid_mask=None, eps=1e-8):
    """Masked MSE loss for diffusion noise prediction.

    Args:
        pred:       [B, 1, Hf, Wf]  predicted noise (eps_pred).
        target:     [B, 1, Hf, Wf]  ground-truth noise.
        valid_mask: [B, Hf, Wf] or [B, 1, Hf, Wf], bool, optional.
                    Positions where loss is computed.
                    If None, all pixels are treated as valid.

    Returns:
        loss:  scalar tensor, MSE over valid pixels.
               Returns 0.0 if no valid pixels exist.
    """
    assert pred.dim() == 4, f"pred must be 4-D [B,1,H,W], got {pred.dim()}-D"
    assert target.dim() == 4, f"target must be 4-D [B,1,H,W], got {target.dim()}-D"
    assert pred.shape == target.shape, (
        f"Shape mismatch: pred {tuple(pred.shape)} vs target {tuple(target.shape)}"
    )
    assert pred.shape[1] == 1, (
        f"pred must have 1 channel, got {pred.shape[1]}"
    )

    squared_diff = (pred - target).pow(2)

    if valid_mask is not None:
        if valid_mask.dim() == 3:
            valid_mask = valid_mask.unsqueeze(1)      # [B, Hf, Wf] → [B, 1, Hf, Wf]
        elif valid_mask.dtype != torch.bool:
            valid_mask = valid_mask.bool()

        assert valid_mask.shape == pred.shape, (
            f"valid_mask shape {tuple(valid_mask.shape)} != pred shape "
            f"{tuple(pred.shape)}"
        )

        n_valid = valid_mask.sum()
        if n_valid == 0:
            return torch.tensor(0.0, device=pred.device, dtype=pred.dtype,
                               requires_grad=pred.requires_grad)

        loss = squared_diff.masked_select(valid_mask).mean()
    else:
        loss = squared_diff.mean()

    assert torch.isfinite(loss), "masked_mse_loss is not finite"

    return loss


def decode_residual_prediction(x0_pred, d0_low, residual_clip_range,
                               target_size, feature_scale=4, clamp_x0=True):
    """Convert a denoised x0 prediction into full-resolution refined disparity.

    Args:
        x0_pred:             [B, 1, Hf, Wf]  predicted normalized residual.
        d0_low:              [B, Hf, Wf] or [B, 1, Hf, Wf]
                             baseline disparity in feature pixels.
        residual_clip_range: float, R (feature px).
        target_size:         (H, W)  original image resolution.
        feature_scale:       int, down-sample factor (default 4).
        clamp_x0:            if True, clamp x0_pred to [-1, 1] before
                             decoding (training: False; inference: True).

    Returns:
        dict with keys:
            residual_pred_low:  [B, Hf, Wf]  feature-pixel residual.
            d_final_low:        [B, Hf, Wf]  refined disparity in feature px.
            d_final:            [B, H, W]    refined disparity in image px.
    """
    from model.disparity_regression import upsample_disparity

    assert x0_pred.dim() == 4, (
        f"x0_pred must be 4-D [B,1,Hf,Wf], got {x0_pred.dim()}-D"
    )
    assert x0_pred.shape[1] == 1, (
        f"x0_pred must have 1 channel, got {x0_pred.shape[1]}"
    )
    assert d0_low.dim() in (3, 4), (
        f"d0_low must be 3-D or 4-D, got {d0_low.dim()}-D"
    )
    assert residual_clip_range > 0, (
        f"residual_clip_range must be > 0, got {residual_clip_range}"
    )
    assert feature_scale > 0, (
        f"feature_scale must be > 0, got {feature_scale}"
    )

    B, _, Hf, Wf = x0_pred.shape
    R = residual_clip_range

    # ── 1. Clamp ─────────────────────────────────────────────
    if clamp_x0:
        x0 = torch.clamp(x0_pred, -1.0, 1.0)
    else:
        x0 = x0_pred

    # ── 2. Normalize d0_low to [B, Hf, Wf] ──────────────────
    if d0_low.dim() == 4:
        assert d0_low.shape[1] == 1, (
            f"d0_low 4-D must have 1 channel, got {d0_low.shape[1]}"
        )
        d0_low = d0_low.squeeze(1)

    assert d0_low.shape == (B, Hf, Wf), (
        f"d0_low shape mismatch: expected ({B},{Hf},{Wf}), "
        f"got {tuple(d0_low.shape)}"
    )

    # ── 3. Residual from x0 ──────────────────────────────────
    residual_pred_low = R * x0.squeeze(1)         # [B, Hf, Wf]

    # ── 4. Refined disparity (feature px) ────────────────────
    d_final_low = d0_low + residual_pred_low      # [B, Hf, Wf]

    # ── 5. Upsample to original resolution ───────────────────
    H, W = target_size
    d_final = upsample_disparity(d_final_low, target_size=(H, W),
                                 feature_scale=feature_scale)

    # ── Output validation ────────────────────────────────────
    for name, t in [("residual_pred_low", residual_pred_low),
                     ("d_final_low", d_final_low),
                     ("d_final", d_final)]:
        assert torch.isfinite(t).all(), f"{name} contains NaN or Inf"

    assert d_final.shape == (B, H, W), (
        f"d_final shape mismatch: expected ({B},{H},{W}), "
        f"got {tuple(d_final.shape)}"
    )

    return {
        "residual_pred_low":  residual_pred_low,
        "d_final_low":        d_final_low,
        "d_final":            d_final,
    }


# ============================================================
# ResidualDiffusionRefiner
# ============================================================

class ResidualDiffusionRefiner(nn.Module):
    """Training-time orchestrator for residual diffusion refinement.

    Wraps context builder, target builder, diffusion encoder, and denoiser
    into a single forward pass that produces L_diff and refined disparities.

    Args:
        context_builder:     CostContextBuilder.
        target_builder:      ResidualTargetBuilder.
        diffusion_encoder:   ResidualDiffusionEncoder.
        denoiser:            ResidualUNetDenoiser.
        residual_clip_range: float, R (feature px, default 8.0).
        feature_scale:       int, down-sample factor (default 4).
        max_disp:            int, original-scale max disparity (default 192).
        clamp_x0_pred:       bool, clamp x0_pred in predict_x0_from_epsilon
                             (default True; set False during training).
        debug:               print per-stage shapes and statistics.
    """

    def __init__(self, context_builder, target_builder, diffusion_encoder,
                 denoiser, residual_clip_range=8.0, feature_scale=4,
                 max_disp=192, clamp_x0_pred=True, sampling_steps=50,
                 sampling_eta=0.0, sampling_seed=42,
                 max_timestep=None, debug=False):
        super().__init__()
        self.context_builder = context_builder
        self.target_builder = target_builder
        self.diffusion_encoder = diffusion_encoder
        self.denoiser = denoiser
        self.residual_clip_range = residual_clip_range
        self.feature_scale = feature_scale
        self.max_disp = max_disp
        self.clamp_x0_pred = clamp_x0_pred
        self.sampling_steps = int(sampling_steps)
        self.sampling_eta = float(sampling_eta)
        self.sampling_seed = int(sampling_seed)
        self.max_timestep = self.diffusion_encoder._resolve_max_timestep(
            max_timestep)
        self.debug = debug

        if not 1 <= self.sampling_steps <= self.max_timestep + 1:
            raise ValueError(
                "sampling_steps must be between 1 and max_timestep + 1"
            )
        if self.sampling_eta < 0:
            raise ValueError("sampling_eta must be non-negative")

    def forward_train(self, baseline_outputs, batch):
        """Training forward pass: context → target → noise → denoise → decode.

        Args:
            baseline_outputs: dict from StereoBaseline.forward with keys:
                disp_pred, disp_low, prob, cost, F_L, F_R, gwc_volume.
            batch:            dict from DataLoader with keys:
                disp_filtered, valid_filtered,
                disp_single, valid_single, sample_id.
                (Also accepts disp_filtered_rect / valid_filtered_mask
                variants.)

        Returns:
            dict with keys:
                loss_diff, eps_pred, noise, x_t, timesteps,
                x0, x0_pred, context, valid_low,
                residual_pred_low, d_final_low, d_final,
                d0, d0_low, clip_ratio, abs_residual_mean.
        """
        # ── 0. Unpack ──────────────────────────────────────────
        d0_low = baseline_outputs["disp_low"]
        d0 = baseline_outputs["disp_pred"]
        prob = baseline_outputs["prob"]
        F_L = baseline_outputs["F_L"]

        if self.debug:
            print(f"\n[Refiner.forward_train]")
            self._pt("d0_low", d0_low)
            self._pt("d0", d0)

        # ── 1. Context ─────────────────────────────────────────
        context = self.context_builder(prob, d0_low, F_L)

        if self.debug:
            self._pt("context", context)

        # ── 2. Residual target ─────────────────────────────────
        # Support both dataloader keys (disp_filtered / valid_filtered) and
        # verbose keys (disp_filtered_rect / valid_filtered_mask).
        disp_gt = batch.get("disp_filtered",
                            batch.get("disp_filtered_rect"))
        valid_gt = batch.get("valid_filtered",
                             batch.get("valid_filtered_mask"))
        disp_single = batch.get("disp_single",
                                batch.get("disp_single_rect"))
        valid_single = batch.get("valid_single",
                                 batch.get("valid_single_mask"))

        residual_target = self.target_builder(
            disp_gt, valid_gt, d0_low, disp_single, valid_single,
        )

        x0 = residual_target["x0"]
        valid_low = residual_target["valid_low"]

        if self.debug:
            self._pt("x0", x0.squeeze(1))
            print(f"  valid_low_ratio:  {residual_target.get('valid_low_ratio', '?'):.4f}")
            print(f"  clip_ratio:       {residual_target['clip_ratio']:.4f}")

        # ── 3. Diffusion forward (x0 → x_t) ───────────────────
        diffusion_batch = self.diffusion_encoder.prepare_training_noisy_residual(
            x0, valid_low, max_timestep=self.max_timestep,
        )

        x_t = diffusion_batch["x_t"]
        noise = diffusion_batch["noise"]
        timesteps = diffusion_batch["timesteps"]
        valid_low_4d = diffusion_batch["valid_mask_low"]

        if self.debug:
            self._pt("x_t", x_t)
            self._pt("noise", noise)
            print(f"  timesteps:        [{timesteps.min().item()}, "
                  f"{timesteps.max().item()}]")

        # ── 4. Denoise ─────────────────────────────────────────
        model_pred = self.denoiser(x_t, timesteps, context, d0_low)

        if self.debug:
            self._pt("model_pred", model_pred)

        # ── 5. L_diff ──────────────────────────────────────────
        denoise_target = self.diffusion_encoder.training_target(x0, noise)
        loss_diff = masked_mse_loss(model_pred, denoise_target, valid_low_4d)

        # ── 6. x0_pred ─────────────────────────────────────────
        x0_pred = self.diffusion_encoder.predict_x0_from_model_output(
            x_t, timesteps, model_pred, clamp_output=self.clamp_x0_pred,
        )

        if self.debug:
            self._pt("x0_pred", x0_pred)

        # ── 7. Decode refined disparity ────────────────────────
        H, W = disp_gt.shape[-2:]
        refined = decode_residual_prediction(
            x0_pred, d0_low, self.residual_clip_range,
            target_size=(H, W), feature_scale=self.feature_scale,
            clamp_x0=False,  # x0_pred already clamped in step 6 if enabled
        )

        if self.debug:
            self._pt("residual_pred_low", refined["residual_pred_low"])
            self._pt("d_final_low", refined["d_final_low"])
            self._pt("d_final", refined["d_final"])

        # ── 8. Assemble output ─────────────────────────────────
        return {
            "context":            context,
            "x0":                 x0,
            "x_t":                x_t,
            "noise":              noise,
            "timesteps":          timesteps,
            "eps_pred":           model_pred,
            "model_pred":         model_pred,
            "denoise_target":     denoise_target,
            "loss_diff":          loss_diff,
            "x0_pred":            x0_pred,
            "residual_pred_low":  refined["residual_pred_low"],
            "d_final_low":        refined["d_final_low"],
            "d_final":            refined["d_final"],
            "valid_low":          valid_low,
            "clip_ratio":         residual_target["clip_ratio"],
            "abs_residual_mean":  residual_target["abs_residual_mean"],
            "d0":                 d0,
            "d0_low":             d0_low,
        }

    @torch.no_grad()
    def forward_infer(self, baseline_outputs):
        """Run deterministic no-GT DDIM residual refinement."""
        d0_low = baseline_outputs["disp_low"]
        d0 = baseline_outputs["disp_pred"]

        prob = baseline_outputs["prob"]
        F_L = baseline_outputs["F_L"]
        context = self.context_builder(prob, d0_low, F_L)

        if d0_low.dim() == 4:
            latent_shape = d0_low.shape
        else:
            latent_shape = (d0_low.shape[0], 1, *d0_low.shape[-2:])

        generator = torch.Generator(device=d0_low.device)
        generator.manual_seed(self.sampling_seed)
        initial_timestep = torch.full(
            (d0_low.shape[0],), self.max_timestep,
            device=d0_low.device, dtype=torch.long,
        )
        initial_noise = torch.randn(
            latent_shape,
            device=d0_low.device,
            dtype=d0_low.dtype,
            generator=generator,
        )
        x_t, _ = self.diffusion_encoder.q_sample(
            torch.zeros_like(initial_noise),
            initial_timestep,
            noise=initial_noise,
        )
        schedule = self.diffusion_encoder.make_sampling_timesteps(
            self.sampling_steps, device=d0_low.device,
            max_timestep=self.max_timestep,
        )

        x0_pred = None
        for index, timestep in enumerate(schedule):
            t_value = int(timestep.item())
            previous_timestep = (
                int(schedule[index + 1].item())
                if index + 1 < schedule.numel() else -1
            )
            timesteps = torch.full(
                (d0_low.shape[0],), t_value,
                device=d0_low.device, dtype=torch.long,
            )
            model_pred = self.denoiser(x_t, timesteps, context, d0_low)
            eps_pred = self.diffusion_encoder.predict_epsilon_from_model_output(
                x_t, timesteps, model_pred, clamp_x0=self.clamp_x0_pred,
            )
            step_noise = None
            if self.sampling_eta > 0:
                step_noise = torch.randn(
                    latent_shape,
                    device=d0_low.device,
                    dtype=d0_low.dtype,
                    generator=generator,
                )
            x_t, x0_pred = self.diffusion_encoder.ddim_step(
                x_t,
                timesteps,
                previous_timestep=previous_timestep,
                eps_pred=eps_pred,
                eta=self.sampling_eta,
                noise=step_noise,
                clamp_x0=self.clamp_x0_pred,
            )

        refined = decode_residual_prediction(
            x0_pred,
            d0_low,
            self.residual_clip_range,
            target_size=d0.shape[-2:],
            feature_scale=self.feature_scale,
            clamp_x0=False,
        )

        return {
            "context": context,
            "x0_pred": x0_pred,
            "residual_pred_low": refined["residual_pred_low"],
            "d_final_low": refined["d_final_low"],
            "d_final": refined["d_final"],
            "d0": d0,
            "d0_low": d0_low,
            "sampling_mode": "ddim",
            "sampling_steps": int(schedule.numel()),
            "sampling_eta": self.sampling_eta,
            "sampling_seed": self.sampling_seed,
            "max_timestep": self.max_timestep,
            "used_gt_in_infer": False,
            "infer_available": True,
        }

    @staticmethod
    def _pt(name, t):
        """Print tensor shape + stats (debug helper)."""
        v = t.float()
        print(f"  [{name}]  shape={tuple(t.shape)}  "
              f"min={v.min().item():.4f}  max={v.max().item():.4f}  "
              f"mean={v.mean().item():.4f}  std={v.std().item():.4f}")


# ============================================================
# Config-driven builder
# ============================================================

def build_residual_diffusion_refiner(cfg):
    """Build a ResidualDiffusionRefiner from a ConfigDict.

    Reads sub-sections via their respective builders:
        - cost_context       → build_cost_context_builder
        - residual_target    → build_residual_target_builder
        - diffusion_encoder  → build_residual_diffusion_encoder
        - denoiser           → build_residual_denoiser

    And cfg.refiner:
        residual_clip_range  (float, default 8.0)
        feature_scale        (int,   default 4)
        max_disp             (int,   default 192)
        clamp_x0_pred        (bool,  default True)
        debug                (bool,  default False)

    Args:
        cfg:  ConfigDict.

    Returns:
        ResidualDiffusionRefiner (nn.Module).
    """
    from model.diffusion.build_context import build_cost_context_builder
    from model.diffusion.residual_target import build_residual_target_builder
    from model.diffusion.diffusion_encoder import build_residual_diffusion_encoder
    from model.diffusion.residual_denoiser import build_residual_denoiser

    rf = cfg.get("refiner", {})
    R = rf.get("residual_clip_range",
               cfg.get("residual_target", {}).get("residual_clip_range", 8.0))
    fs = rf.get("feature_scale",
                cfg.get("geometry", {}).get("feature_scale", 4))
    md = rf.get("max_disp",
               cfg.get("geometry", {}).get("max_disp", 192))
    clamp = rf.get("clamp_x0_pred", True)
    diffusion_cfg = cfg.get("diffusion", {})
    sampling_steps = rf.get(
        "sampling_steps", diffusion_cfg.get("sampling_steps", 50),
    )
    sampling_eta = rf.get(
        "sampling_eta", diffusion_cfg.get("sampling_eta", 0.0),
    )
    sampling_seed = rf.get(
        "sampling_seed", diffusion_cfg.get("sampling_seed", 42),
    )
    max_timestep = rf.get(
        "max_timestep", diffusion_cfg.get(
            "max_timestep",
            cfg.get("diffusion_encoder", {}).get("max_timestep", None),
        ),
    )
    debug = rf.get("debug", False)

    print(f"[build_refiner] ResidualDiffusionRefiner")
    print(f"  R={R}, feature_scale={fs}, max_disp={md}, "
          f"clamp_x0_pred={clamp}, max_timestep={max_timestep}")

    print(f"\n[build_refiner] Sub-modules:")
    context_builder = build_cost_context_builder(cfg)
    target_builder = build_residual_target_builder(cfg)
    encoder = build_residual_diffusion_encoder(cfg)
    denoiser = build_residual_denoiser(cfg)

    refiner = ResidualDiffusionRefiner(
        context_builder=context_builder,
        target_builder=target_builder,
        diffusion_encoder=encoder,
        denoiser=denoiser,
        residual_clip_range=R,
        feature_scale=fs,
        max_disp=md,
        clamp_x0_pred=clamp,
        sampling_steps=sampling_steps,
        sampling_eta=sampling_eta,
        sampling_seed=sampling_seed,
        max_timestep=max_timestep,
        debug=debug,
    )

    n_params = sum(p.numel() for p in refiner.parameters())
    print(f"\n[build_refiner] Total refiner params: {n_params:,}")

    return refiner


# ============================================================
# Self-test
# ============================================================

if __name__ == '__main__':
    print("=" * 55)
    print("masked_mse_loss — Self Test")
    print("=" * 55)

    passed = 0
    failed = 0

    def check(cond, msg):
        global passed, failed
        if cond:
            passed += 1
            print(f"  [PASS] {msg}")
        else:
            failed += 1
            print(f"  [FAIL] {msg}")

    B, Hf, Wf = 2, 64, 128

    # ── 1. basic shapes ──────────────────────────────────────
    print("\n--- Test 1: basic shapes ---")
    pred = torch.randn(B, 1, Hf, Wf)
    target = torch.randn(B, 1, Hf, Wf)
    mask = torch.ones(B, Hf, Wf, dtype=torch.bool)

    loss = masked_mse_loss(pred, target, mask)
    check(loss.dim() == 0, f"loss is scalar (got dim={loss.dim()})")
    check(loss.item() > 0, f"loss > 0 (got {loss.item():.6f})")
    check(torch.isfinite(loss).item(), "loss finite")

    # ── 2. finite ────────────────────────────────────────────
    print("\n--- Test 2: all finite ---")
    check(torch.isfinite(loss).item(), "loss is finite")

    # ── 3. full mask equals plain MSE ─────────────────────────
    print("\n--- Test 3: full mask equals plain MSE ---")
    loss_masked = masked_mse_loss(pred, target, mask)
    loss_plain = masked_mse_loss(pred, target)
    diff = abs(loss_masked.item() - loss_plain.item())
    check(diff < 1e-6,
          f"masked ≈ plain MSE (diff={diff:.2e})")

    # ── 4. all-False mask → 0 loss ───────────────────────────
    print("\n--- Test 4: all-False mask → 0 loss ---")
    zero_mask = torch.zeros(B, Hf, Wf, dtype=torch.bool)
    loss_zero = masked_mse_loss(pred, target, zero_mask)
    check(loss_zero.item() == 0.0,
          f"all-False mask → loss=0 (got {loss_zero.item():.6f})")
    check(torch.isfinite(loss_zero).item(), "loss finite")

    # ── 5. partial mask ──────────────────────────────────────
    print("\n--- Test 5: partial mask (50% valid) ---")
    partial_mask = torch.zeros(B, Hf, Wf, dtype=torch.bool)
    partial_mask[:, :, :Wf // 2] = True
    loss_partial = masked_mse_loss(pred, target, partial_mask)
    check(loss_partial.item() > 0, "loss > 0")
    check(torch.isfinite(loss_partial).item(), "loss finite")

    # ── 6. mask 4-D [B,1,Hf,Wf] ──────────────────────────────
    print("\n--- Test 6: mask 4-D [B,1,Hf,Wf] ---")
    mask_4d = torch.ones(B, 1, Hf, Wf, dtype=torch.bool)
    loss_4d = masked_mse_loss(pred, target, mask_4d)
    check(abs(loss_4d.item() - loss_plain.item()) < 1e-6,
          "4-D mask ≈ plain MSE")

    # ── 7. backward ──────────────────────────────────────────
    print("\n--- Test 7: backward → pred has grad ---")
    pred_g = torch.randn(B, 1, Hf, Wf, requires_grad=True)
    target_g = torch.randn(B, 1, Hf, Wf)
    mask_g = torch.ones(B, Hf, Wf, dtype=torch.bool)
    loss_g = masked_mse_loss(pred_g, target_g, mask_g)
    loss_g.backward()
    check(pred_g.grad is not None,
          f"pred has grad (grad_mean={pred_g.grad.mean().item():.6f})")
    check(torch.isfinite(pred_g.grad).all(), "grad is finite")

    # ── 8. backward all-False mask: no gradient flow ─────────
    print("\n--- Test 8: backward through all-False mask → no grad ---")
    pred_g2 = torch.randn(B, 1, Hf, Wf, requires_grad=True)
    target_g2 = torch.randn(B, 1, Hf, Wf)
    zero_mask_g = torch.zeros(B, Hf, Wf, dtype=torch.bool)
    loss_g2 = masked_mse_loss(pred_g2, target_g2, zero_mask_g)
    loss_g2.backward()
    has_grad = pred_g2.grad is not None
    all_zero = has_grad and (pred_g2.grad == 0).all().item()
    check((not has_grad) or all_zero,
          "no grad or all-zero grad (no valid px → no graph flow)")

    # ── 9. shape mismatch → assert ───────────────────────────
    print("\n--- Test 9: shape mismatch → assert ---")
    try:
        bad_target = torch.randn(B, 1, Hf + 1, Wf)
        masked_mse_loss(pred, bad_target, mask)
        check(False, "should reject shape mismatch")
    except AssertionError:
        check(True, "shape mismatch correctly rejected")

    # ── 10. mask shape mismatch → assert ─────────────────────
    print("\n--- Test 10: mask shape mismatch → assert ---")
    try:
        bad_mask = torch.ones(B, Hf + 1, Wf, dtype=torch.bool)
        masked_mse_loss(pred, target, bad_mask)
        check(False, "should reject mask shape mismatch")
    except AssertionError:
        check(True, "mask shape mismatch correctly rejected")

    # ── 11. not 4-D input → assert ───────────────────────────
    print("\n--- Test 11: not 4-D input → assert ---")
    try:
        masked_mse_loss(torch.randn(B, Hf, Wf), target, mask)
        check(False, "should reject 3-D pred")
    except AssertionError:
        check(True, "3-D pred correctly rejected")

    # ── 12. not 1-channel input → assert ─────────────────────
    print("\n--- Test 12: not 1-channel input → assert ---")
    try:
        masked_mse_loss(torch.randn(B, 3, Hf, Wf), target, mask)
        check(False, "should reject 3-channel pred")
    except AssertionError:
        check(True, "3-channel pred correctly rejected")

    # ── 13. exact values ─────────────────────────────────────
    print("\n--- Test 13: exact values ---")
    pred_ex = torch.full((1, 1, 2, 2), 3.0)
    target_ex = torch.full((1, 1, 2, 2), 1.0)
    mask_ex = torch.ones(1, 2, 2, dtype=torch.bool)
    loss_ex = masked_mse_loss(pred_ex, target_ex, mask_ex)
    expected = 4.0  # (3 - 1)^2 = 4
    check(abs(loss_ex.item() - expected) < 1e-6,
          f"loss = {expected} (got {loss_ex.item():.6f})")

    # ── 14. partial mask exact values ────────────────────────
    print("\n--- Test 14: partial mask exact values ---")
    pred_ex2 = torch.tensor([[[
        [1.0, 2.0],
        [3.0, 4.0],
    ]]])  # [1,1,2,2]
    target_ex2 = torch.tensor([[[
        [0.0, 0.0],
        [0.0, 0.0],
    ]]])  # [1,1,2,2]
    mask_ex2 = torch.tensor([[
        [True, True],
        [False, False],
    ]])  # [1,2,2]
    loss_ex2 = masked_mse_loss(pred_ex2, target_ex2, mask_ex2)
    expected2 = (1.0 + 4.0) / 2  # (1² + 2²) / 2 = 2.5
    check(abs(loss_ex2.item() - expected2) < 1e-6,
          f"partial loss = {expected2} (got {loss_ex2.item():.6f})")

    # ── Summary ──────────────────────────────────────────────
    total = passed + failed
    print(f"\n{'=' * 55}")
    print(f"Results: {passed}/{total} passed")
    if failed:
        print(f"         {failed} FAILED")
    else:
        print("masked_mse_loss: All tests passed.")
    print("=" * 55)

    # ══════════════════════════════════════════════════════════
    # decode_residual_prediction tests
    # ══════════════════════════════════════════════════════════

    print(f"\n{'=' * 55}")
    print("decode_residual_prediction — Self Test")
    print("=" * 55)

    dp_passed = 0
    dp_failed = 0

    def dp_check(cond, msg):
        global dp_passed, dp_failed
        if cond:
            dp_passed += 1
            print(f"  [PASS] {msg}")
        else:
            dp_failed += 1
            print(f"  [FAIL] {msg}")

    B, H, W, fs, Hf, Wf = 2, 256, 512, 4, 64, 128
    R = 8.0

    # ── 1. numerical: exact values ──────────────────────────
    print("\n--- Test 1: numerical — exact values ---")
    x0_pred = torch.full((1, 1, Hf, Wf), 0.25)        # x0 = 0.25
    d0_low = torch.full((1, Hf, Wf), 8.0)              # d0 = 8 feat px

    result = decode_residual_prediction(
        x0_pred, d0_low, R, target_size=(H, W),
        feature_scale=fs, clamp_x0=False,
    )

    # residual = 8.0 * 0.25 = 2.0
    dp_check(torch.allclose(result["residual_pred_low"],
                            torch.tensor(2.0), atol=1e-4),
             f"residual_pred_low = 2.0 (got {result['residual_pred_low'][0,0,0].item():.4f})")
    # d_final_low = 8 + 2 = 10
    dp_check(torch.allclose(result["d_final_low"],
                            torch.tensor(10.0), atol=1e-4),
             f"d_final_low = 10.0 (got {result['d_final_low'][0,0,0].item():.4f})")
    # d_final = 10 * 4 = 40
    dp_check(torch.allclose(result["d_final"],
                            torch.tensor(40.0), atol=1e-2),
             f"d_final = 40.0 (got {result['d_final'][0,0,0].item():.4f})")

    # ── 2. shapes ───────────────────────────────────────────
    print("\n--- Test 2: shapes ---")
    x0_r = torch.randn(B, 1, Hf, Wf)
    d0_r = torch.rand(B, Hf, Wf) * 47
    r2 = decode_residual_prediction(x0_r, d0_r, R, (H, W), fs)
    dp_check(r2["residual_pred_low"].shape == (B, Hf, Wf),
             f"residual_pred_low: ({B},{Hf},{Wf})")
    dp_check(r2["d_final_low"].shape == (B, Hf, Wf),
             f"d_final_low: ({B},{Hf},{Wf})")
    dp_check(r2["d_final"].shape == (B, H, W),
             f"d_final: ({B},{H},{W})")

    # ── 3. all finite ───────────────────────────────────────
    print("\n--- Test 3: all finite ---")
    dp_check(torch.isfinite(r2["residual_pred_low"]).all(), "residual_pred_low finite")
    dp_check(torch.isfinite(r2["d_final_low"]).all(), "d_final_low finite")
    dp_check(torch.isfinite(r2["d_final"]).all(), "d_final finite")

    # ── 4. clamp_x0=True clamps out-of-range values ──────────
    print("\n--- Test 4: clamp_x0=True ---")
    x0_big = torch.full((1, 1, Hf, Wf), 5.0)          # way outside [-1, 1]
    d0_c = torch.full((1, Hf, Wf), 8.0)
    r4_clamp = decode_residual_prediction(
        x0_big, d0_c, R, (H, W), fs, clamp_x0=True,
    )
    # x0 clamped to 1.0 → residual = 8*1 = 8
    dp_check(torch.allclose(r4_clamp["residual_pred_low"],
                            torch.tensor(8.0), atol=1e-4),
             f"clamped x0=5→1: residual=8 (got {r4_clamp['residual_pred_low'][0,0,0].item():.4f})")

    r4_no_clamp = decode_residual_prediction(
        x0_big, d0_c, R, (H, W), fs, clamp_x0=False,
    )
    # no clamp → residual = 8*5 = 40
    dp_check(torch.allclose(r4_no_clamp["residual_pred_low"],
                            torch.tensor(40.0), atol=1e-4),
             f"no-clamp x0=5: residual=40 (got {r4_no_clamp['residual_pred_low'][0,0,0].item():.4f})")

    # ── 5. d0_low 4-D [B,1,Hf,Wf] ───────────────────────────
    print("\n--- Test 5: d0_low 4-D input ---")
    x0_5 = torch.full((1, 1, Hf, Wf), 0.5)
    d0_4d = torch.full((1, 1, Hf, Wf), 10.0)           # 4-D
    r5 = decode_residual_prediction(x0_5, d0_4d, R, (H, W), fs)
    # residual = 8*0.5 = 4, d_final_low = 10+4 = 14, d_final = 14*4 = 56
    dp_check(torch.allclose(r5["d_final_low"], torch.tensor(14.0), atol=1e-4),
             f"4-D d0: d_final_low=14 (got {r5['d_final_low'][0,0,0].item():.4f})")
    dp_check(torch.allclose(r5["d_final"], torch.tensor(56.0), atol=1e-2),
             f"4-D d0: d_final=56 (got {r5['d_final'][0,0,0].item():.4f})")

    # ── 6. negative residual ─────────────────────────────────
    print("\n--- Test 6: negative residual (x0=-1) ---")
    x0_neg = torch.full((1, 1, Hf, Wf), -1.0)
    d0_neg = torch.full((1, Hf, Wf), 20.0)
    r6 = decode_residual_prediction(x0_neg, d0_neg, R, (H, W), fs)
    # residual = 8*(-1) = -8, d_final_low = 20-8 = 12
    dp_check(torch.allclose(r6["d_final_low"], torch.tensor(12.0), atol=1e-4),
             f"x0=-1: d_final_low=12 (got {r6['d_final_low'][0,0,0].item():.4f})")
    dp_check((r6["d_final"] > 0).all().item(),
             f"d_final all positive (min={r6['d_final'].min().item():.4f})")

    # ── 7. gradient flows through x0_pred ────────────────────
    print("\n--- Test 7: gradient through x0_pred ---")
    x0_g = torch.randn(1, 1, Hf, Wf, requires_grad=True)
    d0_g = torch.full((1, Hf, Wf), 8.0)
    r7 = decode_residual_prediction(x0_g, d0_g, R, (H, W), fs,
                                     clamp_x0=False)
    loss = r7["d_final_low"].mean()
    loss.backward()
    dp_check(x0_g.grad is not None, "x0_pred has grad")
    dp_check(torch.isfinite(x0_g.grad).all(), "grad finite")
    # grad should be R * (1 / Hf / Wf) since d_final_low.mean() → grad = R / N
    expected_grad_mean = R / (Hf * Wf)
    actual = x0_g.grad.mean().item()
    dp_check(abs(actual - expected_grad_mean) < 1e-6,
             f"grad mean = {expected_grad_mean:.6f} (got {actual:.6f})")

    # ── 8. clamp breaks gradient (hard clamp is non-differentiable
    #    at the boundary) ─────────────────────────────────────
    print("\n--- Test 8: clamp_x0 still has grad (inside range) ---")
    x0_g2 = torch.full((1, 1, Hf, Wf), 0.5, requires_grad=True)
    d0_g2 = torch.full((1, Hf, Wf), 8.0)
    r8 = decode_residual_prediction(x0_g2, d0_g2, R, (H, W), fs,
                                     clamp_x0=True)
    loss8 = r8["d_final_low"].mean()
    loss8.backward()
    dp_check(x0_g2.grad is not None,
             "grad exists when x0 inside [-1,1]")
    dp_check((x0_g2.grad != 0).all().item(),
             "grad non-zero when x0 not at boundary")

    # ── 9. clamp clips gradient at boundary ──────────────────
    print("\n--- Test 9: clamp_x0 → zero grad when far outside range ---")
    x0_g3 = torch.full((1, 1, Hf, Wf), 5.0, requires_grad=True)
    d0_g3 = torch.full((1, Hf, Wf), 8.0)
    r9 = decode_residual_prediction(x0_g3, d0_g3, R, (H, W), fs,
                                     clamp_x0=True)
    loss9 = r9["d_final_low"].mean()
    loss9.backward()
    dp_check((x0_g3.grad == 0).all().item(),
             "grad is zero when x0 far outside [-1,1] (hard clamp cutoff)")

    # ── 10. random d0_low + random x0 → all finite ───────────
    print("\n--- Test 10: random d0 + random x0 → all finite ---")
    x0_rnd = torch.randn(2, 1, Hf, Wf) * 2  # some values outside [-1,1]
    d0_rnd = torch.rand(2, Hf, Wf) * 40 + 1  # [1, 41] feat px
    r10 = decode_residual_prediction(x0_rnd, d0_rnd, R, (H, W), fs,
                                      clamp_x0=True)
    dp_check(torch.isfinite(r10["d_final_low"]).all(),
             "d_final_low all finite")
    dp_check(torch.isfinite(r10["d_final"]).all(),
             "d_final all finite")
    # Note: d_final_low can be negative when d0 is small and
    # x0 is clamped to -1 (residual = -R).  This is expected —
    # the caller may optionally clamp d_final_low ≥ 0.

    # ── Summary ──────────────────────────────────────────────
    dp_total = dp_passed + dp_failed
    print(f"\n{'=' * 55}")
    print(f"Results: {dp_passed}/{dp_total} passed")
    if dp_failed:
        print(f"         {dp_failed} FAILED")
    else:
        print("decode_residual_prediction: All tests passed.")
    print("=" * 55)

    # ══════════════════════════════════════════════════════════
    # ResidualDiffusionRefiner.forward_train tests
    # ══════════════════════════════════════════════════════════

    from model.diffusion.cost_context import CostContextBuilder
    from model.diffusion.residual_target import ResidualTargetBuilder
    from model.diffusion.diffusion_encoder import ResidualDiffusionEncoder
    from model.diffusion.residual_denoiser import ResidualUNetDenoiser

    print(f"\n{'=' * 55}")
    print("ResidualDiffusionRefiner.forward_train — Self Test")
    print("=" * 55)

    ref_passed = 0
    ref_failed = 0

    def ref_check(cond, msg):
        global ref_passed, ref_failed
        if cond:
            ref_passed += 1
            print(f"  [PASS] {msg}")
        else:
            ref_failed += 1
            print(f"  [FAIL] {msg}")

    B, H, W, fs, Hf, Wf, D, R = 2, 256, 512, 4, 64, 128, 48, 8.0

    # ── Build sub-modules ──────────────────────────────────
    ctx_builder = CostContextBuilder(
        feature_channels=64, feature_context_channels=16,
        norm_type="gn",
    )
    target_builder = ResidualTargetBuilder(
        feature_scale=fs, residual_clip_range=R,
    )
    encoder = ResidualDiffusionEncoder(
        num_timesteps=100, beta_schedule="cosine",
    )
    denoiser = ResidualUNetDenoiser(
        context_channels=23, base_channels=32,
        channel_mults=(1, 2, 4),
        num_res_blocks=1, attention_levels=(2,),
    )

    refiner = ResidualDiffusionRefiner(
        context_builder=ctx_builder,
        target_builder=target_builder,
        diffusion_encoder=encoder,
        denoiser=denoiser,
        residual_clip_range=R,
        feature_scale=fs,
        max_disp=192,
        clamp_x0_pred=True,
        debug=False,
    )

    n_params = sum(p.numel() for p in refiner.parameters())
    print(f"  Refiner params: {n_params:,}")

    # ── Dummy inputs ───────────────────────────────────────
    baseline_out = {
        "disp_pred":   torch.rand(B, H, W) * 30,
        "disp_low":    torch.rand(B, Hf, Wf) * 47,
        "prob":        torch.softmax(torch.randn(B, D, Hf, Wf), dim=1),
        "cost":        torch.randn(B, D, Hf, Wf),
        "F_L":         torch.randn(B, 64, Hf, Wf),
        "F_R":         torch.randn(B, 64, Hf, Wf),
        "gwc_volume":  torch.randn(B, 8, D, Hf, Wf),
    }

    batch = {
        "disp_filtered_rect":   torch.rand(B, H, W) * 30,
        "valid_filtered_mask":  torch.ones(B, H, W, dtype=torch.bool),
        "disp_single_rect":     torch.rand(B, H, W) * 30,
        "valid_single_mask":    torch.ones(B, H, W, dtype=torch.bool),
        "sample_id":            ["test_0", "test_1"],
    }

    # ── Test 1: forward_train shapes ───────────────────────
    print("\n--- Test 1: forward_train output shapes ---")
    refiner.eval()
    with torch.no_grad():
        out = refiner.forward_train(baseline_out, batch)

    expected_shapes = [
        ("context",            (B, 23, Hf, Wf)),
        ("x0",                 (B, 1, Hf, Wf)),
        ("x_t",                (B, 1, Hf, Wf)),
        ("noise",              (B, 1, Hf, Wf)),
        ("timesteps",          (B,)),
        ("eps_pred",           (B, 1, Hf, Wf)),
        ("loss_diff",          ()),
        ("x0_pred",            (B, 1, Hf, Wf)),
        ("residual_pred_low",  (B, Hf, Wf)),
        ("d_final_low",        (B, Hf, Wf)),
        ("d_final",            (B, H, W)),
        ("valid_low",          (B, Hf, Wf)),
        ("d0",                 (B, H, W)),
        ("d0_low",             (B, Hf, Wf)),
    ]
    for key, exp in expected_shapes:
        if key == "loss_diff":
            ref_check(out[key].dim() == 0,
                      f"{key}: scalar (got dim={out[key].dim()})")
            ref_check(out[key].item() > 0,
                      f"{key} > 0 (got {out[key].item():.4f})")
        elif key == "timesteps":
            ref_check(out[key].shape == exp,
                      f"{key}: {exp} (got {tuple(out[key].shape)})")
        else:
            ref_check(out[key].shape == exp,
                      f"{key}: {exp} (got {tuple(out[key].shape)})")

    # ── Test 2: all finite ─────────────────────────────────
    print("\n--- Test 2: all outputs finite ---")
    for key, t in out.items():
        if isinstance(t, torch.Tensor) and t.numel() > 0:
            ref_check(torch.isfinite(t).all(), f"{key} finite")

    # ── Test 3: backward → denoiser grad ───────────────────
    print("\n--- Test 3: backward → loss_diff.backward() ---")
    refiner.train()
    out_train = refiner.forward_train(baseline_out, batch)
    loss = out_train["loss_diff"]
    refiner.zero_grad()
    loss.backward()

    denoiser_has_grad = all(
        p.grad is not None for p in refiner.denoiser.parameters()
    )
    ref_check(denoiser_has_grad, "all denoiser params have grad")

    # Context builder (FeatureContextProjection) should also have grad
    ctx_has_grad = all(
        p.grad is not None for p in refiner.context_builder.parameters()
    )
    ref_check(ctx_has_grad, "all context_builder params have grad")

    # Encoder has zero params — skip
    ref_check(sum(p.numel() for p in refiner.diffusion_encoder.parameters()) == 0,
              "encoder has 0 learnable params")

    # grad is finite
    grad_finite = all(
        p.grad is None or torch.isfinite(p.grad).all()
        for p in refiner.parameters()
    )
    ref_check(grad_finite, "all gradients finite")

    # ── Test 4: clip_ratio and abs_residual_mean are floats ─
    print("\n--- Test 4: statistics are floats ---")
    ref_check(isinstance(out_train["clip_ratio"], float),
              f"clip_ratio is float (got {type(out_train['clip_ratio']).__name__})")
    ref_check(isinstance(out_train["abs_residual_mean"], float),
              f"abs_residual_mean is float")
    ref_check(0.0 <= out_train["clip_ratio"] <= 1.0,
              f"clip_ratio in [0,1] (got {out_train['clip_ratio']:.4f})")

    # ── Test 5: debug mode ─────────────────────────────────
    print("\n--- Test 5: debug mode prints ---")
    refiner_dbg = ResidualDiffusionRefiner(
        context_builder=CostContextBuilder(norm_type="gn"),
        target_builder=ResidualTargetBuilder(
            feature_scale=fs, residual_clip_range=R,
        ),
        diffusion_encoder=ResidualDiffusionEncoder(
            num_timesteps=50, beta_schedule="cosine",
        ),
        denoiser=ResidualUNetDenoiser(
            context_channels=23, base_channels=32,
            channel_mults=(1, 2, 4),
            num_res_blocks=1, attention_levels=(2,),
        ),
        residual_clip_range=R, feature_scale=fs, debug=True,
    )
    refiner_dbg.eval()
    with torch.no_grad():
        out_dbg = refiner_dbg.forward_train(baseline_out, batch)
    ref_check(out_dbg["eps_pred"].shape == (B, 1, Hf, Wf),
              f"debug: eps_pred shape ({B},1,{Hf},{Wf})")
    ref_check(torch.isfinite(out_dbg["loss_diff"]).item(),
              "debug: loss_diff finite")

    # ── Test 6: partial valid mask works ───────────────────
    print("\n--- Test 6: partial valid mask (50%) — no crash ---")
    batch_partial = dict(batch)
    mask_partial = torch.zeros(B, H, W, dtype=torch.bool)
    mask_partial[:, :, :W // 2] = True
    batch_partial["valid_filtered_mask"] = mask_partial
    batch_partial["valid_single_mask"] = mask_partial

    refiner.eval()
    with torch.no_grad():
        out_partial = refiner.forward_train(baseline_out, batch_partial)
    ref_check(torch.isfinite(out_partial["loss_diff"]).item(),
              f"partial mask: loss_diff finite (={out_partial['loss_diff'].item():.4f})")
    ref_check(out_partial["loss_diff"].item() >= 0,
              "partial mask: loss_diff >= 0")

    # ── Test 7: d_final ≈ d0 when x0_pred ≈ 0 ─────────────
    print("\n--- Test 7: zero residual → d_final ≈ d0 ---")
    # Use a full-zero x0_pred manually to verify the decode path
    x0_zero = torch.zeros(1, 1, Hf, Wf)
    d0_test = torch.full((1, Hf, Wf), 10.0)
    r_zero = decode_residual_prediction(
        x0_zero, d0_test, R, (H, W), fs, clamp_x0=False,
    )
    ref_check(torch.allclose(r_zero["residual_pred_low"],
                             torch.tensor(0.0), atol=1e-6),
              "zero x0 → residual = 0")
    ref_check(torch.allclose(r_zero["d_final_low"],
                             torch.tensor(10.0), atol=1e-6),
              "zero x0 → d_final_low = d0")
    ref_check(torch.allclose(r_zero["d_final"],
                             torch.tensor(40.0), atol=1e-2),
              "zero x0 → d_final = 40 = 10*4")

    # ── Test 8: B=1 works ──────────────────────────────────
    print("\n--- Test 8: batch size B=1 ---")
    bo1 = {k: v[:1] for k, v in baseline_out.items()}
    ba1 = {k: v[:1] if isinstance(v, torch.Tensor) else v[:1]
           for k, v in batch.items()}
    refiner.eval()
    with torch.no_grad():
        out1 = refiner.forward_train(bo1, ba1)
    ref_check(out1["eps_pred"].shape[0] == 1,
              f"B=1: eps_pred batch dim = 1 (got {out1['eps_pred'].shape[0]})")
    ref_check(out1["d_final"].shape[0] == 1,
              f"B=1: d_final batch dim = 1")
    ref_check(torch.isfinite(out1["loss_diff"]).item(),
              "B=1: loss_diff finite")

    # ── Test 9: clamp_x0_pred=False → no clamp in predict_x0 ──
    print("\n--- Test 9: clamp_x0_pred=False → no clamp in predict_x0 ---")
    refiner_noclamp = ResidualDiffusionRefiner(
        context_builder=ctx_builder,
        target_builder=target_builder,
        diffusion_encoder=encoder,
        denoiser=denoiser,
        residual_clip_range=R,
        feature_scale=fs,
        clamp_x0_pred=False,
    )
    refiner_noclamp.eval()
    with torch.no_grad():
        out_noclamp = refiner_noclamp.forward_train(baseline_out, batch)
    ref_check(out_noclamp["x0_pred"].shape == (B, 1, Hf, Wf),
              "no-clamp: x0_pred shape correct")
    ref_check(torch.isfinite(out_noclamp["x0_pred"]).all(),
              "no-clamp: x0_pred finite")

    # ── Test 10: deterministic with fixed seed ─────────────
    print("\n--- Test 10: deterministic with fixed seed ---")
    torch.manual_seed(42)
    refiner.eval()
    with torch.no_grad():
        out_a = refiner.forward_train(baseline_out, batch)
    torch.manual_seed(42)
    with torch.no_grad():
        out_b = refiner.forward_train(baseline_out, batch)
    ref_check(torch.allclose(out_a["loss_diff"], out_b["loss_diff"]),
              f"same seed → same loss_diff "
              f"({out_a['loss_diff'].item():.6f} vs {out_b['loss_diff'].item():.6f})")

    # ── Summary ────────────────────────────────────────────
    ref_total = ref_passed + ref_failed
    print(f"\n{'=' * 55}")
    print(f"Results: {ref_passed}/{ref_total} passed")
    if ref_failed:
        print(f"         {ref_failed} FAILED")
    else:
        print("ResidualDiffusionRefiner.forward_train: All tests passed.")
    print("=" * 55)

    # ══════════════════════════════════════════════════════════
    # build_residual_diffusion_refiner tests
    # ══════════════════════════════════════════════════════════

    from utils.config import build_config

    print(f"\n{'=' * 55}")
    print("build_residual_diffusion_refiner — Self Test")
    print("=" * 55)

    bu_passed = 0
    bu_failed = 0

    def bu_check(cond, msg):
        global bu_passed, bu_failed
        if cond:
            bu_passed += 1
            print(f"  [PASS] {msg}")
        else:
            bu_failed += 1
            print(f"  [FAIL] {msg}")

    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)

    # ── 1. build from config ────────────────────────────────
    print("\n--- Test 1: build from config ---")
    refiner_cfg = build_residual_diffusion_refiner(cfg)
    bu_check(isinstance(refiner_cfg, ResidualDiffusionRefiner),
             f"returns ResidualDiffusionRefiner (got {type(refiner_cfg).__name__})")
    n_p = sum(p.numel() for p in refiner_cfg.parameters())
    bu_check(n_p > 0, f"has trainable params ({n_p:,})")

    # ── 2. forward_train shapes ──────────────────────────────
    print("\n--- Test 2: forward_train with dummy inputs ---")
    B, H, W, fs = 1, 256, 512, 4
    Hf, Wf = H // fs, W // fs
    D = 192 // fs  # 48

    baseline_out_cfg = {
        "disp_pred":   torch.rand(B, H, W) * 30,
        "disp_low":    torch.rand(B, Hf, Wf) * (D - 1),
        "prob":        torch.softmax(torch.randn(B, D, Hf, Wf), dim=1),
        "cost":        torch.randn(B, D, Hf, Wf),
        "F_L":         torch.randn(B, 64, Hf, Wf),
        "F_R":         torch.randn(B, 64, Hf, Wf),
        "gwc_volume":  torch.randn(B, 8, D, Hf, Wf),
    }

    batch_cfg = {
        "disp_filtered_rect":   torch.rand(B, H, W) * 30,
        "valid_filtered_mask":  torch.ones(B, H, W, dtype=torch.bool),
        "disp_single_rect":     torch.rand(B, H, W) * 30,
        "valid_single_mask":    torch.ones(B, H, W, dtype=torch.bool),
        "sample_id":            ["cfg_test_0"],
    }

    refiner_cfg.eval()
    with torch.no_grad():
        out_cfg = refiner_cfg.forward_train(baseline_out_cfg, batch_cfg)

    bu_check(out_cfg["d_final"].shape == (B, H, W),
             f"d_final: ({B},{H},{W}) (got {tuple(out_cfg['d_final'].shape)})")
    bu_check(out_cfg["d_final_low"].shape == (B, Hf, Wf),
             f"d_final_low: ({B},{Hf},{Wf})")
    bu_check(out_cfg["eps_pred"].shape == (B, 1, Hf, Wf),
             f"eps_pred: ({B},1,{Hf},{Wf})")
    bu_check(out_cfg["context"].shape[1] == 23,
             f"context: 23 channels (got {out_cfg['context'].shape[1]})")

    # ── 3. all finite ────────────────────────────────────────
    print("\n--- Test 3: all outputs finite ---")
    all_ok = all(
        torch.isfinite(t).all()
        for t in out_cfg.values()
        if isinstance(t, torch.Tensor) and t.numel() > 0
    )
    bu_check(all_ok, "all tensor outputs finite")

    # ── 4. backward ──────────────────────────────────────────
    print("\n--- Test 4: backward through config-built refiner ---")
    refiner_cfg.train()
    out_train_cfg = refiner_cfg.forward_train(baseline_out_cfg, batch_cfg)
    loss_cfg = out_train_cfg["loss_diff"]
    refiner_cfg.zero_grad()
    loss_cfg.backward()

    has_grad = all(
        p.grad is not None
        for p in refiner_cfg.denoiser.parameters()
    )
    bu_check(has_grad, "config-built: denoiser params have grad")

    # ── 5. config params match ───────────────────────────────
    print("\n--- Test 5: config params match ---")
    bu_check(refiner_cfg.residual_clip_range == cfg.refiner.residual_clip_range,
             f"R: {refiner_cfg.residual_clip_range} == "
             f"{cfg.refiner.residual_clip_range}")
    bu_check(refiner_cfg.feature_scale == cfg.refiner.feature_scale,
             f"fs: {refiner_cfg.feature_scale} == {cfg.refiner.feature_scale}")
    bu_check(refiner_cfg.max_disp == cfg.refiner.max_disp,
             f"max_disp: {refiner_cfg.max_disp} == {cfg.refiner.max_disp}")
    bu_check(refiner_cfg.clamp_x0_pred == cfg.refiner.clamp_x0_pred,
             f"clamp_x0_pred: {refiner_cfg.clamp_x0_pred}")

    # ── Summary ────────────────────────────────────────────
    bu_total = bu_passed + bu_failed
    print(f"\n{'=' * 55}")
    print(f"Results: {bu_passed}/{bu_total} passed")
    if bu_failed:
        print(f"         {bu_failed} FAILED")
    else:
        print("build_residual_diffusion_refiner: All tests passed.")
    print("=" * 55)
