"""Diffusion forward noising (encoder): beta schedules and coefficient buffers.

    from model.diffusion.diffusion_encoder import ResidualDiffusionEncoder

    encoder = ResidualDiffusionEncoder(num_timesteps=1000, beta_schedule="cosine")
    # Buffers pre-computed: betas, alphas, alpha_bars, sqrt_alpha_bars, ...

No denoiser, no sampling — just the forward diffusion coefficients.
"""

import math
import torch
import torch.nn as nn


# ═══════════════════════════════════════════════════════════════════════
# Beta schedules
# ═══════════════════════════════════════════════════════════════════════

def linear_beta_schedule(num_timesteps, beta_start=1e-4, beta_end=0.02):
    """DDPM linear schedule: β_t = linear from beta_start to beta_end.

    Args:
        num_timesteps: T.
        beta_start:    β₁ (default 1e-4).
        beta_end:      β_T (default 0.02).

    Returns:
        betas: [T]  float32.
    """
    return torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float32)


def cosine_beta_schedule(num_timesteps, s=0.008):
    """Improved DDPM cosine schedule (Nichol & Dhariwal 2021).

    ᾱ_t = f(t) / f(0)  where f(t) = cos((t/T + s)/(1 + s) · π/2)²

    Then β_t = 1 - α_t = 1 - ᾱ_t / ᾱ_{t-1}, clipped to [β_min, β_max].

    Args:
        num_timesteps: T.
        s:             small offset to prevent β_t → 0 near t=0 (default 0.008).

    Returns:
        betas: [T]  float32.
    """
    steps = num_timesteps + 1
    t = torch.linspace(0, num_timesteps, steps, dtype=torch.float32)

    # f(t) = cos²( (t/T + s) / (1 + s) · π/2 )
    f = torch.cos((t / num_timesteps + s) / (1.0 + s) * math.pi * 0.5).pow(2)

    # ᾱ_t = f(t) / f(0), so ᾱ_0 = 1
    alpha_bars = f / f[0]                           # [T+1]

    # β_t = 1 - ᾱ_t / ᾱ_{t-1}
    betas = 1.0 - alpha_bars[1:] / alpha_bars[:-1] # [T]
    betas = torch.clamp(betas, min=1e-4, max=0.999)

    return betas


# ═══════════════════════════════════════════════════════════════════════
# ResidualDiffusionEncoder
# ═══════════════════════════════════════════════════════════════════════

class ResidualDiffusionEncoder(nn.Module):
    """Pre-computed diffusion coefficients for forward noising.

    No learnable parameters — only registered buffers that move with the
    module's device.

    Args:
        num_timesteps:  T (default 1000).
        beta_schedule:  "cosine" or "linear".
        beta_start:     β₁ for linear schedule.
        beta_end:       β_T for linear schedule.
        prediction_type:"epsilon" or "sample".
        debug:          print schedule stats at init.
    """

    def __init__(self, num_timesteps=1000, beta_schedule="cosine",
                 beta_start=1e-4, beta_end=0.02, prediction_type="epsilon",
                 max_timestep=None, debug=False):
        super().__init__()
        self.num_timesteps = num_timesteps
        self.beta_schedule = beta_schedule
        self.prediction_type = prediction_type
        self.max_timestep = self._resolve_max_timestep(max_timestep)
        if self.prediction_type not in ("epsilon", "sample"):
            raise ValueError(
                f"prediction_type must be 'epsilon' or 'sample', "
                f"got {self.prediction_type!r}"
            )

        # ── Build beta schedule ────────────────────────────
        if beta_schedule == "linear":
            betas = linear_beta_schedule(num_timesteps, beta_start, beta_end)
        elif beta_schedule == "cosine":
            betas = cosine_beta_schedule(num_timesteps)
        else:
            raise ValueError(
                f"Unknown beta_schedule: '{beta_schedule}'. "
                f"Use 'linear' or 'cosine'."
            )

        # ── Validate betas ─────────────────────────────────
        assert (betas > 0).all() and (betas < 1).all(), (
            f"betas must be in (0, 1). "
            f"Got range [{betas.min():.6f}, {betas.max():.6f}]"
        )

        # ── Pre-compute derived quantities ─────────────────
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)     # [T]

        # Validate monotonicity
        assert (alpha_bars[1:] <= alpha_bars[:-1]).all(), \
            "alpha_bars must be monotonically decreasing"

        sqrt_alpha_bars           = alpha_bars.sqrt()
        sqrt_one_minus_alpha_bars = (1.0 - alpha_bars).sqrt()

        # For sampling / x0 estimation (future use)
        sqrt_recip_alphas       = (1.0 / alphas).sqrt()
        sqrt_recipm1_alphas     = (1.0 / alphas - 1.0).sqrt()

        sqrt_recip_alpha_bars   = (1.0 / alpha_bars).sqrt()
        sqrt_recipm1_alpha_bars = (1.0 / alpha_bars - 1.0).sqrt()

        # ── Register buffers ───────────────────────────────
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("sqrt_alpha_bars", sqrt_alpha_bars)
        self.register_buffer("sqrt_one_minus_alpha_bars", sqrt_one_minus_alpha_bars)
        self.register_buffer("sqrt_recip_alphas", sqrt_recip_alphas)
        self.register_buffer("sqrt_recipm1_alphas", sqrt_recipm1_alphas)
        self.register_buffer("sqrt_recip_alpha_bars", sqrt_recip_alpha_bars)
        self.register_buffer("sqrt_recipm1_alpha_bars", sqrt_recipm1_alpha_bars)

        if debug:
            print(f"[DiffusionEncoder] {beta_schedule} schedule, T={num_timesteps}")
            print(f"  betas:        [{betas[0].item():.6f}, {betas[-1].item():.6f}]")
            print(f"  alpha_bar_0:  {alpha_bars[0].item():.6f}")
            print(f"  alpha_bar_-1: {alpha_bars[-1].item():.6f}")

    # ── Forward noising ─────────────────────────────────────

    def q_sample(self, x0, timesteps, noise=None):
        """Diffusion forward process: x0 → x_t.

        x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * noise

        Args:
            x0:         [B, 1, Hf, Wf]  clean signal.
            timesteps:  [B]  long, per-sample diffusion step.
            noise:      [B, 1, Hf, Wf]  optional; generated if None.

        Returns:
            x_t:    [B, 1, Hf, Wf]  noised latent.
            noise:  [B, 1, Hf, Wf]  the noise actually added.
        """
        # ── Input validation ─────────────────────────────────
        assert x0.dim() == 4, (
            f"x0 must be 4-D [B,C,H,W], got {x0.dim()}-D"
        )
        assert x0.shape[1] == 1, (
            f"x0 must have 1 channel, got {x0.shape[1]}"
        )
        assert timesteps.dim() == 1, (
            f"timesteps must be 1-D [B], got {timesteps.dim()}-D"
        )
        B = x0.shape[0]
        assert timesteps.shape[0] == B, (
            f"timesteps batch size {timesteps.shape[0]} != x0 batch {B}"
        )
        assert timesteps.dtype in (torch.long, torch.int64), (
            f"timesteps must be long, got {timesteps.dtype}"
        )

        # ── Generate noise if needed ─────────────────────────
        if noise is None:
            noise = torch.randn_like(x0)
        else:
            assert noise.shape == x0.shape, (
                f"noise shape {tuple(noise.shape)} != x0 {tuple(x0.shape)}"
            )

        # ── Gather coefficients ──────────────────────────────
        sqrt_ab = extract_by_timestep(self.sqrt_alpha_bars, timesteps)          # [B,1,1,1]
        sqrt_om = extract_by_timestep(self.sqrt_one_minus_alpha_bars, timesteps)

        # ── q(x_t | x_0) ─────────────────────────────────────
        x_t = sqrt_ab * x0 + sqrt_om * noise

        # ── Debug ─────────────────────────────────────────────
        if hasattr(self, 'debug') and self.debug:
            self._print_q("x0", x0)
            self._print_q("noise", noise)
            print(f"  t: [{timesteps.min().item()}, {timesteps.max().item()}]")
            self._print_q("x_t", x_t)

        # ── Output validation ─────────────────────────────────
        assert x_t.shape == x0.shape, (
            f"x_t shape {tuple(x_t.shape)} != x0 {tuple(x0.shape)}"
        )
        assert torch.isfinite(x_t).all(), "x_t contains NaN or Inf"
        assert torch.isfinite(noise).all(), "noise contains NaN or Inf"

        return x_t, noise

    # ── Training helpers ─────────────────────────────────────

    def _resolve_max_timestep(self, max_timestep=None):
        if max_timestep is None:
            return self.num_timesteps - 1
        max_timestep = int(max_timestep)
        if not 0 <= max_timestep < self.num_timesteps:
            raise ValueError(
                f"max_timestep must be in [0, {self.num_timesteps - 1}], "
                f"got {max_timestep}"
            )
        return max_timestep

    def sample_timesteps(self, batch_size, device=None, max_timestep=None):
        """Sample random diffusion timesteps for training.

        Args:
            batch_size:  B.
            device:      torch device (default: betas.device).
            max_timestep: optional inclusive upper bound. Defaults to the
                          encoder-level max_timestep.

        Returns:
            timesteps:  [B]  long, uniform in [0, T-1].
        """
        if device is None:
            device = self.betas.device
        upper = self._resolve_max_timestep(max_timestep)
        return torch.randint(0, upper + 1, (batch_size,),
                             device=device, dtype=torch.long)

    def prepare_training_noisy_residual(self, x0, valid_mask_low=None,
                                        max_timestep=None):
        """End-to-end training prep: sample t, add noise, return bundle.

        Args:
            x0:              [B, 1, Hf, Wf]  clean diffusion target.
            valid_mask_low:  [B, Hf, Wf] or [B, 1, Hf, Wf] or None.

        Returns:
            dict with keys:
                x_t:              [B, 1, Hf, Wf]  noised latent.
                noise:            [B, 1, Hf, Wf]  supervision target.
                timesteps:        [B]  long.
                valid_mask_low:   [B, 1, Hf, Wf]  bool or None.
        """
        B = x0.shape[0]
        device = x0.device

        # 1. Sample timesteps
        timesteps = self.sample_timesteps(B, device,
                                          max_timestep=max_timestep)

        # 2. Generate noise
        noise = torch.randn_like(x0)

        # 3. Forward diffusion
        x_t, noise = self.q_sample(x0, timesteps, noise=noise)

        # 4. Normalize mask
        if valid_mask_low is not None:
            if valid_mask_low.dim() == 3:
                valid_mask_low = valid_mask_low.unsqueeze(1)  # [B, 1, Hf, Wf]
            elif valid_mask_low.dtype != torch.bool:
                valid_mask_low = valid_mask_low.bool()

        # ── Debug ─────────────────────────────────────────────
        if hasattr(self, 'debug') and self.debug:
            counts = torch.bincount(timesteps, minlength=self.num_timesteps)
            nonzero = (counts > 0).sum().item()
            print(f"  timesteps: {len(timesteps)} samples, "
                  f"{nonzero} unique, "
                  f"range [{timesteps.min().item()}, {timesteps.max().item()}]")

        return {
            "x_t":              x_t,
            "noise":            noise,
            "timesteps":        timesteps,
            "valid_mask_low":   valid_mask_low,
        }

    def predict_x0_from_epsilon(self, x_t, timesteps, eps_pred,
                                  clamp_output=False):
        """Recover clean x0 from noised x_t and predicted noise.

        x0_pred = (x_t - sqrt(1 - alpha_bar_t) * eps_pred) / sqrt(alpha_bar_t)

        Args:
            x_t:           [B, 1, Hf, Wf]  noised latent.
            timesteps:     [B]  long.
            eps_pred:      [B, 1, Hf, Wf]  predicted noise (from denoiser).
            clamp_output:  if True, clamp x0_pred to [-1, 1].

        Returns:
            x0_pred:  [B, 1, Hf, Wf]
        """
        assert x_t.shape == eps_pred.shape, (
            f"x_t {tuple(x_t.shape)} != eps_pred {tuple(eps_pred.shape)}"
        )
        B = x_t.shape[0]
        assert timesteps.shape == (B,), (
            f"timesteps shape ({B},) expected, got {tuple(timesteps.shape)}"
        )

        sqrt_recip = extract_by_timestep(self.sqrt_recip_alpha_bars, timesteps)
        sqrt_recipm1 = extract_by_timestep(self.sqrt_recipm1_alpha_bars, timesteps)

        # DDPM Eq (15): x0 = 1/sqrt(alpha_bar) * x_t - sqrt(1/alpha_bar - 1) * eps
        x0_pred = sqrt_recip * x_t - sqrt_recipm1 * eps_pred

        if clamp_output:
            x0_pred = torch.clamp(x0_pred, -1.0, 1.0)

        assert torch.isfinite(x0_pred).all(), "x0_pred contains NaN or Inf"
        return x0_pred

    def predict_epsilon_from_x0(self, x_t, timesteps, x0_pred):
        """Recover epsilon implied by x_t and a predicted clean x0 sample."""
        if x_t.shape != x0_pred.shape:
            raise ValueError(
                f"x_t shape {tuple(x_t.shape)} != x0_pred shape "
                f"{tuple(x0_pred.shape)}"
            )
        B = x_t.shape[0]
        if timesteps.shape != (B,):
            raise ValueError(
                f"timesteps shape ({B},) expected, got {tuple(timesteps.shape)}"
            )

        sqrt_ab = extract_by_timestep(self.sqrt_alpha_bars, timesteps)
        sqrt_om = extract_by_timestep(self.sqrt_one_minus_alpha_bars, timesteps)
        eps = (x_t - sqrt_ab * x0_pred) / torch.clamp(sqrt_om, min=1e-12)
        if not torch.isfinite(eps).all():
            raise FloatingPointError("epsilon recovered from x0 has NaN or Inf")
        return eps

    def training_target(self, x0, noise):
        """Return the denoiser supervision target for the configured head."""
        if self.prediction_type == "epsilon":
            return noise
        if self.prediction_type == "sample":
            return x0
        raise RuntimeError(f"Unhandled prediction_type={self.prediction_type!r}")

    def predict_x0_from_model_output(self, x_t, timesteps, model_output,
                                     clamp_output=False):
        """Decode denoiser output into x0 for epsilon or sample prediction."""
        if self.prediction_type == "epsilon":
            return self.predict_x0_from_epsilon(
                x_t, timesteps, model_output, clamp_output=clamp_output)
        if self.prediction_type == "sample":
            x0_pred = model_output
            if clamp_output:
                x0_pred = torch.clamp(x0_pred, -1.0, 1.0)
            if not torch.isfinite(x0_pred).all():
                raise FloatingPointError("sample prediction contains NaN or Inf")
            return x0_pred
        raise RuntimeError(f"Unhandled prediction_type={self.prediction_type!r}")

    def predict_epsilon_from_model_output(self, x_t, timesteps, model_output,
                                          clamp_x0=False):
        """Convert denoiser output to epsilon for DDIM stepping."""
        if self.prediction_type == "epsilon":
            return model_output
        x0_pred = self.predict_x0_from_model_output(
            x_t, timesteps, model_output, clamp_output=clamp_x0)
        return self.predict_epsilon_from_x0(x_t, timesteps, x0_pred)

    def make_sampling_timesteps(self, num_steps, device=None,
                                max_timestep=None):
        """Return a descending DDIM schedule including T-1 and 0."""
        if not isinstance(num_steps, int):
            raise TypeError(f"num_steps must be int, got {type(num_steps).__name__}")
        upper = self._resolve_max_timestep(max_timestep)
        if not 1 <= num_steps <= upper + 1:
            raise ValueError(
                f"num_steps must be in [1, {upper + 1}], got {num_steps}"
            )
        if device is None:
            device = self.alpha_bars.device
        if num_steps == 1:
            return torch.tensor([upper], device=device,
                                dtype=torch.long)

        timesteps = torch.linspace(
            upper, 0, num_steps, device=device,
        ).round().long()
        if not torch.all(timesteps[:-1] > timesteps[1:]):
            raise RuntimeError("DDIM sampling schedule contains duplicate timesteps")
        return timesteps

    def ddim_step(self, x_t, timesteps, previous_timestep, eps_pred,
                  eta=0.0, noise=None, clamp_x0=True):
        """Take one DDIM reverse step and return ``(x_prev, x0_pred)``.

        ``previous_timestep=-1`` denotes the final transition to the clean
        sample. With ``eta=0`` the transition is deterministic.
        """
        if eta < 0:
            raise ValueError(f"eta must be >= 0, got {eta}")
        if x_t.shape != eps_pred.shape:
            raise ValueError(
                f"x_t shape {tuple(x_t.shape)} != eps_pred {tuple(eps_pred.shape)}"
            )
        if timesteps.shape != (x_t.shape[0],):
            raise ValueError(
                f"timesteps must have shape ({x_t.shape[0]},), "
                f"got {tuple(timesteps.shape)}"
            )

        x0_pred = self.predict_x0_from_epsilon(
            x_t, timesteps, eps_pred, clamp_output=clamp_x0,
        )
        if isinstance(previous_timestep, int) and previous_timestep < 0:
            return x0_pred, x0_pred

        if isinstance(previous_timestep, int):
            previous_timesteps = torch.full_like(timesteps, previous_timestep)
        else:
            previous_timesteps = previous_timestep.to(
                device=timesteps.device, dtype=torch.long,
            )
            if previous_timesteps.shape != timesteps.shape:
                raise ValueError(
                    "previous_timestep tensor must match timesteps shape"
                )
        if (previous_timesteps < 0).any():
            raise ValueError("negative previous timesteps must use scalar -1")

        alpha_bar_t = extract_by_timestep(self.alpha_bars, timesteps)
        alpha_bar_prev = extract_by_timestep(
            self.alpha_bars, previous_timesteps,
        )
        sigma = eta * torch.sqrt(torch.clamp(
            (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)
            * (1.0 - alpha_bar_t / alpha_bar_prev),
            min=0.0,
        ))
        direction = torch.sqrt(torch.clamp(
            1.0 - alpha_bar_prev - sigma.square(), min=0.0,
        )) * eps_pred

        if eta > 0:
            if noise is None:
                noise = torch.randn_like(x_t)
            elif noise.shape != x_t.shape:
                raise ValueError("noise must match x_t shape")
        else:
            noise = torch.zeros_like(x_t)

        x_prev = alpha_bar_prev.sqrt() * x0_pred + direction + sigma * noise
        if not torch.isfinite(x_prev).all():
            raise FloatingPointError("DDIM step produced NaN or Inf")
        return x_prev, x0_pred

    @staticmethod
    def _print_q(name, t):
        v = t.float()
        print(f"  [{name}]  shape={tuple(t.shape)}  "
              f"min={v.min().item():.4f}  max={v.max().item():.4f}  "
              f"mean={v.mean().item():.4f}  std={v.std().item():.4f}")


# ═══════════════════════════════════════════════════════════════════════
# Timestep coefficient extraction
# ═══════════════════════════════════════════════════════════════════════

def extract_by_timestep(values, timesteps, target_shape=None):
    """Gather per-timestep coefficients and reshape for broadcasting.

    Args:
        values:       [T]  float32, pre-computed coefficient buffer
                      (e.g. sqrt_alpha_bars).
        timesteps:    [B]  long, timestep indices in [0, T-1].
        target_shape: optional tuple, e.g. (B, 1, H, W) or
                      [B, 1, Hf, Wf].  If provided, output is
                      reshaped to broadcast with target_shape.

    Returns:
        coeff:  [B, 1, 1, 1] (if no target_shape) or
                [B, 1, 1, 1] (always minimal, broadcasts to any 4-D tensor).
    """
    assert timesteps.dtype in (torch.long, torch.int64), (
        f"timesteps must be long (int64), got {timesteps.dtype}"
    )
    T = values.shape[0]
    assert (timesteps >= 0).all() and (timesteps < T).all(), (
        f"timesteps must be in [0, {T - 1}], "
        f"got [{timesteps.min().item()}, {timesteps.max().item()}]"
    )

    coeff = values[timesteps]                         # [B]
    coeff = coeff.view(-1, 1, 1, 1)                   # [B, 1, 1, 1]
    return coeff


# ═══════════════════════════════════════════════════════════════════════
# Config-driven builder
# ═══════════════════════════════════════════════════════════════════════

def build_residual_diffusion_encoder(cfg):
    """Build a ResidualDiffusionEncoder from a ConfigDict.

    Reads cfg.diffusion_encoder:
        num_timesteps, beta_schedule, beta_start, beta_end,
        prediction_type, debug.

    Args:
        cfg:  ConfigDict.

    Returns:
        ResidualDiffusionEncoder.
    """
    de = cfg.get("diffusion_encoder", {})
    T = de.get("num_timesteps", 1000)
    sched = de.get("beta_schedule", "cosine")
    b_start = de.get("beta_start", 1e-4)
    b_end = de.get("beta_end", 0.02)
    ptype = de.get("prediction_type", "epsilon")
    max_t = de.get("max_timestep", cfg.get("diffusion", {}).get("max_timestep", None))
    debug = de.get("debug", False)

    print(f"[build_encoder] ResidualDiffusionEncoder")
    print(f"  T={T}, schedule={sched}, prediction={ptype}, max_timestep={max_t}")

    return ResidualDiffusionEncoder(
        num_timesteps=T,
        beta_schedule=sched,
        beta_start=b_start,
        beta_end=b_end,
        prediction_type=ptype,
        max_timestep=max_t,
        debug=debug,
    )


# ═══════════════════════════════════════════════════════════════════════
# Self-test
# ═══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("=" * 55)
    print("ResidualDiffusionEncoder — Self Test")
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

    # ── 1. linear schedule shape ───────────────────────────
    print("\n--- Test 1: linear schedule shape [T] ---")
    T = 100
    betas = linear_beta_schedule(T)
    check(betas.shape == (T,), f"linear: shape ({T},) (got {tuple(betas.shape)})")
    check(betas.dtype == torch.float32, "linear: dtype float32")

    # ── 2. cosine schedule shape ───────────────────────────
    print("\n--- Test 2: cosine schedule shape [T] ---")
    betas_c = cosine_beta_schedule(T)
    check(betas_c.shape == (T,), f"cosine: shape ({T},) (got {tuple(betas_c.shape)})")
    check(betas_c.dtype == torch.float32, "cosine: dtype float32")

    # ── 3. betas in (0, 1) ─────────────────────────────────
    print("\n--- Test 3: betas in (0, 1) ---")
    for schedule_name in ["linear", "cosine"]:
        enc = ResidualDiffusionEncoder(num_timesteps=200, beta_schedule=schedule_name)
        b = enc.betas
        check((b > 0).all().item() and (b < 1).all().item(),
              f"{schedule_name}: betas in (0,1) [{b.min():.6f}, {b.max():.6f}]")

    # ── 4. alpha_bars monotonically decreasing ─────────────
    print("\n--- Test 4: alpha_bars monotonically decreasing ---")
    for schedule_name in ["linear", "cosine"]:
        enc = ResidualDiffusionEncoder(num_timesteps=500, beta_schedule=schedule_name)
        ab = enc.alpha_bars
        diffs = ab[1:] - ab[:-1]
        check((diffs <= 0).all().item(),
              f"{schedule_name}: monotonically decreasing "
              f"(max diff={diffs.max():.6f})")

    # ── 5. buffers move with module.to(device) ─────────────
    print("\n--- Test 5: buffers move with module.to(device) ---")
    enc = ResidualDiffusionEncoder(num_timesteps=100)
    # Default is CPU
    check(enc.betas.device.type == "cpu", "default device: cpu")
    # Move to "cpu" explicitly (same logic applies to cuda)
    enc.to("cpu")
    check(enc.alpha_bars.device.type == "cpu", "after to('cpu'): still cpu")
    check(enc.sqrt_alpha_bars.device.type == "cpu",
          "sqrt_alpha_bars on correct device")
    check(enc.sqrt_one_minus_alpha_bars.device.type == "cpu",
          "sqrt_one_minus_alpha_bars on correct device")

    # ── 6. zero learnable parameters ───────────────────────
    print("\n--- Test 6: zero learnable parameters ---")
    enc = ResidualDiffusionEncoder()
    n_params = sum(p.numel() for p in enc.parameters())
    check(n_params == 0, f"0 learnable params (got {n_params})")

    # ── 7. linear: beta_start < beta_end ───────────────────
    print("\n--- Test 7: linear betas increase ---")
    betas_l = linear_beta_schedule(100, beta_start=1e-4, beta_end=0.02)
    check(betas_l[0].item() < betas_l[-1].item(),
          f"linear: beta[0]={betas_l[0]:.6f} < beta[-1]={betas_l[-1]:.6f}")

    # ── 8. cosine: alpha_bar decay ─────────────────────────
    print("\n--- Test 8: cosine alpha_bar bounds ---")
    enc_cos = ResidualDiffusionEncoder(num_timesteps=1000, beta_schedule="cosine")
    ab = enc_cos.alpha_bars
    check(abs(ab[0].item() - 1.0) < 0.01,
          f"cosine: alpha_bar[0] ≈ 1 (got {ab[0].item():.6f})")
    check(ab[-1].item() < 0.01,
          f"cosine: alpha_bar[-1] ≈ 0 (got {ab[-1].item():.6f})")

    # ── 9. debug mode prints ───────────────────────────────
    print("\n--- Test 9: debug mode prints ---")
    enc_dbg = ResidualDiffusionEncoder(num_timesteps=100, beta_schedule="cosine",
                                        debug=True)

    # ── 10. extract_by_timestep shape ──────────────────────
    print("\n--- Test 10: extract_by_timestep shape ---")
    T = 500
    enc10 = ResidualDiffusionEncoder(num_timesteps=T)
    B, Hf, Wf = 2, 64, 128
    t = torch.randint(0, T, (B,))
    coeff = extract_by_timestep(enc10.sqrt_alpha_bars, t)
    check(coeff.shape == (B, 1, 1, 1),
          f"coeff shape ({B},1,1,1) (got {tuple(coeff.shape)})")

    # ── 11. extract_by_timestep broadcast to x0 ────────────
    print("\n--- Test 11: extract_by_timestep broadcast multiply ---")
    x0 = torch.randn(B, 1, Hf, Wf)
    coeff = extract_by_timestep(enc10.sqrt_alpha_bars, t)
    result = coeff * x0
    check(result.shape == (B, 1, Hf, Wf),
          f"broadcast multiply: ({B},1,{Hf},{Wf}) (got {tuple(result.shape)})")
    check(torch.isfinite(result).all(), "broadcast result finite")

    # ── 12. extract_by_timestep correct index ──────────────
    print("\n--- Test 12: extract_by_timestep correct value ---")
    t_known = torch.tensor([0, 1, T - 1], dtype=torch.long)
    coeff = extract_by_timestep(enc10.alpha_bars, t_known)       # [3, 1, 1, 1]
    c0 = coeff[0, 0, 0, 0].item()
    c1 = coeff[1, 0, 0, 0].item()
    cl = coeff[2, 0, 0, 0].item()
    check(abs(c0 - enc10.alpha_bars[0].item()) < 1e-8,
          f"t=0: coeff matches alpha_bar[0] (got {c0:.6f})")
    check(abs(c1 - enc10.alpha_bars[1].item()) < 1e-8,
          f"t=1: coeff matches alpha_bar[1] (got {c1:.6f})")
    check(abs(cl - enc10.alpha_bars[T - 1].item()) < 1e-8,
          f"t=T-1: coeff matches alpha_bar[-1] (got {cl:.6f})")

    # ── 13. extract_by_timestep out-of-range → assert ──────
    print("\n--- Test 13: extract_by_timestep out-of-range → assert ---")
    try:
        extract_by_timestep(enc10.sqrt_alpha_bars, torch.tensor([T]))
        check(False, "should reject t >= T")
    except AssertionError:
        check(True, f"correctly rejects t={T} >= T")

    # ── 14. q_sample shapes ────────────────────────────────
    print("\n--- Test 14: q_sample shapes ---")
    enc14 = ResidualDiffusionEncoder(num_timesteps=1000)
    B, Hf, Wf = 2, 64, 128
    x0 = torch.randn(B, 1, Hf, Wf)
    t = torch.randint(0, 1000, (B,))
    x_t, noise = enc14.q_sample(x0, t)
    check(x_t.shape == (B, 1, Hf, Wf),
          f"x_t ({B},1,{Hf},{Wf}) (got {tuple(x_t.shape)})")
    check(noise.shape == (B, 1, Hf, Wf),
          f"noise ({B},1,{Hf},{Wf}) (got {tuple(noise.shape)})")
    check(torch.isfinite(x_t).all(), "x_t finite")
    check(torch.isfinite(noise).all(), "noise finite")

    # ── 15. q_sample: t=0 → x_t ≈ x0 ───────────────────────
    print("\n--- Test 15: q_sample t=0 → x_t ≈ x0 ---")
    x0_15 = torch.ones(1, 1, 8, 8) * 2.0
    t0 = torch.tensor([0], dtype=torch.long)
    # Use zero noise so we can check the mean coefficient directly
    zero_noise = torch.zeros(1, 1, 8, 8)
    x_t0, _ = enc14.q_sample(x0_15, t0, noise=zero_noise)
    # x_t = sqrt(alpha_bar_0) * x0, which ≈ x0 for both schedules
    diff = (x_t0 - x0_15).abs().max().item()
    # cosine: alpha_bar[0] ≈ 0.9999, max diff ≈ 0.0001 * 2 = 0.0002
    check(diff < 0.01,
          f"t=0 (zero noise): x_t ≈ x0 (max diff={diff:.6f})")

    # ── 16. q_sample: t large → x_t ≠ x0 ───────────────────
    print("\n--- Test 16: q_sample t large → x_t decorrelated ---")
    x0_16 = torch.ones(1, 1, 16, 16) * 3.0
    t_big = torch.tensor([T - 1], dtype=torch.long)
    x_tb, _ = enc14.q_sample(x0_16, t_big)
    # At t=T-1, x_t should be mostly noise, far from x0
    diff_big = (x_tb - x0_16).abs().mean().item()
    check(diff_big > 0.5,
          f"t=T-1: x_t decorrelated from x0 (mean|diff|={diff_big:.4f})")

    # ── 17. q_sample: gradient through x0 ──────────────────
    print("\n--- Test 17: q_sample gradient through x0 ---")
    x0_g = torch.randn(1, 1, 32, 32, requires_grad=True)
    t_g = torch.tensor([42], dtype=torch.long)
    x_t_g, _ = enc14.q_sample(x0_g, t_g)
    loss = x_t_g.mean()
    loss.backward()
    check(x0_g.grad is not None,
          f"x0 has grad (grad_mean={x0_g.grad.mean().item():.6f})")

    # ── 18. q_sample: custom noise ─────────────────────────
    print("\n--- Test 18: q_sample with custom noise ---")
    x0_18 = torch.ones(1, 1, 4, 4) * 5.0
    custom_noise = torch.full((1, 1, 4, 4), 0.5)
    t18 = torch.tensor([0], dtype=torch.long)
    x_t18, noise18 = enc14.q_sample(x0_18, t18, noise=custom_noise)
    check(torch.equal(noise18, custom_noise),
          "custom noise returned unchanged")

    # ── 19. sample_timesteps ────────────────────────────────
    print("\n--- Test 19: sample_timesteps ---")
    enc19 = ResidualDiffusionEncoder(num_timesteps=500)
    ts = enc19.sample_timesteps(64)
    check(ts.shape == (64,), f"shape (64,) (got {tuple(ts.shape)})")
    check(ts.dtype == torch.int64, f"dtype long (got {ts.dtype})")
    check((ts >= 0).all().item() and (ts < 500).all().item(),
          f"all in [0, 499] (got [{ts.min().item()}, {ts.max().item()}])")

    # ── 20. prepare_training_noisy_residual shapes ──────────
    print("\n--- Test 20: prepare_training_noisy_residual shapes ---")
    B, Hf, Wf = 2, 64, 128
    x0 = torch.randn(B, 1, Hf, Wf)
    mask = torch.ones(B, Hf, Wf, dtype=torch.bool)
    out = enc19.prepare_training_noisy_residual(x0, mask)
    check(out["x_t"].shape == (B, 1, Hf, Wf), "x_t shape")
    check(out["noise"].shape == (B, 1, Hf, Wf), "noise shape")
    check(out["timesteps"].shape == (B,), "timesteps shape")
    check(out["valid_mask_low"].shape == (B, 1, Hf, Wf),
          "mask unsqueezed from 3D to 4D")
    check(torch.isfinite(out["x_t"]).all(), "x_t finite")
    check(torch.isfinite(out["noise"]).all(), "noise finite")

    # ── 21. prepare_training_noisy_residual no mask ─────────
    print("\n--- Test 21: prepare_training_noisy_residual (no mask) ---")
    out21 = enc19.prepare_training_noisy_residual(x0)
    check(out21["valid_mask_low"] is None, "valid_mask_low is None")

    # ── 22. predict_x0_from_epsilon — exact recovery ────────
    print("\n--- Test 22: predict_x0_from_epsilon exact recovery ---")
    enc22 = ResidualDiffusionEncoder(num_timesteps=1000)
    B, Hf, Wf = 2, 16, 32
    x0 = torch.randn(B, 1, Hf, Wf)
    t = torch.randint(10, 500, (B,))  # avoid t=0 (trivial)
    noise = torch.randn_like(x0)
    x_t, _ = enc22.q_sample(x0, t, noise=noise)

    # With eps_pred == actual noise, should recover x0 exactly
    x0_pred = enc22.predict_x0_from_epsilon(x_t, t, noise)
    diff = (x0_pred - x0).abs().max().item()
    check(diff < 1e-3,
          f"x0 recovery: max|diff| = {diff:.6f} (should be ~0)")

    # ── 23. predict_x0_from_epsilon — clamp ─────────────────
    print("\n--- Test 23: predict_x0_from_epsilon clamp_output=True ---")
    x0_big = torch.full((B, 1, Hf, Wf), 5.0)
    noise_big = torch.randn_like(x0_big)
    x_t_big, _ = enc22.q_sample(x0_big, t, noise=noise_big)
    x0_pred_big = enc22.predict_x0_from_epsilon(
        x_t_big, t, noise_big, clamp_output=True,
    )
    check((x0_pred_big >= -1.0).all().item() and
          (x0_pred_big <= 1.0).all().item(),
          f"clamped to [-1,1] (got [{x0_pred_big.min():.4f}, {x0_pred_big.max():.4f}])")

    # ── 24. predict_x0_from_epsilon — shape ─────────────────
    print("\n--- Test 24: predict_x0_from_epsilon shape ---")
    check(x0_pred.shape == (B, 1, Hf, Wf),
          f"x0_pred ({B},1,{Hf},{Wf}) (got {tuple(x0_pred.shape)})")

    # ── Summary ─────────────────────────────────────────────
    total = passed + failed
    print(f"\n{'=' * 55}")
    print(f"Results: {passed}/{total} passed")
    if failed:
        print(f"         {failed} FAILED")
    else:
        print("All tests passed.")
    print("=" * 55)
