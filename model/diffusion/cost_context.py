"""Cost probability statistics and feature projection for diffusion conditioning.

    from model.diffusion.cost_context import (
        compute_probability_statistics,
        normalize_probability_statistics,
        FeatureContextProjection,
    )
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════════════
# Norm helper (2D)
# ═══════════════════════════════════════════════════════════════════════

def _make_norm2d(channels, norm_type):
    if norm_type == "bn":
        return nn.BatchNorm2d(channels)
    elif norm_type == "gn":
        num_groups = min(channels // 4, 8) if channels >= 4 else 1
        return nn.GroupNorm(num_groups=num_groups, num_channels=channels)
    else:
        raise ValueError(f"Unknown norm_type: {norm_type}.  Use 'bn' or 'gn'.")


def compute_probability_statistics(prob, eps=1e-8):
    """Compute per-pixel statistics from a disparity probability distribution.

    Args:
        prob:  [B, D, Hf, Wf]  softmax(-cost) probabilities, sum_d prob = 1.
        eps:   small value to avoid log(0).

    Returns:
        dict with keys:
            expected_disp       [B, 1, Hf, Wf]  Σ p_d · d
            variance            [B, 1, Hf, Wf]  Σ p_d · (d - μ)²
            entropy             [B, 1, Hf, Wf]  -Σ p_d · log(p_d)
            max_prob            [B, 1, Hf, Wf]  max_d p_d
            argmax_disp         [B, 1, Hf, Wf]  argmax_d p_d (float)
            top1_top2_margin    [B, 1, Hf, Wf]  p_max - p_second
    """
    # ── Input validation ───────────────────────────────────────
    assert prob.dim() == 4, (
        f"prob must be 4-D [B,D,H,W], got {prob.dim()}-D"
    )
    B, D, H, W = prob.shape

    # Prob sum check (warning, not crash)
    prob_sum = prob.sum(dim=1)                  # [B, H, W]
    max_dev = (prob_sum - 1.0).abs().max().item()
    if max_dev > 1e-3:
        print(f"[WARNING] compute_probability_statistics: "
              f"prob.sum(dim=1) deviates from 1 by up to {max_dev:.2e}. "
              f"Continuing anyway — check input.")

    # ── Disparity candidates: [1, D, 1, 1] ─────────────────────
    d_vals = torch.arange(D, dtype=prob.dtype, device=prob.device)
    d_vals = d_vals.view(1, D, 1, 1)           # [1, D, 1, 1]

    # ── Expected disparity: Σ p_d · d ──────────────────────────
    expected_disp = (prob * d_vals).sum(dim=1, keepdim=True)   # [B, 1, H, W]

    # ── Variance: Σ p_d · (d - μ)² ─────────────────────────────
    diff = d_vals - expected_disp                               # [1, D, H, W]
    variance = (prob * diff.pow(2)).sum(dim=1, keepdim=True)    # [B, 1, H, W]

    # ── Entropy: -Σ p_d · log(p_d) ─────────────────────────────
    entropy = -(prob * torch.log(prob + eps)).sum(dim=1, keepdim=True)  # [B, 1, H, W]

    # ── Max prob & argmax ──────────────────────────────────────
    max_prob, argmax_idx = prob.max(dim=1)       # [B, H, W] each
    max_prob = max_prob.unsqueeze(1)              # [B, 1, H, W]
    argmax_disp = argmax_idx.float().unsqueeze(1) # [B, 1, H, W]

    # ── Top1-Top2 margin ───────────────────────────────────────
    # Get top-2 values along disparity dim
    top2_vals, _ = torch.topk(prob, k=2, dim=1)  # [B, 2, H, W]
    top1 = top2_vals[:, 0:1, :, :]                # [B, 1, H, W]
    top2 = top2_vals[:, 1:2, :, :]                # [B, 1, H, W]
    top1_top2_margin = top1 - top2                # [B, 1, H, W]

    # ── Assemble ───────────────────────────────────────────────
    stats = {
        "expected_disp":    expected_disp,
        "variance":         variance,
        "entropy":          entropy,
        "max_prob":         max_prob,
        "argmax_disp":      argmax_disp,
        "top1_top2_margin": top1_top2_margin,
    }

    # ── Output validation ──────────────────────────────────────
    for name, t in stats.items():
        assert t.shape == (B, 1, H, W), (
            f"{name}: expected ({B},1,{H},{W}), got {tuple(t.shape)}"
        )
        assert torch.isfinite(t).all(), (
            f"{name} contains NaN or Inf"
        )

    return stats


def normalize_probability_statistics(stats, max_disp_feat, eps=1e-8):
    """Normalize raw probability statistics to roughly [0, 1] range.

    Intended for use as condition channels in a denoiser.

    Args:
        stats:          dict from compute_probability_statistics().
        max_disp_feat:  D = max_disp // feature_scale.

    Returns:
        dict with keys:
            expected_disp_norm   [B, 1, H, W]  = expected_disp / (D - 1)
            argmax_disp_norm     [B, 1, H, W]  = argmax_disp / (D - 1)
            variance_norm        [B, 1, H, W]  = variance / (D - 1)²
            entropy_norm         [B, 1, H, W]  = entropy / log(D)
            max_prob             [B, 1, H, W]  (unchanged, already [0, 1])
            top1_top2_margin     [B, 1, H, W]  (unchanged, already [0, 1])
    """
    import math

    D = max_disp_feat
    log_D = math.log(D) if D > 1 else 1.0
    denom_disp = max(D - 1, 1)
    denom_var = denom_disp * denom_disp

    expected_disp_norm = stats["expected_disp"] / denom_disp
    argmax_disp_norm = stats["argmax_disp"] / denom_disp
    variance_norm = stats["variance"] / denom_var
    entropy_norm = stats["entropy"] / log_D

    normalized = {
        "expected_disp_norm":   expected_disp_norm,
        "argmax_disp_norm":     argmax_disp_norm,
        "variance_norm":        variance_norm,
        "entropy_norm":         entropy_norm,
        "max_prob":             stats["max_prob"],          # already [0, 1]
        "top1_top2_margin":     stats["top1_top2_margin"],  # already [0, 1]
    }

    # Validate
    B = stats["expected_disp"].shape[0]
    H = stats["expected_disp"].shape[2]
    W = stats["expected_disp"].shape[3]
    for name, t in normalized.items():
        assert t.shape == (B, 1, H, W), (
            f"{name}: expected ({B},1,{H},{W}), got {tuple(t.shape)}"
        )
        assert torch.isfinite(t).all(), f"{name} contains NaN or Inf"

    return normalized


# ═══════════════════════════════════════════════════════════════════════
# FeatureProjection
# ═══════════════════════════════════════════════════════════════════════

class FeatureContextProjection(nn.Module):
    """Project left feature map to a compact context for the denoiser.

    F_L [B, 64, Hf, Wf]  →  F_ctx [B, out_channels, Hf, Wf]

    1x1 conv (channel reduction) → Norm → ReLU →
    3x3 conv (spatial blending)  → Norm → ReLU

    Args:
        in_channels:   input channels (64 from ResNet34 fusion).
        out_channels:  output context channels (default 16).
        norm_type:     "gn" (GroupNorm) or "bn" (BatchNorm3d→2d analog).
    """

    def __init__(self, in_channels=64, out_channels=16, norm_type="gn"):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.norm1 = _make_norm2d(out_channels, norm_type)
        self.act1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               padding=1, bias=False)
        self.norm2 = _make_norm2d(out_channels, norm_type)
        self.act2 = nn.ReLU(inplace=True)

    def forward(self, F_L):
        """Project left features.

        Args:
            F_L:  [B, in_channels, Hf, Wf]

        Returns:
            F_ctx:  [B, out_channels, Hf, Wf]
        """
        assert F_L.dim() == 4, (
            f"F_L must be 4-D [B,C,H,W], got {F_L.dim()}-D"
        )
        B, C, H, W = F_L.shape
        assert C == self.in_channels, (
            f"Expected {self.in_channels} input channels, got {C}"
        )

        x = self.act1(self.norm1(self.conv1(F_L)))
        x = self.act2(self.norm2(self.conv2(x)))

        assert x.shape == (B, self.out_channels, H, W), (
            f"Output shape mismatch: expected ({B},{self.out_channels},{H},{W}), "
            f"got {tuple(x.shape)}"
        )
        return x


# ═══════════════════════════════════════════════════════════════════════
# CostContextBuilder
# ═══════════════════════════════════════════════════════════════════════

class CostContextBuilder(nn.Module):
    """Build 2D context feature for a residual diffusion denoiser.

    Combines:
        A. cost probability statistics (6 ch)
        B. d0_low normalized (1 ch)
        C. projected F_L (feature_context_channels, default 16)

    Total: C_ctx = 6 + 1 + feature_context_channels = 23 (default)

    Args:
        feature_channels:         F_L input channels (64, from ResNet).
        feature_context_channels: output channels from FeatureContextProjection.
        norm_type:                "gn" or "bn".
        use_probability_stats:    include cost prob statistics (default True).
        use_disp_context:         include normalized d0 (default True).
        use_feature_context:      include projected F_L (default True).
        debug:                    print per-component shapes / stats.

    Input:
        prob:      [B, D, Hf, Wf]
        disp_low:  [B, Hf, Wf]
        F_L:       [B, feature_channels, Hf, Wf]

    Output:
        context:  [B, C_ctx, Hf, Wf]
    """

    def __init__(self, feature_channels=64, feature_context_channels=16,
                 norm_type="gn", use_probability_stats=True,
                 use_disp_context=True, use_feature_context=True,
                 debug=False):
        super().__init__()
        self.feature_channels = feature_channels
        self.feature_context_channels = feature_context_channels
        self.norm_type = norm_type
        self.use_probability_stats = use_probability_stats
        self.use_disp_context = use_disp_context
        self.use_feature_context = use_feature_context
        self.debug = debug

        # Compute C_ctx
        self.C_ctx = 0
        if use_probability_stats:
            self.C_ctx += 6   # expected_disp_norm, argmax_disp_norm, variance_norm,
                              # entropy_norm, max_prob, top1_top2_margin
        if use_disp_context:
            self.C_ctx += 1   # d0_low_norm
        if use_feature_context:
            self.C_ctx += feature_context_channels

        assert self.C_ctx > 0, (
            "At least one context component must be enabled."
        )

        # Sub-modules
        if use_feature_context:
            self.feature_proj = FeatureContextProjection(
                in_channels=feature_channels,
                out_channels=feature_context_channels,
                norm_type=norm_type,
            )

    def forward(self, prob, disp_low, F_L):
        # ── Input validation ──────────────────────────────────
        assert prob.dim() == 4, (
            f"prob must be 4-D [B,D,H,W], got {prob.dim()}-D"
        )
        assert disp_low.dim() == 3, (
            f"disp_low must be 3-D [B,H,W], got {disp_low.dim()}-D"
        )
        assert F_L.dim() == 4, (
            f"F_L must be 4-D [B,C,H,W], got {F_L.dim()}-D"
        )

        B, D, Hf, Wf = prob.shape
        assert disp_low.shape == (B, Hf, Wf), (
            f"disp_low shape mismatch: expected ({B},{Hf},{Wf}), "
            f"got {tuple(disp_low.shape)}"
        )
        assert F_L.shape[0] == B and F_L.shape[2:] == (Hf, Wf), (
            f"F_L spatial mismatch: expected ({B},*,{Hf},{Wf}), "
            f"got {tuple(F_L.shape)}"
        )

        components = []

        # ── A. Probability statistics (6 ch) ──────────────────
        if self.use_probability_stats:
            raw_stats = compute_probability_statistics(prob)
            norm_stats = normalize_probability_statistics(raw_stats, D)
            prob_feats = torch.cat([
                norm_stats["expected_disp_norm"],
                norm_stats["argmax_disp_norm"],
                norm_stats["variance_norm"],
                norm_stats["entropy_norm"],
                norm_stats["max_prob"],
                norm_stats["top1_top2_margin"],
            ], dim=1)                                     # [B, 6, Hf, Wf]
            components.append(prob_feats)

            if self.debug:
                self._print_tensor("prob_stats", prob_feats)

        # ── B. d0 normalized (1 ch) ──────────────────────────
        if self.use_disp_context:
            denom = max(D - 1, 1)
            d0_norm = disp_low.unsqueeze(1) / denom        # [B, 1, Hf, Wf]
            components.append(d0_norm)

            if self.debug:
                self._print_tensor("d0_norm", d0_norm)

        # ── C. Projected F_L (C_feat ch) ─────────────────────
        if self.use_feature_context:
            F_ctx = self.feature_proj(F_L)                 # [B, C_feat, Hf, Wf]
            components.append(F_ctx)

            if self.debug:
                self._print_tensor("F_ctx", F_ctx)

        # ── Concat ────────────────────────────────────────────
        context = torch.cat(components, dim=1)              # [B, C_ctx, Hf, Wf]

        if self.debug:
            self._print_tensor("context", context)

        assert context.shape == (B, self.C_ctx, Hf, Wf), (
            f"context shape mismatch: expected ({B},{self.C_ctx},{Hf},{Wf}), "
            f"got {tuple(context.shape)}"
        )
        assert torch.isfinite(context).all(), "context contains NaN or Inf"

        return context

    @staticmethod
    def _print_tensor(name, t):
        v = t.float()
        print(f"  [{name}]  shape={tuple(t.shape)}  "
              f"min={v.min().item():.4f}  max={v.max().item():.4f}  "
              f"mean={v.mean().item():.4f}  std={v.std().item():.4f}")


# ═══════════════════════════════════════════════════════════════════════
# Self-test
# ═══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("=" * 55)
    print("compute_probability_statistics — Self Test")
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

    # ── 1. Basic shapes ────────────────────────────────────────
    print("\n--- Test 1: Basic shapes ---")
    B, D, H, W = 2, 48, 64, 128
    prob = F.softmax(torch.randn(B, D, H, W), dim=1)
    stats = compute_probability_statistics(prob)

    for key in ["expected_disp", "variance", "entropy",
                "max_prob", "argmax_disp", "top1_top2_margin"]:
        check(stats[key].shape == (B, 1, H, W),
              f"{key}: shape ({B},1,{H},{W})")
    check(len(stats) == 6, f"6 statistics (got {len(stats)})")

    # ── 2. All finite ──────────────────────────────────────────
    print("\n--- Test 2: All finite ---")
    all_ok = all(torch.isfinite(t).all() for t in stats.values())
    check(all_ok, "all statistics finite")

    # ── 3. Value range checks ──────────────────────────────────
    print("\n--- Test 3: Value range checks ---")
    check((stats["entropy"] >= 0).all().item(),
          f"entropy >= 0  (min={stats['entropy'].min().item():.4f})")
    check((stats["max_prob"] >= 0).all().item() and
          (stats["max_prob"] <= 1).all().item(),
          f"max_prob in [0,1]  ({stats['max_prob'].min():.3f}, "
          f"{stats['max_prob'].max():.3f})")
    check((stats["top1_top2_margin"] >= 0).all().item(),
          f"top1_top2_margin >= 0  (min={stats['top1_top2_margin'].min().item():.4f})")
    check((stats["expected_disp"] >= 0).all().item() and
          (stats["expected_disp"] <= D - 1).all().item(),
          f"expected_disp in [0,{D-1}]  "
          f"({stats['expected_disp'].min():.2f}, {stats['expected_disp'].max():.2f})")
    check((stats["argmax_disp"] >= 0).all().item() and
          (stats["argmax_disp"] <= D - 1).all().item(),
          f"argmax_disp in [0,{D-1}]  "
          f"({stats['argmax_disp'].min():.0f}, {stats['argmax_disp'].max():.0f})")

    # ── 4. One-hot (peaked) distribution ───────────────────────
    print("\n--- Test 4: One-hot (peaked) distribution ---")
    onehot = torch.zeros(1, D, 1, 1)
    onehot[0, 12, 0, 0] = 1.0
    s_peak = compute_probability_statistics(onehot)

    check(abs(s_peak["entropy"].item()) < 1e-6,
          f"one-hot entropy ~ 0 (got {s_peak['entropy'].item():.2e})")
    check(abs(s_peak["variance"].item()) < 1e-6,
          f"one-hot variance ~ 0 (got {s_peak['variance'].item():.2e})")
    check(abs(s_peak["max_prob"].item() - 1.0) < 1e-6,
          f"one-hot max_prob = 1 (got {s_peak['max_prob'].item():.4f})")
    check(abs(s_peak["top1_top2_margin"].item() - 1.0) < 1e-6,
          f"one-hot margin = 1 (got {s_peak['top1_top2_margin'].item():.4f})")

    # ── 5. Uniform distribution ────────────────────────────────
    print("\n--- Test 5: Uniform distribution ---")
    uniform = torch.ones(1, D, 1, 1) / D
    s_unif = compute_probability_statistics(uniform)

    import math
    expected_entropy = math.log(D)
    check(abs(s_unif["entropy"].item() - expected_entropy) < 0.01,
          f"uniform entropy ~ log({D})={expected_entropy:.4f} "
          f"(got {s_unif['entropy'].item():.4f})")
    check(abs(s_unif["max_prob"].item() - 1.0 / D) < 0.01,
          f"uniform max_prob ~ 1/{D} (got {s_unif['max_prob'].item():.4f})")
    check(s_unif["top1_top2_margin"].item() < 1e-5,
          f"uniform margin ~ 0 (got {s_unif['top1_top2_margin'].item():.2e})")

    # ── 6. warn on prob not summing to 1 ───────────────────────
    print("\n--- Test 6: Warn on prob not summing to 1 ---")
    bad_prob = torch.rand(B, D, H, W).clamp(0.01, 0.99)
    # Don't normalize — sums will not be 1
    s_bad = compute_probability_statistics(bad_prob)
    # Should still work (no crash), just warned
    check(all(torch.isfinite(t).all() for t in s_bad.values()),
          "bad prob: all outputs still finite (graceful degradation)")

    # ── 7. Backward ────────────────────────────────────────────
    print("\n--- Test 7: Backward through statistics ---")
    logits_g = torch.randn(1, D, 16, 32, requires_grad=True)
    prob_g = F.softmax(logits_g, dim=1)
    s_g = compute_probability_statistics(prob_g)
    loss = sum(t.sum() for t in s_g.values())
    loss.backward()
    check(logits_g.grad is not None, "backward OK — logits has grad")

    # ── 8. Normalize — shapes ──────────────────────────────────
    print("\n--- Test 8: normalize_probability_statistics — shapes ---")
    prob_n = F.softmax(torch.randn(2, D, 32, 64), dim=1)
    s_n = compute_probability_statistics(prob_n)
    norm = normalize_probability_statistics(s_n, max_disp_feat=D)

    for key in ["expected_disp_norm", "argmax_disp_norm",
                "variance_norm", "entropy_norm",
                "max_prob", "top1_top2_margin"]:
        check(norm[key].shape == (2, 1, 32, 64),
              f"{key}: shape (2,1,32,64)")
    check(len(norm) == 6, f"6 normalized stats (got {len(norm)})")
    check(all(torch.isfinite(t).all() for t in norm.values()),
          "all normalized stats finite")

    # ── 9. Normalize — value ranges ────────────────────────────
    print("\n--- Test 9: normalize — value ranges ---")
    check((norm["expected_disp_norm"] >= 0).all().item() and
          (norm["expected_disp_norm"] <= 1).all().item(),
          f"expected_disp_norm in [0,1] "
          f"({norm['expected_disp_norm'].min():.3f}, {norm['expected_disp_norm'].max():.3f})")
    check((norm["argmax_disp_norm"] >= 0).all().item() and
          (norm["argmax_disp_norm"] <= 1).all().item(),
          f"argmax_disp_norm in [0,1]")
    check((norm["entropy_norm"] >= 0).all().item() and
          (norm["entropy_norm"].max().item() < 1.1),
          f"entropy_norm roughly in [0,1] "
          f"({norm['entropy_norm'].min():.3f}, {norm['entropy_norm'].max():.3f})")
    check((norm["max_prob"] >= 0).all().item() and
          (norm["max_prob"] <= 1).all().item(),
          f"max_prob in [0,1] (unchanged)")
    check((norm["top1_top2_margin"] >= 0).all().item() and
          (norm["top1_top2_margin"] <= 1).all().item(),
          f"top1_top2_margin in [0,1] (unchanged)")

    # ── 10. Normalize — one-hot → exact values ─────────────────
    print("\n--- Test 10: normalize — one-hot → exact ---")
    onehot_n = torch.zeros(1, D, 1, 1)
    onehot_n[0, 12, 0, 0] = 1.0
    s_oh = compute_probability_statistics(onehot_n)
    n_oh = normalize_probability_statistics(s_oh, max_disp_feat=D)

    expected_norm_disp = 12.0 / (D - 1)
    check(abs(n_oh["expected_disp_norm"].item() - expected_norm_disp) < 1e-6,
          f"one-hot expected_disp_norm = {expected_norm_disp:.4f} "
          f"(got {n_oh['expected_disp_norm'].item():.4f})")
    check(abs(n_oh["variance_norm"].item()) < 1e-6,
          f"one-hot variance_norm ~ 0 (got {n_oh['variance_norm'].item():.2e})")
    check(abs(n_oh["entropy_norm"].item()) < 1e-6,
          f"one-hot entropy_norm ~ 0 (got {n_oh['entropy_norm'].item():.2e})")

    # uniform
    uniform_n = torch.ones(1, D, 1, 1) / D
    s_u = compute_probability_statistics(uniform_n)
    n_u = normalize_probability_statistics(s_u, max_disp_feat=D)
    check(abs(n_u["entropy_norm"].item() - 1.0) < 0.01,
          f"uniform entropy_norm ~ 1 (got {n_u['entropy_norm'].item():.4f})")

    # ── 11. FeatureContextProjection — shapes ─────────────────
    print("\n--- Test 11: FeatureContextProjection shapes ---")
    proj = FeatureContextProjection(in_channels=64, out_channels=16, norm_type="gn")
    F_L = torch.randn(2, 64, 64, 128)
    F_ctx = proj(F_L)
    check(F_ctx.shape == (2, 16, 64, 128),
          f"F_ctx shape (2,16,64,128) (got {tuple(F_ctx.shape)})")
    check(torch.isfinite(F_ctx).all(), "F_ctx all finite")

    n_p = sum(p.numel() for p in proj.parameters())
    print(f"  FeatureContextProjection params: {n_p:,}")
    check(n_p < 5000, f"lightweight: {n_p:,} < 5000")

    # ── 12. FeatureContextProjection — backward ───────────────
    print("\n--- Test 12: FeatureContextProjection backward ---")
    loss_p = F_ctx.mean()
    loss_p.backward()
    grad_ok = all(p.grad is not None for p in proj.parameters())
    check(grad_ok, "backward OK — all params have grad")

    # ── 13. FeatureContextProjection — norm_type="bn" ─────────
    print("\n--- Test 13: FeatureContextProjection norm_type='bn' ---")
    proj_bn = FeatureContextProjection(in_channels=64, out_channels=16, norm_type="bn")
    out_bn = proj_bn(torch.randn(4, 64, 32, 48))
    check(out_bn.shape == (4, 16, 32, 48),
          f"BN: shape (4,16,32,48) (got {tuple(out_bn.shape)})")
    check(torch.isfinite(out_bn).all(), "BN: all finite")

    # ── 14. CostContextBuilder — full default ─────────────────
    print("\n--- Test 14: CostContextBuilder — full (C_ctx=23) ---")
    B2, D2, H2, W2 = 2, 48, 64, 128
    prob14 = F.softmax(torch.randn(B2, D2, H2, W2), dim=1)
    disp14 = torch.rand(B2, H2, W2) * (D2 - 1)
    F_L14 = torch.randn(B2, 64, H2, W2)

    builder = CostContextBuilder(
        feature_channels=64, feature_context_channels=16,
        norm_type="gn", debug=False,
    )
    ctx = builder(prob14, disp14, F_L14)

    expected_C = 6 + 1 + 16  # 23
    check(ctx.shape == (B2, expected_C, H2, W2),
          f"context shape ({B2},{expected_C},{H2},{W2}) (got {tuple(ctx.shape)})")
    check(torch.isfinite(ctx).all(), "context all finite")

    n_p = sum(p.numel() for p in builder.parameters())
    print(f"  CostContextBuilder params: {n_p:,}")

    # ── 15. CostContextBuilder — backward ────────────────────
    print("\n--- Test 15: CostContextBuilder backward ---")
    cost_g = torch.randn(B2, D2, H2, W2, requires_grad=True)
    prob_g = F.softmax(cost_g, dim=1)
    F_L_g = torch.randn(B2, 64, H2, W2, requires_grad=True)

    builder2 = CostContextBuilder(norm_type="gn")
    ctx2 = builder2(prob_g, disp14, F_L_g)
    loss15 = ctx2.mean()
    loss15.backward()
    check(cost_g.grad is not None, "backward: cost has grad")
    check(F_L_g.grad is not None, "backward: F_L has grad")

    # ── 16. CostContextBuilder — debug mode ──────────────────
    print("\n--- Test 16: CostContextBuilder debug=True ---")
    builder_dbg = CostContextBuilder(
        feature_channels=64, feature_context_channels=16,
        norm_type="gn", debug=True,
    )
    ctx_dbg = builder_dbg(
        F.softmax(torch.randn(1, 24, 16, 32), dim=1),
        torch.rand(1, 16, 32) * 23,
        torch.randn(1, 64, 16, 32),
    )
    expected_dbg = 6 + 1 + 16  # 23
    check(ctx_dbg.shape == (1, expected_dbg, 16, 32),
          f"debug: shape (1,{expected_dbg},16,32)")

    # debug=False output matches (same inputs + same builder)
    torch.manual_seed(42)
    p_dbg = F.softmax(torch.randn(1, 24, 16, 32), dim=1)
    d_dbg = torch.rand(1, 16, 32) * 23
    f_dbg = torch.randn(1, 64, 16, 32)

    shared_builder = CostContextBuilder(norm_type="gn", debug=False)
    with torch.no_grad():
        ctx_no_dbg = shared_builder(p_dbg, d_dbg, f_dbg)

    shared_builder.debug = True
    ctx_with_dbg = shared_builder(p_dbg, d_dbg, f_dbg)
    shared_builder.debug = False
    check(torch.allclose(ctx_no_dbg, ctx_with_dbg, atol=1e-6),
          "debug=True produces same output as debug=False")

    # ── 17. CostContextBuilder — no feature context ──────────
    print("\n--- Test 17: CostContextBuilder — no feature context (C_ctx=7) ---")
    builder_nf = CostContextBuilder(
        use_feature_context=False, norm_type="gn",
    )
    ctx_nf = builder_nf(prob14, disp14, F_L14)
    check(ctx_nf.shape == (B2, 7, H2, W2),
          f"C_ctx=7 (6 stats + 1 d0) (got {tuple(ctx_nf.shape)})")
    check(torch.isfinite(ctx_nf).all(), "no-F all finite")

    # ── 18. CostContextBuilder — stats only (C_ctx=6) ────────
    print("\n--- Test 18: CostContextBuilder — stats only (C_ctx=6) ---")
    builder_ns = CostContextBuilder(
        use_disp_context=False, use_feature_context=False,
        norm_type="gn",
    )
    ctx_ns = builder_ns(prob14, disp14, F_L14)
    check(ctx_ns.shape == (B2, 6, H2, W2),
          f"C_ctx=6 (got {tuple(ctx_ns.shape)})")
    check(torch.isfinite(ctx_ns).all(), "stats-only all finite")

    # ── Summary ────────────────────────────────────────────────
    total = passed + failed
    print(f"\n{'=' * 55}")
    print(f"Results: {passed}/{total} passed")
    if failed:
        print(f"         {failed} FAILED")
    else:
        print("All tests passed.")
    print("=" * 55)
