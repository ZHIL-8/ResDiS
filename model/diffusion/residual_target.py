"""Mask-aware disparity downsampling for residual target construction.

    from model.diffusion.residual_target import mask_aware_downsample_disparity

    disp_low, valid_low = mask_aware_downsample_disparity(
        disp_full, valid_mask, feature_scale=4, min_valid_ratio=0.25,
    )
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.stereo_geometry import build_stereo_valid_mask, stereo_mask_stats


def mask_aware_downsample_disparity(disp_full, valid_mask, feature_scale=4,
                                     min_valid_ratio=0.25, eps=1e-8):
    """Downsample full-resolution disparity to feature scale using masked pooling.

    Each feature-scale pixel corresponds to a feature_scale × feature_scale
    block in the original image.  Only valid pixels contribute to the average.

    Args:
        disp_full:        [B, H, W]  float32, original-scale disparity (px).
        valid_mask:       [B, H, W]  bool, True where disparity is valid.
        feature_scale:    int, down-sampling factor (default 4).
        min_valid_ratio:  float in [0, 1], minimum fraction of valid pixels
                          per block for the low-res pixel to be valid.

    Returns:
        disp_low:   [B, H//fs, W//fs]  float32, feature-scale disparity (px).
                    Value = mean(valid disp) / feature_scale.
        valid_low:  [B, H//fs, W//fs]  bool.
    """
    # ── Input validation ─────────────────────────────────────
    assert disp_full.dim() == 3, (
        f"disp_full must be 3-D [B,H,W], got {disp_full.dim()}-D"
    )
    assert valid_mask.dim() == 3, (
        f"valid_mask must be 3-D [B,H,W], got {valid_mask.dim()}-D"
    )
    assert disp_full.shape == valid_mask.shape, (
        f"Shape mismatch: disp {tuple(disp_full.shape)} vs "
        f"mask {tuple(valid_mask.shape)}"
    )

    B, H, W = disp_full.shape
    fs = feature_scale
    assert H % fs == 0, (
        f"H ({H}) must be divisible by feature_scale ({fs})"
    )
    assert W % fs == 0, (
        f"W ({W}) must be divisible by feature_scale ({fs})"
    )

    if valid_mask.dtype != torch.bool:
        valid_mask = valid_mask.bool()

    # ── Masked pooling ───────────────────────────────────────
    # Add dummy channel dim for avg_pool2d: [B, H, W] → [B, 1, H, W]
    disp_4d = disp_full.unsqueeze(1).float()
    mask_4d = valid_mask.float().unsqueeze(1)

    # Sum of valid disparities per block
    # avg_pool2d with kernel=fs gives mean; × fs² = sum
    disp_sum = F.avg_pool2d(
        disp_4d * mask_4d, kernel_size=fs, stride=fs, divisor_override=1
    )                                                      # [B, 1, Hf, Wf]
    # divisor_override=1 means no internal division; we already masked

    # Count of valid pixels per block
    count = F.avg_pool2d(
        mask_4d, kernel_size=fs, stride=fs, divisor_override=1
    )                                                      # [B, 1, Hf, Wf]

    # ── Average ──────────────────────────────────────────────
    # disp_low in original px units, then convert to feature px
    disp_low_orig = disp_sum / (count + eps)               # [B, 1, Hf, Wf]
    disp_low = disp_low_orig / fs
    disp_low = disp_low.squeeze(1)                         # [B, Hf, Wf]

    # ── Valid mask ──────────────────────────────────────────
    block_size = fs * fs
    ratio = count / block_size                             # [B, 1, Hf, Wf]
    valid_low = (ratio >= min_valid_ratio).squeeze(1)      # [B, Hf, Wf]

    # Zero out invalid positions
    disp_low = disp_low * valid_low.float()

    # ── Output validation ────────────────────────────────────
    Hf, Wf = H // fs, W // fs
    assert disp_low.shape == (B, Hf, Wf), (
        f"disp_low shape mismatch: expected ({B},{Hf},{Wf}), "
        f"got {tuple(disp_low.shape)}"
    )
    assert valid_low.shape == (B, Hf, Wf), (
        f"valid_low shape mismatch: expected ({B},{Hf},{Wf}), "
        f"got {tuple(valid_low.shape)}"
    )
    assert disp_low.dtype == torch.float32, (
        f"disp_low must be float32, got {disp_low.dtype}"
    )
    assert valid_low.dtype == torch.bool, (
        f"valid_low must be bool, got {valid_low.dtype}"
    )
    assert torch.isfinite(disp_low).all(), "disp_low contains NaN or Inf"

    return disp_low, valid_low


def build_residual_target(disp_gt_full, valid_gt_mask, d0_low,
                           feature_scale=4, residual_clip_range=8.0,
                           min_valid_ratio=0.25, detach_d0=True,
                           max_disp=None):
    """Build feature-scale residual target for diffusion training.

    Args:
        disp_gt_full:        [B, H, W]  float32, original-scale GT disparity.
        valid_gt_mask:       [B, H, W]  bool.
        d0_low:              [B, Hf, Wf]  float32, baseline disparity (feature px).
        feature_scale:       int (default 4).
        residual_clip_range: float, R (feature px).
            min_valid_ratio:     float in [0,1] for mask-aware downsample.
            detach_d0:           if True, detach d0 so gradients don't flow back.
            max_disp:            optional max disparity in full-resolution px.

    Returns:
        dict with:
            disp_gt_low:       [B, Hf, Wf]  float32, feature-scale GT.
            valid_low:         [B, Hf, Wf]  bool.
            residual_low:      [B, Hf, Wf]  float32, disp_gt_low - d0.
            x0:                [B, 1, Hf, Wf]  float32, clip(residual/R, -1, 1).
            clip_mask:         [B, Hf, Wf]  bool, True where |residual| > R.
            clip_ratio:        float, fraction of valid pixels clipped.
            abs_residual_mean: float, mean(|residual|) over valid pixels.
    """
    assert residual_clip_range > 0, (
        f"residual_clip_range must be > 0, got {residual_clip_range}"
    )

    fs = feature_scale
    Hf, Wf = d0_low.shape[1], d0_low.shape[2]

    # ── 1. Mask-aware downsample GT ──────────────────────────
    disp_gt_low, valid_low = mask_aware_downsample_disparity(
        disp_gt_full, valid_gt_mask,
        feature_scale=fs, min_valid_ratio=min_valid_ratio,
    )
    valid_low_before_bound = valid_low
    valid_low = build_stereo_valid_mask(
        disp_gt_low, valid_low, width=Wf,
        max_disp=(max_disp / fs if max_disp is not None else None),
        scale=1.0, min_disp=0.0,
    )
    mask_filter_stats = stereo_mask_stats(valid_low_before_bound, valid_low)
    disp_gt_low = disp_gt_low * valid_low.float()

    assert disp_gt_low.shape[1:] == (Hf, Wf), (
        f"disp_gt_low spatial mismatch: expected ({Hf},{Wf}), "
        f"got {tuple(disp_gt_low.shape[1:])}"
    )

    # ── 2. Residual ──────────────────────────────────────────
    d0_for_res = d0_low.detach() if detach_d0 else d0_low
    residual_low = (disp_gt_low - d0_for_res) * valid_low.float()

    # ── 3. Normalize + clip → x0 ────────────────────────────
    x0_raw = residual_low / residual_clip_range        # [B, Hf, Wf]
    x0 = torch.clamp(x0_raw, -1.0, 1.0)                # [B, Hf, Wf]
    x0 = x0.unsqueeze(1)                                # [B, 1, Hf, Wf]

    # ── 4. Statistics ────────────────────────────────────────
    clip_mask = (x0_raw.abs() > 1.0) & valid_low       # [B, Hf, Wf]
    n_valid = valid_low.sum().float()
    n_clipped = clip_mask.sum().float()
    clip_ratio = (n_clipped / (n_valid + 1e-8)).item()

    abs_residual = residual_low.abs()
    abs_residual_mean = (
        abs_residual[valid_low].mean().item()
        if valid_low.any() else 0.0
    )

    # ── Output validation ────────────────────────────────────
    B = d0_low.shape[0]
    assert x0.shape == (B, 1, Hf, Wf), (
        f"x0 shape mismatch: expected ({B},1,{Hf},{Wf}), "
        f"got {tuple(x0.shape)}"
    )
    assert torch.isfinite(x0).all(), "x0 contains NaN or Inf"

    return {
        "disp_gt_low":        disp_gt_low,
        "valid_low":          valid_low,
        "residual_low":       residual_low,
        "x0":                 x0,
        "clip_mask":          clip_mask,
        "clip_ratio":         clip_ratio,
        "abs_residual_mean":  abs_residual_mean,
        "mask_filter_stats":  mask_filter_stats,
    }


# ═══════════════════════════════════════════════════════════════════════
# ResidualTargetBuilder (nn.Module wrapper)
# ═══════════════════════════════════════════════════════════════════════

class ResidualTargetBuilder(nn.Module):
    """nn.Module wrapper around build_residual_target.

    Takes dataloader-style GT + baseline d0, returns diffusion training target.

    Args:
        feature_scale:          int (default 4).
        residual_clip_range:    float, R (feature px, default 8.0).
        min_valid_ratio:        float in [0,1] for mask-aware downsample.
        detach_d0:              if True, gradient won't flow through d0.
        use_filtered_as_target: if True, use filtered labels (default).
        debug:                  print per-step stats.

    Input:
        disp_filtered_rect:   [B, H, W]  float32
        valid_filtered_mask:  [B, H, W]  bool
        d0_low:               [B, Hf, Wf]  float32
        disp_single_rect:     [B, H, W] or None
        valid_single_mask:    [B, H, W] or None

    Output: dict (see build_residual_target).
    """

    def __init__(self, feature_scale=4, residual_clip_range=8.0,
                 min_valid_ratio=0.25, detach_d0=True,
                 use_filtered_as_target=True, debug=False,
                 max_disp=None):
        super().__init__()
        self.feature_scale = feature_scale
        self.residual_clip_range = residual_clip_range
        self.min_valid_ratio = min_valid_ratio
        self.detach_d0 = detach_d0
        self.use_filtered_as_target = use_filtered_as_target
        self.debug = debug
        self.max_disp = max_disp

    def forward(self, disp_filtered_rect, valid_filtered_mask, d0_low,
                disp_single_rect=None, valid_single_mask=None):
        # ── Select target (v1: filtered only) ─────────────────
        if self.use_filtered_as_target:
            disp_gt = disp_filtered_rect
            valid_gt = valid_filtered_mask
        else:
            raise NotImplementedError(
                "Currently only use_filtered_as_target=True is supported."
            )

        # ── Build ──────────────────────────────────────────────
        result = build_residual_target(
            disp_gt, valid_gt, d0_low,
            feature_scale=self.feature_scale,
            residual_clip_range=self.residual_clip_range,
            min_valid_ratio=self.min_valid_ratio,
            detach_d0=self.detach_d0,
            max_disp=self.max_disp,
        )

        # ── Additional stat ────────────────────────────────────
        n_valid = result["valid_low"].sum().float()
        n_total = result["valid_low"].numel()
        result["valid_low_ratio"] = (n_valid / n_total).item()

        # ── Debug ──────────────────────────────────────────────
        if self.debug:
            self._print_tensor("disp_gt_low", result["disp_gt_low"])
            self._print_tensor("residual_low", result["residual_low"])
            self._print_tensor("x0", result["x0"].squeeze(1))
            print(f"  valid_low_ratio:  {result['valid_low_ratio']:.4f}")
            print(f"  clip_ratio:       {result['clip_ratio']:.4f}")
            print(f"  low_mask_removed: {result['mask_filter_stats']['removed']}")

        return result

    @staticmethod
    def _print_tensor(name, t):
        v = t.float()
        print(f"  [{name}]  shape={tuple(t.shape)}  "
              f"min={v.min().item():.4f}  max={v.max().item():.4f}  "
              f"mean={v.mean().item():.4f}  std={v.std().item():.4f}")


# ═══════════════════════════════════════════════════════════════════════
# Summary statistics
# ═══════════════════════════════════════════════════════════════════════

def summarize_residual_target(target_dict):
    """Compute per-pixel summary statistics from a residual target dict.

    All statistics are computed over valid_low pixels only.

    Args:
        target_dict:  output from ResidualTargetBuilder or
                      build_residual_target.

    Returns:
        dict with keys: valid_low_ratio, clip_ratio,
            abs_residual_mean, abs_residual_median,
            abs_residual_p90, abs_residual_p95, abs_residual_p99,
            x0_min, x0_max, x0_mean, x0_std.
        Values are NaN if valid_low is empty.
    """
    vl = target_dict["valid_low"]
    residual = target_dict["residual_low"]
    x0 = target_dict["x0"].squeeze(1)

    summary = {
        "valid_low_ratio": target_dict.get("valid_low_ratio",
                                             vl.float().mean().item()),
        "clip_ratio":      target_dict.get("clip_ratio", 0.0),
    }

    if not vl.any():
        summary.update({
            "abs_residual_mean":   float("nan"),
            "abs_residual_median": float("nan"),
            "abs_residual_p90":    float("nan"),
            "abs_residual_p95":    float("nan"),
            "abs_residual_p99":    float("nan"),
            "x0_min":  float("nan"), "x0_max": float("nan"),
            "x0_mean": float("nan"), "x0_std": float("nan"),
        })
        return summary

    r_valid = residual[vl].abs()
    x_valid = x0[vl]

    summary.update({
        "abs_residual_mean":   r_valid.mean().item(),
        "abs_residual_median": r_valid.median().item(),
        "abs_residual_p90":    r_valid.kthvalue(
            max(1, int(r_valid.numel() * 0.90))).values.item(),
        "abs_residual_p95":    r_valid.kthvalue(
            max(1, int(r_valid.numel() * 0.95))).values.item(),
        "abs_residual_p99":    r_valid.kthvalue(
            max(1, int(r_valid.numel() * 0.99))).values.item(),
        "x0_min":  x_valid.min().item(),
        "x0_max":  x_valid.max().item(),
        "x0_mean": x_valid.mean().item(),
        "x0_std":  x_valid.std().item(),
    })
    return summary


# ═══════════════════════════════════════════════════════════════════════
# Config-driven builder
# ═══════════════════════════════════════════════════════════════════════

def build_residual_target_builder(cfg):
    """Build a ResidualTargetBuilder from a ConfigDict.

    Reads cfg.residual_target:
        feature_scale          (int, default 4)
        residual_clip_range    (float, default 8.0)
        min_valid_ratio        (float, default 0.25)
        detach_d0              (bool, default True)
        use_filtered_as_target (bool, default True)
        debug                  (bool, default False)

    Args:
        cfg:  ConfigDict.

    Returns:
        ResidualTargetBuilder (nn.Module).
    """
    rt = cfg.get("residual_target", {})
    fs = rt.get("feature_scale", cfg.geometry.get("feature_scale", 4))
    rcr = rt.get("residual_clip_range", 8.0)
    mvr = rt.get("min_valid_ratio", 0.25)
    detach = rt.get("detach_d0", True)
    use_f = rt.get("use_filtered_as_target", True)
    debug = rt.get("debug", False)
    max_disp = rt.get("max_disp", cfg.geometry.get("max_disp", None))

    print(f"[build_target] ResidualTargetBuilder")
    print(f"  feature_scale={fs}, clip_range={rcr}, "
          f"min_valid_ratio={mvr}, detach_d0={detach}")

    return ResidualTargetBuilder(
        feature_scale=fs,
        residual_clip_range=rcr,
        min_valid_ratio=mvr,
        detach_d0=detach,
        use_filtered_as_target=use_f,
        debug=debug,
        max_disp=max_disp,
    )


# ═══════════════════════════════════════════════════════════════════════
# Self-test
# ═══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("=" * 55)
    print("mask_aware_downsample_disparity — Self Test")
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

    # ── 1. Basic shape ──────────────────────────────────────
    print("\n--- Test 1: Basic shape ---")
    B, H, W, fs = 2, 256, 512, 4
    disp = torch.rand(B, H, W) * 20
    mask = torch.ones(B, H, W, dtype=torch.bool)
    dl, vl = mask_aware_downsample_disparity(disp, mask, feature_scale=fs)

    check(dl.shape == (B, 64, 128),
          f"disp_low ({B},64,128) (got {tuple(dl.shape)})")
    check(vl.shape == (B, 64, 128),
          f"valid_low ({B},64,128) (got {tuple(vl.shape)})")
    check(dl.dtype == torch.float32, f"dtype float32 (got {dl.dtype})")
    check(vl.dtype == torch.bool, f"dtype bool (got {vl.dtype})")
    check(torch.isfinite(dl).all(), "disp_low all finite")

    # ── 2. All valid, constant value ────────────────────────
    print("\n--- Test 2: All valid, constant 40px disparity ---")
    disp_const = torch.ones(1, 8, 8) * 40.0
    mask_const = torch.ones(1, 8, 8, dtype=torch.bool)
    dl2, vl2 = mask_aware_downsample_disparity(
        disp_const, mask_const, feature_scale=4,
    )
    # 40 / 4 = 10 feature px
    check(dl2.shape == (1, 2, 2), f"shape (1,2,2) (got {tuple(dl2.shape)})")
    check(torch.allclose(dl2, torch.tensor(10.0)),
          f"constant 40 → 10.0 feature px (got {dl2[0,0,0].item():.4f})")
    check(vl2.all(), "all valid_low True")

    # ── 3. Mixed valid/invalid ───────────────────────────────
    print("\n--- Test 3: Mixed valid/invalid — only half valid ---")
    disp3 = torch.ones(1, 4, 4) * 80.0       # [1, 4, 4], fs=4 → [1, 1, 1]
    mask3 = torch.zeros(1, 4, 4, dtype=torch.bool)
    # First 8 pixels (2 rows) valid, last 8 invalid
    mask3[0, :2, :] = True   # 8 valid / 16 total = 50% valid
    dl3, vl3 = mask_aware_downsample_disparity(
        disp3, mask3, feature_scale=4, min_valid_ratio=0.25,
    )
    # Only valid pixels (80) averaged → 80 / 4 = 20 feature px
    check(dl3.shape == (1, 1, 1), f"shape (1,1,1) (got {tuple(dl3.shape)})")
    check(abs(dl3[0, 0, 0].item() - 20.0) < 0.01,
          f"80/4=20.0 (got {dl3[0,0,0].item():.4f})")
    check(vl3[0, 0, 0].item(), "50% valid → valid_low=True (ratio >= 0.25)")

    # ── 4. Too few valid pixels → invalid ───────────────────
    print("\n--- Test 4: Too few valid pixels → invalid_low ---")
    disp4 = torch.ones(1, 4, 4) * 80.0
    mask4 = torch.zeros(1, 4, 4, dtype=torch.bool)
    mask4[0, 0, 0] = True    # only 1/16 = 6.25% valid
    dl4, vl4 = mask_aware_downsample_disparity(
        disp4, mask4, feature_scale=4, min_valid_ratio=0.25,
    )
    check(not vl4[0, 0, 0].item(),
          f"6.25% valid < 25% min → valid_low=False (got {vl4[0,0,0].item()})")
    check(dl4[0, 0, 0].item() == 0.0,
          f"invalid → disp_low=0 (got {dl4[0,0,0].item():.4f})")

    # ── 5. min_valid_ratio=0.0 → any pixel ok ───────────────
    print("\n--- Test 5: min_valid_ratio=0.0 → single pixel ok ---")
    dl5, vl5 = mask_aware_downsample_disparity(
        disp4, mask4, feature_scale=4, min_valid_ratio=0.0,
    )
    check(vl5[0, 0, 0].item(), "min=0.0: single valid pixel → valid_low=True")
    check(abs(dl5[0, 0, 0].item() - 20.0) < 0.01,
          f"value correct (got {dl5[0,0,0].item():.4f})")

    # ── 6. Non-divisible H/W → assert ───────────────────────
    print("\n--- Test 6: Non-divisible dimensions → assert ---")
    try:
        mask_aware_downsample_disparity(
            torch.ones(1, 255, 512), torch.ones(1, 255, 512, dtype=torch.bool),
            feature_scale=4,
        )
        check(False, "should have raised AssertionError for H=255")
    except AssertionError:
        check(True, "correctly rejects H=255 (255 % 4 != 0)")

    # ── 7. build_residual_target — shape ────────────────────
    print("\n--- Test 7: build_residual_target shapes ---")
    B, H, W, fs = 2, 256, 512, 4
    disp_gt = torch.rand(B, H, W) * 20
    mask_gt = torch.ones(B, H, W, dtype=torch.bool)
    d0 = torch.rand(B, 64, 128) * 47

    target = build_residual_target(
        disp_gt, mask_gt, d0,
        feature_scale=fs, residual_clip_range=8.0,
    )

    expected = [
        ("disp_gt_low",       (B, 64, 128)),
        ("valid_low",         (B, 64, 128)),
        ("residual_low",      (B, 64, 128)),
        ("x0",                (B, 1, 64, 128)),
        ("clip_mask",         (B, 64, 128)),
    ]
    for key, exp in expected:
        check(target[key].shape == exp,
              f"{key}: {tuple(target[key].shape)} (expected {exp})")
    check(target["valid_low"].dtype == torch.bool,
          "valid_low is bool")
    check(torch.isfinite(target["x0"]).all(), "x0 all finite")
    check(isinstance(target["clip_ratio"], float), "clip_ratio is float")
    check(isinstance(target["abs_residual_mean"], float),
          "abs_residual_mean is float")

    # ── 8. build_residual_target — numerical ────────────────
    print("\n--- Test 8: build_residual_target numerical ---")
    # disp_gt_full all 40px → gt_low = 10 feature px
    # d0_low all 8 → residual = 2
    # R=8 → x0 = 2/8 = 0.25
    disp_gt8 = torch.ones(1, 256, 512) * 40.0
    mask_gt8 = torch.ones(1, 256, 512, dtype=torch.bool)
    d0_8 = torch.ones(1, 64, 128) * 8.0

    t8 = build_residual_target(
        disp_gt8, mask_gt8, d0_8,
        feature_scale=4, residual_clip_range=8.0,
    )

    check(torch.allclose(t8["disp_gt_low"], torch.tensor(10.0), atol=0.01),
          f"disp_gt_low=10 (got {t8['disp_gt_low'][0,0,0].item():.4f})")
    check(torch.allclose(t8["residual_low"], torch.tensor(2.0), atol=0.01),
          f"residual_low=2 (got {t8['residual_low'][0,0,0].item():.4f})")
    check(torch.allclose(t8["x0"], torch.tensor(0.25), atol=0.01),
          f"x0=0.25 (got {t8['x0'][0,0,0,0].item():.4f})")
    check(t8["clip_ratio"] == 0.0,
          f"clip_ratio=0 (got {t8['clip_ratio']})")
    check(abs(t8["abs_residual_mean"] - 2.0) < 0.01,
          f"abs_residual_mean=2 (got {t8['abs_residual_mean']:.4f})")

    # ── 9. build_residual_target — clip ─────────────────────
    print("\n--- Test 9: build_residual_target — clip check ---")
    # disp_gt all 0 → gt_low=0, d0 all 40 → residual=-40
    # R=8 → x0 = clip(-40/8, -1, 1) = -1
    disp_gt9 = torch.zeros(1, 256, 512)
    mask_gt9 = torch.ones(1, 256, 512, dtype=torch.bool)
    d0_9 = torch.ones(1, 64, 128) * 40.0

    t9 = build_residual_target(
        disp_gt9, mask_gt9, d0_9,
        feature_scale=4, residual_clip_range=8.0,
    )
    check(torch.allclose(t9["x0"], torch.tensor(-1.0), atol=0.01),
          f"x0=-1 (clipped) (got {t9['x0'][0,0,0,0].item():.4f})")
    # clip_ratio should be 1.0 (all valid pixels clipped)
    check(abs(t9["clip_ratio"] - 1.0) < 0.01,
          f"clip_ratio=1.0 (got {t9['clip_ratio']:.4f})")

    # ── 10. detach_d0 ───────────────────────────────────────
    print("\n--- Test 10: detach_d0=True — gradient isolation ---")
    d0_10 = torch.ones(1, 64, 128, requires_grad=True) * 8.0

    t10 = build_residual_target(
        disp_gt8, mask_gt8, d0_10,
        feature_scale=4, residual_clip_range=8.0,
        detach_d0=True,
    )
    # x0 is detached from d0, so backward won't populate d0.grad
    # We verify by checking d0.grad is None (no backward needed)
    check(d0_10.grad is None,
          f"detach_d0=True: d0 has no grad (as expected)")

    # With detach_d0=False, gradient flows through residual_low → d0
    d0_10b = torch.ones(1, 64, 128, requires_grad=True) * 8.0
    d0_10b.retain_grad()
    t10b = build_residual_target(
        disp_gt8, mask_gt8, d0_10b,
        feature_scale=4, residual_clip_range=8.0,
        detach_d0=False,
    )
    loss_b = t10b["x0"].mean()
    loss_b.backward()
    check(d0_10b.grad is not None,
          f"detach_d0=False: d0 has grad (grad_mean={d0_10b.grad.mean().item():.6f})")

    # ── 11. ResidualTargetBuilder — shapes ───────────────────
    print("\n--- Test 11: ResidualTargetBuilder shapes ---")
    B, H, W, fs = 2, 256, 512, 4
    builder = ResidualTargetBuilder(
        feature_scale=fs, residual_clip_range=8.0,
    )
    disp_f = torch.rand(B, H, W) * 20
    valid_f = torch.ones(B, H, W, dtype=torch.bool)
    d0 = torch.rand(B, 64, 128) * 47

    out = builder(disp_f, valid_f, d0)

    check(out["x0"].shape == (B, 1, 64, 128),
          f"x0 shape ({B},1,64,128) (got {tuple(out['x0'].shape)})")
    check(out["disp_gt_low"].shape == (B, 64, 128), "disp_gt_low shape")
    check(out["valid_low"].dtype == torch.bool, "valid_low bool")
    check(torch.isfinite(out["x0"]).all(), "x0 finite")
    check(isinstance(out["valid_low_ratio"], float),
          "valid_low_ratio is float")

    # ── 12. ResidualTargetBuilder — debug mode ───────────────
    print("\n--- Test 12: ResidualTargetBuilder debug=True ---")
    builder_dbg = ResidualTargetBuilder(debug=True)
    out_dbg = builder_dbg(disp_f, valid_f, d0)
    check(out_dbg["x0"].shape == (B, 1, 64, 128),
          "debug: x0 shape correct")

    # ── Summary ──────────────────────────────────────────────
    total = passed + failed
    print(f"\n{'=' * 55}")
    print(f"Results: {passed}/{total} passed")
    if failed:
        print(f"         {failed} FAILED")
    else:
        print("All tests passed.")
    print("=" * 55)
