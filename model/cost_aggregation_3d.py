"""3D hourglass cost aggregation for GWC volume.

Contains:
    - CostAggregation3D: 3D hourglass (stem → hourglass → cost_head).
    - Single3DHourglass: encoder-decoder with skip connections.
    - ConvNormReLU3D, ResidualBlock3D, DownsampleBlock3D, UpsampleBlock3D:
      building blocks.

No softmax, no soft-argmin, no loss, no diffusion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════════════
# Norm helper
# ═══════════════════════════════════════════════════════════════════════

def _make_norm3d(channels, norm_type):
    if norm_type == "bn":
        return nn.BatchNorm3d(channels)
    elif norm_type == "gn":
        num_groups = min(channels // 4, 8) if channels >= 4 else 1
        return nn.GroupNorm(num_groups=num_groups, num_channels=channels)
    else:
        raise ValueError(f"Unknown norm_type: {norm_type}.  Use 'bn' or 'gn'.")


# ═══════════════════════════════════════════════════════════════════════
# 1. ConvNormReLU3D
# ═══════════════════════════════════════════════════════════════════════

class ConvNormReLU3D(nn.Sequential):
    """Conv3d → Norm → ReLU.

    Args:
        in_channels:  input channels.
        out_channels: output channels.
        kernel_size:  default 3.
        stride:       default 1.
        padding:      default 1.
        norm_type:    "bn" (BatchNorm3d) or "gn" (GroupNorm).
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, norm_type="gn"):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=padding, bias=False)
        self.norm = _make_norm3d(out_channels, norm_type)
        self.act = nn.ReLU(inplace=True)


# ═══════════════════════════════════════════════════════════════════════
# 2. ResidualBlock3D
# ═══════════════════════════════════════════════════════════════════════

class ResidualBlock3D(nn.Module):
    """Two ConvNormReLU3D blocks with residual connection.

    If C_in != C_out, the shortcut is projected with a 1×1×1 Conv3d.

    Args:
        in_channels:  input channels.
        out_channels: output channels.
        stride:       stride for the first conv (default 1).
        norm_type:    "bn" or "gn".

    Input / Output:  [B, C, D, H, W]
    """

    def __init__(self, in_channels, out_channels, stride=1, norm_type="gn"):
        super().__init__()
        self.conv1 = ConvNormReLU3D(in_channels, out_channels, kernel_size=3,
                                     stride=stride, padding=1, norm_type=norm_type)
        self.conv2 = ConvNormReLU3D(out_channels, out_channels, kernel_size=3,
                                     stride=1, padding=1, norm_type=norm_type)

        self.use_projection = (in_channels != out_channels) or (stride != 1)
        if self.use_projection:
            self.shortcut = nn.Conv3d(in_channels, out_channels, kernel_size=1,
                                      stride=stride, bias=False)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out = out + self.shortcut(x)
        return out


# ═══════════════════════════════════════════════════════════════════════
# 3. DownsampleBlock3D
# ═══════════════════════════════════════════════════════════════════════

class DownsampleBlock3D(nn.Module):
    """Downsample with stride-2 Conv3d followed by a ResidualBlock3D.

    Input:   [B, C_in,  D,    H,    W   ]
    Output:  [B, C_out, D//2, H//2, W//2]

    Args:
        in_channels:  input channels.
        out_channels: output channels.
        norm_type:    "bn" or "gn".
    """

    def __init__(self, in_channels, out_channels, norm_type="gn"):
        super().__init__()
        self.down_conv = ConvNormReLU3D(in_channels, out_channels,
                                         kernel_size=3, stride=2, padding=1,
                                         norm_type=norm_type)
        self.residual = ResidualBlock3D(out_channels, out_channels,
                                         stride=1, norm_type=norm_type)

    def forward(self, x):
        x = self.down_conv(x)
        x = self.residual(x)
        return x


# ═══════════════════════════════════════════════════════════════════════
# 4. UpsampleBlock3D
# ═══════════════════════════════════════════════════════════════════════

class UpsampleBlock3D(nn.Module):
    """Trilinear upsample + add skip → ResidualBlock3D.

    1. Trilinear upsample x_low to match skip's D/H/W.
    2. Conv3d (3×3×3) on upsampled features.
    3. Project skip if channels differ.
    4. Add: up_feat + skip_proj.
    5. ResidualBlock3D.

    Input:
        x_low:  [B, C_low,  D_low,  H_low,  W_low ]
        skip:   [B, C_skip, D_skip, H_skip, W_skip]

    Output:
        [B, C_out, D_skip, H_skip, W_skip]

    Args:
        in_channels:   C_low  (channels of x_low).
        skip_channels: C_skip (channels of skip).
        out_channels:  C_out.
        norm_type:     "bn" or "gn".
    """

    def __init__(self, in_channels, skip_channels, out_channels, norm_type="gn"):
        super().__init__()
        self.out_channels = out_channels

        # Conv after upsampling to blend interpolation artefacts
        self.up_conv = ConvNormReLU3D(in_channels, out_channels,
                                       kernel_size=3, stride=1, padding=1,
                                       norm_type=norm_type)

        # Project skip if channels differ
        if skip_channels != out_channels:
            self.skip_proj = nn.Conv3d(skip_channels, out_channels,
                                       kernel_size=1, bias=False)
        else:
            self.skip_proj = nn.Identity()

        self.residual = ResidualBlock3D(out_channels, out_channels,
                                         stride=1, norm_type=norm_type)

    def forward(self, x_low, skip):
        # 1. Trilinear upsample to skip's spatial shape
        target_shape = skip.shape[2:]          # (D_skip, H_skip, W_skip)
        x_up = F.interpolate(x_low, size=target_shape,
                             mode='trilinear', align_corners=False)

        # 2. Conv after upsampling
        x_up = self.up_conv(x_up)              # [B, C_out, D_skip, H_skip, W_skip]

        # 3. Project skip
        skip_p = self.skip_proj(skip)          # [B, C_out, D_skip, H_skip, W_skip]

        # 4. Add
        x = x_up + skip_p

        # 5. Residual
        x = self.residual(x)
        return x


# ═══════════════════════════════════════════════════════════════════════
# 5. Single3DHourglass
# ═══════════════════════════════════════════════════════════════════════

class Single3DHourglass(nn.Module):
    """Single 3D hourglass: encoder → bottleneck → decoder + skip connections.

    D, H, W are downsampled by ×2 at each encoder level and restored
    via trilinear upsampling to the exact skip-connection shape.

    Pipeline:
        x → level0 (ResBlock)
          → down1 (stride=2, C→2C)
          → down2 (stride=2, 2C→4C)
          → bottleneck (2× ResBlock)
          → up1 (4C→2C, trilinear upsample to down1 shape, add skip)
          → up2 (2C→C,  trilinear upsample to level0 shape, add skip)
          → final (ResBlock)
          → out

    Args:
        channels:   base feature channels (C).  Default 16.
        norm_type:  "gn" (GroupNorm) or "bn" (BatchNorm3d).

    Input:   [B, C, D, H, W]
    Output:  [B, C, D, H, W]
    """

    def __init__(self, channels=16, norm_type="gn"):
        super().__init__()
        C = channels

        # ── Encoder ──────────────────────────────────────────────
        self.level0 = ResidualBlock3D(C, C, norm_type=norm_type)

        self.down1 = DownsampleBlock3D(C, 2 * C, norm_type=norm_type)
        self.down2 = DownsampleBlock3D(2 * C, 4 * C, norm_type=norm_type)

        # ── Bottleneck ───────────────────────────────────────────
        self.bottleneck = nn.Sequential(
            ResidualBlock3D(4 * C, 4 * C, norm_type=norm_type),
            ResidualBlock3D(4 * C, 4 * C, norm_type=norm_type),
        )

        # ── Decoder ──────────────────────────────────────────────
        self.up1 = UpsampleBlock3D(4 * C, 2 * C, 2 * C, norm_type=norm_type)
        self.up2 = UpsampleBlock3D(2 * C, C, C, norm_type=norm_type)

        self.final = ResidualBlock3D(C, C, norm_type=norm_type)

    def forward(self, x):
        # ── Encoder ──────────────────────────────────────────────
        feat0 = self.level0(x)                    # [B, C,   D,   H,   W  ]

        feat1 = self.down1(feat0)                 # [B, 2C,  D/2, H/2, W/2]
        feat2 = self.down2(feat1)                 # [B, 4C,  D/4, H/4, W/4]

        # ── Bottleneck ───────────────────────────────────────────
        bn = self.bottleneck(feat2)               # [B, 4C,  D/4, H/4, W/4]

        # ── Decoder ──────────────────────────────────────────────
        up1 = self.up1(bn, feat1)                 # [B, 2C,  D/2, H/2, W/2]
        up2 = self.up2(up1, feat0)                # [B, C,   D,   H,   W  ]

        out = self.final(up2)                     # [B, C,   D,   H,   W  ]
        return out


# ═══════════════════════════════════════════════════════════════════════
# 6. CostAggregation3D  (3D hourglass)
# ═══════════════════════════════════════════════════════════════════════

class CostAggregation3D(nn.Module):
    """3D hourglass cost aggregation: stem → hourglass → cost_head → squeeze.

    Encoder-decoder with skip connections for multi-scale cost aggregation.

    Args:
        in_channels:    input channels (default 8, matches GWC groups).
        base_channels:  internal feature channels (default 16).
        norm_type:      "gn" (GroupNorm) or "bn" (BatchNorm3d).
        debug:          if True, print shapes at each stage during forward.

    Input:   gwc_volume  [B, in_channels, D, Hf, Wf]
    Output:  cost        [B, D, Hf, Wf]
    """

    def __init__(self, in_channels=8, base_channels=16, norm_type="gn",
                 debug=False):
        super().__init__()
        self.in_channels = in_channels
        self.debug = debug
        C = base_channels

        # ── Stem ─────────────────────────────────────────────────
        self.stem_conv = ConvNormReLU3D(in_channels, C, norm_type=norm_type)
        self.stem_res = ResidualBlock3D(C, C, norm_type=norm_type)

        # ── Hourglass ────────────────────────────────────────────
        self.hourglass = Single3DHourglass(channels=C, norm_type=norm_type)

        # ── Cost head ────────────────────────────────────────────
        self.head_conv = ConvNormReLU3D(C, C, norm_type=norm_type)
        self.head_out = nn.Conv3d(C, 1, kernel_size=3, padding=1)

    def forward(self, gwc_volume):
        # ── Input validation ─────────────────────────────────────
        assert gwc_volume.dim() == 5, (
            f"Input must be 5-D [B,C,D,H,W], got {gwc_volume.dim()}-D"
        )
        B, C_in, D, H, W = gwc_volume.shape
        assert C_in == self.in_channels, (
            f"Expected {self.in_channels} input channels, got {C_in}"
        )

        if self.debug:
            print(f"\n[CostAggregation3D]")
            print(f"  input:          {tuple(gwc_volume.shape)}")

        # ── Stem ─────────────────────────────────────────────────
        x = self.stem_conv(gwc_volume)            # [B, C, D, H, W]
        x = self.stem_res(x)                      # [B, C, D, H, W]

        if self.debug:
            print(f"  after stem:     {tuple(x.shape)}")

        # ── Hourglass ────────────────────────────────────────────
        x = self.hourglass(x)                     # [B, C, D, H, W]

        if self.debug:
            print(f"  after hourglass:{tuple(x.shape)}")

        # ── Cost head ────────────────────────────────────────────
        x = self.head_conv(x)                     # [B, C, D, H, W]
        x = self.head_out(x)                      # [B, 1, D, H, W]

        if self.debug:
            print(f"  after head:     {tuple(x.shape)}")

        # ── Squeeze channel ──────────────────────────────────────
        cost = x.squeeze(1)                       # [B, D, H, W]

        if self.debug:
            print(f"  cost:           {tuple(cost.shape)}")

        assert cost.shape == (B, D, H, W), (
            f"Output shape mismatch: expected ({B},{D},{H},{W}), "
            f"got {tuple(cost.shape)}"
        )
        return cost


# ═══════════════════════════════════════════════════════════════════════
# Dummy tests
# ═══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("=" * 55)
    print("3D Blocks — Dummy Tests")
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

    # ═══════════════════════════════════════════════════════════════════
    # Test 1: ResidualBlock3D — shape unchanged
    # ═══════════════════════════════════════════════════════════════════

    print("\n--- Test 1: ResidualBlock3D shape unchanged ---")
    blk = ResidualBlock3D(16, 16, norm_type="gn")
    x = torch.randn(2, 16, 48, 64, 128)
    out = blk(x)
    check(out.shape == (2, 16, 48, 64, 128),
          f"out.shape == (2,16,48,64,128)  (got {tuple(out.shape)})")
    check(torch.isfinite(out).all(), "output all finite")

    # Grad
    loss = out.mean()
    loss.backward()
    has_grad = any(p.grad is not None for p in blk.parameters())
    check(has_grad, "backward OK — params have grad")

    # ═══════════════════════════════════════════════════════════════════
    # Test 2: ResidualBlock3D — channel change with projection
    # ═══════════════════════════════════════════════════════════════════

    print("\n--- Test 2: ResidualBlock3D channel change (8→16) ---")
    blk2 = ResidualBlock3D(8, 16, norm_type="gn")
    x2 = torch.randn(2, 8, 48, 64, 128)
    out2 = blk2(x2)
    check(out2.shape == (2, 16, 48, 64, 128),
          f"out.shape == (2,16,48,64,128)  (got {tuple(out2.shape)})")
    check(torch.isfinite(out2).all(), "output all finite")

    # ═══════════════════════════════════════════════════════════════════
    # Test 3: DownsampleBlock3D
    # ═══════════════════════════════════════════════════════════════════

    print("\n--- Test 3: DownsampleBlock3D [2,16,48,64,128] → [2,32,24,32,64] ---")
    down = DownsampleBlock3D(16, 32, norm_type="gn")
    xd = torch.randn(2, 16, 48, 64, 128)
    out_d = down(xd)
    check(out_d.shape == (2, 32, 24, 32, 64),
          f"out.shape == (2,32,24,32,64)  (got {tuple(out_d.shape)})")
    check(torch.isfinite(out_d).all(), "output all finite")
    loss_d = out_d.mean()
    loss_d.backward()
    check(any(p.grad is not None for p in down.parameters()), "backward OK")

    # ═══════════════════════════════════════════════════════════════════
    # Test 4: UpsampleBlock3D
    # ═══════════════════════════════════════════════════════════════════

    print("\n--- Test 4: UpsampleBlock3D ---")
    print("  x_low [2,64,12,16,32] + skip [2,32,24,32,64] → [2,32,24,32,64]")
    up = UpsampleBlock3D(in_channels=64, skip_channels=32, out_channels=32,
                         norm_type="gn")
    x_low = torch.randn(2, 64, 12, 16, 32)
    skip = torch.randn(2, 32, 24, 32, 64)
    out_u = up(x_low, skip)
    check(out_u.shape == (2, 32, 24, 32, 64),
          f"out.shape == (2,32,24,32,64)  (got {tuple(out_u.shape)})")
    check(torch.isfinite(out_u).all(), "output all finite")
    loss_u = out_u.mean()
    loss_u.backward()
    check(any(p.grad is not None for p in up.parameters()), "backward OK")

    # ═══════════════════════════════════════════════════════════════════
    # Test 5: norm_type="bn" works
    # ═══════════════════════════════════════════════════════════════════

    print("\n--- Test 5: norm_type='bn' ---")
    blk_bn = ResidualBlock3D(16, 16, norm_type="bn")
    x_bn = torch.randn(2, 16, 48, 32, 64)
    out_bn = blk_bn(x_bn)
    check(out_bn.shape == (2, 16, 48, 32, 64),
          f"out.shape == (2,16,48,32,64)  (got {tuple(out_bn.shape)})")
    check(torch.isfinite(out_bn).all(), "output all finite")

    # ═══════════════════════════════════════════════════════════════════
    # Test 6: DownsampleBlock3D — odd dimension (floor)
    # ═══════════════════════════════════════════════════════════════════

    print("\n--- Test 6: DownsampleBlock3D odd dimension ---")
    print("  [2,8,15,31,63] → floor div 2")
    down_odd = DownsampleBlock3D(8, 16, norm_type="gn")
    x_odd = torch.randn(2, 8, 15, 31, 63)
    out_odd = down_odd(x_odd)
    # PyTorch Conv3d stride=2: out = floor((in + 2*pad - k) / stride + 1)
    # floor((15 + 2 - 3)/2 + 1) = floor(14/2 + 1) = 8
    # floor((31 + 2 - 3)/2 + 1) = floor(30/2 + 1) = 16
    # floor((63 + 2 - 3)/2 + 1) = floor(62/2 + 1) = 32
    check(out_odd.shape == (2, 16, 8, 16, 32),
          f"out.shape == (2,16,8,16,32)  (got {tuple(out_odd.shape)})")

    # ═══════════════════════════════════════════════════════════════════
    # Test 7: Single3DHourglass — exact divisible
    # ═══════════════════════════════════════════════════════════════════

    print("\n--- Test 7: Single3DHourglass [2,16,48,64,128] → [2,16,48,64,128] ---")
    hg = Single3DHourglass(channels=16, norm_type="gn")
    x_hg = torch.randn(2, 16, 48, 64, 128)
    out_hg = hg(x_hg)

    check(out_hg.shape == (2, 16, 48, 64, 128),
          f"out.shape == (2,16,48,64,128)  (got {tuple(out_hg.shape)})")
    check(torch.isfinite(out_hg).all(), "output all finite")

    # Backward
    loss_hg = out_hg.mean()
    loss_hg.backward()
    has_grad = any(p.grad is not None for p in hg.parameters())
    check(has_grad, "backward OK — params have grad")

    n_params = sum(p.numel() for p in hg.parameters())
    print(f"  Single3DHourglass params: {n_params:,}")

    # ═══════════════════════════════════════════════════════════════════
    # Test 8: Single3DHourglass — non-divisible dimensions
    # ═══════════════════════════════════════════════════════════════════

    print("\n--- Test 8: Single3DHourglass [1,16,47,63,127] → [1,16,47,63,127] ---")
    hg2 = Single3DHourglass(channels=16, norm_type="gn")
    x2 = torch.randn(1, 16, 47, 63, 127)
    out2 = hg2(x2)

    check(out2.shape == (1, 16, 47, 63, 127),
          f"out.shape == (1,16,47,63,127)  (got {tuple(out2.shape)})")
    check(torch.isfinite(out2).all(), "output all finite")
    loss2 = out2.mean()
    loss2.backward()
    check(any(p.grad is not None for p in hg2.parameters()), "backward OK")

    # ═══════════════════════════════════════════════════════════════════
    # Test 9: Single3DHourglass — norm_type="bn"
    # ═══════════════════════════════════════════════════════════════════

    print("\n--- Test 9: Single3DHourglass norm_type='bn' ---")
    hg_bn = Single3DHourglass(channels=16, norm_type="bn")
    x_bn2 = torch.randn(2, 16, 32, 48, 64)
    out_bn2 = hg_bn(x_bn2)
    check(out_bn2.shape == (2, 16, 32, 48, 64),
          f"out.shape == (2,16,32,48,64)  (got {tuple(out_bn2.shape)})")
    check(torch.isfinite(out_bn2).all(), "output all finite")

    # ═══════════════════════════════════════════════════════════════════
    # Test 10: CostAggregation3D — basic
    # ═══════════════════════════════════════════════════════════════════

    print("\n--- Test 10: CostAggregation3D [2,8,48,64,128] → [2,48,64,128] ---")
    agg = CostAggregation3D(in_channels=8, base_channels=16,
                            norm_type="gn", debug=False)
    gwc = torch.randn(2, 8, 48, 64, 128)
    cost_hg = agg(gwc)

    check(cost_hg.shape == (2, 48, 64, 128),
          f"cost.shape == (2,48,64,128)  (got {tuple(cost_hg.shape)})")
    check(torch.isfinite(cost_hg).all(), "output all finite")
    check(cost_hg.dtype == torch.float32, f"dtype={cost_hg.dtype}")
    check(cost_hg.device == gwc.device, f"device OK")

    n_params_hg = sum(p.numel() for p in agg.parameters())
    print(f"  CostAggregation3D params: {n_params_hg:,}")

    # Backward
    loss_hg2 = cost_hg.mean()
    loss_hg2.backward()
    hg_has_grad = all(p.grad is not None for p in agg.parameters())
    check(hg_has_grad, "backward OK — all params have grad")

    # ═══════════════════════════════════════════════════════════════════
    # Test 11: CostAggregation3D — debug mode
    # ═══════════════════════════════════════════════════════════════════

    print("\n--- Test 11: CostAggregation3D debug=True ---")
    agg_dbg = CostAggregation3D(in_channels=8, base_channels=16,
                                 norm_type="gn", debug=True)
    gwc_dbg = torch.randn(1, 8, 32, 48, 64)
    cost_dbg = agg_dbg(gwc_dbg)
    check(cost_dbg.shape == (1, 32, 48, 64),
          f"cost.shape == (1,32,48,64)  (got {tuple(cost_dbg.shape)})")
    check(torch.isfinite(cost_dbg).all(), "output all finite")

    # Debug=False vs True — output should be identical
    agg_dbg.debug = False
    with torch.no_grad():
        cost2 = agg_dbg(gwc_dbg)
    close = torch.allclose(cost_dbg, cost2, atol=1e-6)
    check(close, "debug=True produces same output as debug=False")

    # ═══════════════════════════════════════════════════════════════════
    # Test 12: StereoBaseline with CostAggregation3D  (real forward)
    # ═══════════════════════════════════════════════════════════════════

    print("\n--- Test 12: StereoBaseline + CostAggregation3D (dummy forward) ---")

    import sys, os
    _proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _proj_root not in sys.path:
        sys.path.insert(0, _proj_root)

    from feature.extractor import RGBNIRResNet34FeatureExtractor
    from cost_volume.gwc_volume import GWCVolumeBuilder
    from model.disparity_regression import SoftArgminRegression
    from model.stereo_baseline import StereoBaseline

    _wp = os.path.join(_proj_root, 'feature', 'pretrained_weight', 'resnet34.bin')

    agg12 = CostAggregation3D(in_channels=8, base_channels=16, norm_type="gn")
    model12 = StereoBaseline(
        feature_extractor=RGBNIRResNet34FeatureExtractor(_wp, debug=False),
        volume_builder=GWCVolumeBuilder(max_disp=192, feature_scale=4, num_groups=8),
        cost_aggregation=agg12,
        disparity_regression=SoftArgminRegression(max_disp=192, feature_scale=4),
        max_disp=192, feature_scale=4, debug=False,
    )
    model12.eval()

    left = torch.randn(1, 3, 256, 512).clamp(0, 1)
    right = torch.randn(1, 1, 256, 512).clamp(0, 1)
    with torch.no_grad():
        out12 = model12(left, right)

    expected = [
        ("disp_pred",   (1, 256, 512)),
        ("disp_low",    (1, 64, 128)),
        ("prob",        (1, 48, 64, 128)),
        ("cost",        (1, 48, 64, 128)),
        ("gwc_volume",  (1, 8, 48, 64, 128)),
        ("F_L",         (1, 64, 64, 128)),
        ("F_R",         (1, 64, 64, 128)),
    ]
    for key, exp in expected:
        check(out12[key].shape == exp,
              f"{key}: {tuple(out12[key].shape)} (expected {exp})")
        check(torch.isfinite(out12[key]).all(),
              f"{key} all finite")

    # Backward through loss
    from loss import DisparityLoss
    model12.train()
    out_train = model12(left, right)
    loss_fn = DisparityLoss(lambda_single=0.1)
    disp_fake = torch.randn(1, 256, 512)
    valid_fake = torch.ones(1, 256, 512, dtype=torch.bool)
    loss_out = loss_fn(out_train["disp_pred"], disp_fake, valid_fake,
                       disp_fake, valid_fake)
    loss_out.total_loss.backward()
    agg_grad = all(p.grad is not None for p in agg12.parameters())
    check(agg_grad, "backward through baseline + loss OK")

    # ═══════════════════════════════════════════════════════════════════
    # Summary
    # ═══════════════════════════════════════════════════════════════════

    total = passed + failed
    print(f"\n{'=' * 55}")
    print(f"Results: {passed}/{total} passed")
    if failed:
        print(f"         {failed} FAILED")
    else:
        print("All tests passed.")
    print("=" * 55)
