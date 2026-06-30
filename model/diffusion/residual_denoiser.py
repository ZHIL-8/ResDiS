"""Residual diffusion denoiser — timestep embedding modules.

    from model.diffusion.residual_denoiser import (
        SinusoidalTimeEmbedding,
        TimeEmbeddingMLP,
    )
"""

import math
import torch
import torch.nn as nn


# ═══════════════════════════════════════════════════════════════════════
# SinusoidalTimeEmbedding
# ═══════════════════════════════════════════════════════════════════════

class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal timestep embedding (Transformer / DDPM style).

        t [B]  →  emb [B, time_embed_dim]

    Uses sin/cos at logarithmically-spaced frequencies.
    Output is always even-dimensional (if time_embed_dim is odd, it is
    silently rounded up to the nearest even number).

    Args:
        time_embed_dim: output dimension (default 128).
        max_period:     maximum period for the lowest-frequency component
                        (default 10000, standard DDPM value).
    """

    def __init__(self, time_embed_dim=128, max_period=10000):
        super().__init__()
        # Ensure even
        if time_embed_dim % 2 != 0:
            time_embed_dim += 1
        self.time_embed_dim = time_embed_dim
        self.max_period = max_period

        # Pre-compute frequency exponents: half the embedding dim
        half = time_embed_dim // 2
        exponent = -math.log(max_period) * torch.arange(0, half, dtype=torch.float32) / half
        self.register_buffer("exponent", exponent)

    def forward(self, timesteps):
        """Args: timesteps [B] long.  Returns: [B, time_embed_dim] float32."""
        assert timesteps.dtype in (torch.long, torch.int64), (
            f"timesteps must be long, got {timesteps.dtype}"
        )
        device = timesteps.device

        # t * exp(freq) → [B, half]
        emb = timesteps.float().unsqueeze(1) * torch.exp(self.exponent).to(device)
        emb = emb.unsqueeze(1)                            # [B, 1, half]

        # sin / cos interleave
        sin_part = torch.sin(emb)                        # [B, 1, half]
        cos_part = torch.cos(emb)                        # [B, 1, half]
        emb = torch.cat([sin_part, cos_part], dim=-1)     # [B, 1, time_embed_dim]
        emb = emb.squeeze(1)                              # [B, time_embed_dim]

        assert emb.shape == (timesteps.shape[0], self.time_embed_dim), (
            f"embedding shape mismatch: expected ({timesteps.shape[0]},"
            f"{self.time_embed_dim}), got {tuple(emb.shape)}"
        )
        return emb


# ═══════════════════════════════════════════════════════════════════════
# TimeEmbeddingMLP
# ═══════════════════════════════════════════════════════════════════════

class TimeEmbeddingMLP(nn.Module):
    """2-layer MLP for timestep embedding projection.

        time_emb [B, time_embed_dim]  →  time_hidden [B, time_hidden_dim]

    Linear → SiLU → Linear

    Args:
        time_embed_dim:   input dim (from SinusoidalTimeEmbedding).
        time_hidden_dim:  output dim (e.g. 256).
    """

    def __init__(self, time_embed_dim=128, time_hidden_dim=256):
        super().__init__()
        self.linear1 = nn.Linear(time_embed_dim, time_hidden_dim)
        self.act = nn.SiLU()
        self.linear2 = nn.Linear(time_hidden_dim, time_hidden_dim)

    def forward(self, time_emb):
        """Args: time_emb [B, time_embed_dim].  Returns: [B, time_hidden_dim]."""
        x = self.act(self.linear1(time_emb))
        x = self.linear2(x)
        return x


# ═══════════════════════════════════════════════════════════════════════
# TimeConditionedResBlock2D
# ═══════════════════════════════════════════════════════════════════════

class TimeConditionedResBlock2D(nn.Module):
    """2D residual block with GroupNorm + SiLU + time conditioning.

        x [B, C_in, H, W]  +  time_hidden [B, time_hidden_dim]
            → out [B, C_out, H, W]

    Args:
        in_channels:      C_in.
        out_channels:     C_out.
        time_hidden_dim:  dimensionality of time_hidden embedding.
        num_groups:       GroupNorm groups (default 8).
        dropout:          dropout rate (default 0.0).
    """

    def __init__(self, in_channels, out_channels, time_hidden_dim,
                 num_groups=8, dropout=0.0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.norm1 = nn.GroupNorm(num_groups=num_groups, num_channels=in_channels)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               padding=1, bias=False)

        # Time projection: time_hidden → C_out (scale-add)
        self.time_proj = nn.Linear(time_hidden_dim, out_channels)

        self.norm2 = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)
        self.act2 = nn.SiLU()
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               padding=1, bias=False)

        # Project residual if channels differ
        if in_channels != out_channels:
            self.residual_proj = nn.Conv2d(in_channels, out_channels,
                                           kernel_size=1, bias=False)
        else:
            self.residual_proj = nn.Identity()

    def forward(self, x, time_hidden):
        # ── Path 1: conv block ────────────────────────────────
        h = self.norm1(x)
        h = self.act1(h)
        h = self.conv1(h)                              # [B, C_out, H, W]

        # Time conditioning: add projected time as spatial bias
        t_out = self.time_proj(time_hidden)            # [B, C_out]
        h = h + t_out.unsqueeze(-1).unsqueeze(-1)      # [B, C_out, H, W]

        h = self.norm2(h)
        h = self.act2(h)
        h = self.dropout(h)
        h = self.conv2(h)                              # [B, C_out, H, W]

        # ── Path 2: residual shortcut ─────────────────────────
        residual = self.residual_proj(x)               # [B, C_out, H, W]

        out = h + residual
        return out


# ═══════════════════════════════════════════════════════════════════════
# AttentionBlock2D
# ═══════════════════════════════════════════════════════════════════════

class AttentionBlock2D(nn.Module):
    """Multi-head self-attention on 2D feature maps.

    Intended for low-resolution levels of the U-Net where H*W is manageable.

        x [B, C, H, W] → flatten → MHA → unflatten → + residual → FFN → out

    Args:
        channels:    C.
        num_heads:   attention heads.
        num_groups:  GroupNorm groups (default 8).
        use_ffn:     if True, add a small feed-forward MLP after attention.
    """

    def __init__(self, channels, num_heads=4, num_groups=8, use_ffn=True):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        assert channels % num_heads == 0, (
            f"channels ({channels}) must be divisible by num_heads ({num_heads})"
        )

        self.norm = nn.GroupNorm(num_groups=num_groups, num_channels=channels)

        self.qkv = nn.Linear(channels, channels * 3)
        self.out_proj = nn.Linear(channels, channels)

        self.use_ffn = use_ffn
        if use_ffn:
            self.ffn_norm = nn.GroupNorm(num_groups=num_groups,
                                         num_channels=channels)
            self.ffn = nn.Sequential(
                nn.Linear(channels, channels * 4),
                nn.SiLU(),
                nn.Linear(channels * 4, channels),
            )

    def forward(self, x):
        B, C, H, W = x.shape
        assert C == self.channels, (
            f"channel mismatch: expected {self.channels}, got {C}"
        )

        # ── Norm → flatten → MHA ──────────────────────────────
        x_norm = self.norm(x)
        x_flat = x_norm.permute(0, 2, 3, 1).reshape(B, H * W, C)  # [B, N, C]

        # Multi-head QKV projection
        qkv = self.qkv(x_flat)                                      # [B, N, 3C]
        qkv = qkv.reshape(B, H * W, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)                           # [3, B, num_heads, N, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Scaled dot-product attention
        scale = self.head_dim ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale                   # [B, heads, N, N]
        attn = torch.softmax(attn, dim=-1)
        out = attn @ v                                              # [B, heads, N, head_dim]
        out = out.transpose(1, 2).reshape(B, H * W, C)             # [B, N, C]

        out = self.out_proj(out)                                    # [B, N, C]

        # Residual + reshape back
        x = x.view(B, C, -1).transpose(1, 2) + out                  # [B, N, C]

        # ── FFN ─────────────────────────────────────────────────
        if self.use_ffn:
            x_res = x.view(B, H, W, C).permute(0, 3, 1, 2)         # [B, C, H, W]
            x_norm2 = self.ffn_norm(x_res)
            x_flat2 = x_norm2.permute(0, 2, 3, 1).reshape(B, H * W, C)
            x = x + self.ffn(x_flat2)

        # Final reshape
        out = x.view(B, H, W, C).permute(0, 3, 1, 2)               # [B, C, H, W]

        assert out.shape == (B, C, H, W), (
            f"output shape mismatch: expected ({B},{C},{H},{W}), "
            f"got {tuple(out.shape)}"
        )
        return out


# ═══════════════════════════════════════════════════════════════════════
# DownBlock2D & UpBlock2D
# ═══════════════════════════════════════════════════════════════════════

class DownBlock2D(nn.Module):
    """U-Net encoder block: ResBlocks → (Attn) → Downsample.

        x [B, C_in, H, W] → x_down [B, C_out, H/2, W/2]

    Also returns a list of intermediate features (one per ResBlock) for
    skip connections (the feature BEFORE downsampling).

    Args:
        in_channels:      C_in.
        out_channels:     C_out.
        time_hidden_dim:  timestep embedding dim.
        num_res_blocks:   number of ResBlocks (default 2).
        add_attention:    insert an AttentionBlock2D after ResBlocks.
        attention_heads:  MHA heads.
        dropout:          ResBlock dropout.
    """

    def __init__(self, in_channels, out_channels, time_hidden_dim,
                 num_res_blocks=2, add_attention=False,
                 attention_heads=4, dropout=0.0):
        super().__init__()
        self.res_blocks = nn.ModuleList()
        for i in range(num_res_blocks):
            ch_in = in_channels if i == 0 else out_channels
            self.res_blocks.append(
                TimeConditionedResBlock2D(ch_in, out_channels,
                                          time_hidden_dim,
                                          dropout=dropout)
            )

        self.attn = None
        if add_attention:
            self.attn = AttentionBlock2D(out_channels, num_heads=attention_heads)

        self.downsample = nn.Conv2d(out_channels, out_channels,
                                    kernel_size=3, stride=2, padding=1)

    def forward(self, x, time_hidden):
        skips = []
        for blk in self.res_blocks:
            x = blk(x, time_hidden)
            skips.append(x)

        if self.attn is not None:
            x = self.attn(x)

        x = self.downsample(x)
        return x, skips


class UpBlock2D(nn.Module):
    """U-Net decoder block: Upsample → concat skip → ResBlocks → (Attn).

        x [B, C_in, H, W] + skip [B, C_skip, H_skip, W_skip]
            → x_up [B, C_out, H_skip, W_skip]

    Args:
        in_channels:      C_in (from lower level).
        skip_channels:    C_skip (from encoder skip connection).
        out_channels:     C_out.
        time_hidden_dim:  timestep embedding dim.
        num_res_blocks:   number of ResBlocks (default 2).
        add_attention:    insert an AttentionBlock2D after ResBlocks.
        attention_heads:  MHA heads.
        dropout:          ResBlock dropout.
    """

    def __init__(self, in_channels, skip_channels, out_channels,
                 time_hidden_dim, num_res_blocks=2,
                 add_attention=False, attention_heads=4, dropout=0.0):
        super().__init__()
        self.res_blocks = nn.ModuleList()

        # After upsampling, x is in_channels.
        # After concat with skip: in_channels + skip_channels → processed by ResBlocks
        concat_ch = in_channels + skip_channels
        for i in range(num_res_blocks):
            ch_in = concat_ch if i == 0 else out_channels
            self.res_blocks.append(
                TimeConditionedResBlock2D(ch_in, out_channels,
                                          time_hidden_dim,
                                          dropout=dropout)
            )

        self.attn = None
        if add_attention:
            self.attn = AttentionBlock2D(out_channels, num_heads=attention_heads)

    def forward(self, x, skip, time_hidden):
        # Upsample to skip's spatial size
        x = nn.functional.interpolate(x, size=skip.shape[-2:],
                                      mode='bilinear', align_corners=False)

        # Concat
        x = torch.cat([x, skip], dim=1)            # [B, C_in + C_skip, H, W]

        for blk in self.res_blocks:
            x = blk(x, time_hidden)

        if self.attn is not None:
            x = self.attn(x)

        return x


# ═══════════════════════════════════════════════════════════════════════
# ResidualUNetDenoiser
# ═══════════════════════════════════════════════════════════════════════

class ResidualUNetDenoiser(nn.Module):
    """2D U-Net denoiser for residual diffusion.

    Predicts noise epsilon from noised residual x_t, timestep t,
    stereo context, and baseline d0.

        x_t [B, 1, Hf, Wf] + t [B] + context [B, C_ctx, Hf, Wf]
        + d0_low [B, Hf, Wf]
            → eps_pred [B, 1, Hf, Wf]

    Architecture:
        - Sinusoidal time embedding → MLP
        - Encoder: stacked DownBlock2D with skip connections
        - Bottleneck: ResBlocks + self-attention
        - Decoder: stacked UpBlock2D with skip concatenation
        - Output head: GN → SiLU → Conv2d(→1)

    Args:
        in_channels:        input channels (1 for x_t only; actual concat is
                            computed as 1 + 1 + context_channels internally).
        context_channels:   C_ctx from CostContextBuilder (default 23).
        base_channels:      C0, channel count at the shallowest level (64).
        channel_mults:      list of multipliers per level [1, 2, 4, 4].
        num_res_blocks:     ResBlocks per level (default 2).
        attention_levels:   which encoder levels get self-attention (0-indexed).
        time_embed_dim:     sinusoidal embedding dim (128).
        time_hidden_dim:    MLP hidden dim (256).
        dropout:            ResBlock dropout (0.0).
        norm_groups:        GroupNorm groups (8).
        num_heads:          attention heads (4).
        debug:              print per-level shapes.
    """

    def __init__(self, in_channels=1, context_channels=23, base_channels=64,
                 channel_mults=(1, 2, 4, 4), num_res_blocks=2,
                 attention_levels=(2, 3), time_embed_dim=128,
                 time_hidden_dim=256, dropout=0.0, norm_groups=8,
                 num_heads=4, debug=False):
        super().__init__()
        self.debug = debug
        self.base_channels = base_channels
        self.num_levels = len(channel_mults)
        ch_levels = [base_channels * m for m in channel_mults]

        # ── Time embedding ─────────────────────────────────
        self.time_embed = SinusoidalTimeEmbedding(time_embed_dim)
        self.time_mlp = TimeEmbeddingMLP(time_embed_dim, time_hidden_dim)

        # ── Input stem ─────────────────────────────────────
        total_in = 1 + 1 + context_channels  # x_t + d0 + context
        self.stem = nn.Conv2d(total_in, base_channels, kernel_size=3, padding=1)

        # ── Encoder ────────────────────────────────────────
        self.encoder = nn.ModuleList()
        enc_ch_in = base_channels
        for level in range(self.num_levels):
            ch_out = ch_levels[level]
            use_attn = level in attention_levels
            # Use fewer ResBlocks at deep levels if desired (for performance)
            n_rb = max(1, num_res_blocks - level // 2) if level >= 2 else num_res_blocks

            self.encoder.append(
                DownBlock2D(enc_ch_in, ch_out, time_hidden_dim,
                            num_res_blocks=n_rb,
                            add_attention=use_attn,
                            attention_heads=num_heads,
                            dropout=dropout)
            )
            enc_ch_in = ch_out

        # ── Bottleneck ─────────────────────────────────────
        bn_ch = ch_levels[-1]
        self.bottleneck_res1 = TimeConditionedResBlock2D(
            bn_ch, bn_ch, time_hidden_dim, dropout=dropout,
        )
        self.bottleneck_attn = AttentionBlock2D(bn_ch, num_heads=num_heads)
        self.bottleneck_res2 = TimeConditionedResBlock2D(
            bn_ch, bn_ch, time_hidden_dim, dropout=dropout,
        )

        # ── Decoder ─────────────────────────────────────────
        self.decoder = nn.ModuleList()
        dec_ch_in = bn_ch
        for level in reversed(range(self.num_levels)):
            ch_out = ch_levels[max(level - 1, 0)] if level > 0 else base_channels
            skip_ch = ch_levels[level]
            use_attn = level in attention_levels
            n_rb = max(1, num_res_blocks - level // 2) if level >= 2 else num_res_blocks

            self.decoder.append(
                UpBlock2D(dec_ch_in, skip_ch, ch_out, time_hidden_dim,
                          num_res_blocks=n_rb,
                          add_attention=use_attn,
                          attention_heads=num_heads,
                          dropout=dropout)
            )
            dec_ch_in = ch_out

        # ── Output head ─────────────────────────────────────
        self.out_norm = nn.GroupNorm(num_groups=norm_groups,
                                     num_channels=base_channels)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(base_channels, 1, kernel_size=3, padding=1)

    def forward(self, x_t, timesteps, context, d0_low):
        B, _, Hf, Wf = x_t.shape

        # ── Input validation ────────────────────────────────
        assert context.shape[0] == B and context.shape[2:] == (Hf, Wf), (
            f"context shape mismatch: ({B},*,{Hf},{Wf}) expected, "
            f"got {tuple(context.shape)}"
        )

        # Normalize d0_low
        if d0_low.dim() == 3:
            d0_low = d0_low.unsqueeze(1)                  # [B, 1, Hf, Wf]
        assert d0_low.shape == (B, 1, Hf, Wf), (
            f"d0_low shape mismatch: expected ({B},1,{Hf},{Wf}), "
            f"got {tuple(d0_low.shape)}"
        )

        # ── Time embedding ──────────────────────────────────
        t_emb = self.time_embed(timesteps)                # [B, time_embed_dim]
        t_hidden = self.time_mlp(t_emb)                   # [B, time_hidden_dim]

        # ── Input concat ────────────────────────────────────
        x = torch.cat([x_t, d0_low, context], dim=1)      # [B, 1+1+C_ctx, Hf, Wf]
        x = self.stem(x)                                   # [B, C0, Hf, Wf]

        if self.debug:
            print(f"\n[UNetDenoiser]")
            print(f"  input concat:  {tuple(x.shape)}")
            print(f"  t_hidden:      {tuple(t_hidden.shape)}")

        # ── Encoder ─────────────────────────────────────────
        skips = []
        for level, enc in enumerate(self.encoder):
            x, level_skips = enc(x, t_hidden)
            # level_skips is a list of all ResBlock outputs within this DownBlock
            # Keep the last one (deepest within this level) as the skip
            skips.append(level_skips[-1])

            if self.debug:
                print(f"  enc L{level}: x={tuple(x.shape)}, "
                      f"skip={tuple(level_skips[-1].shape)}")

        # ── Bottleneck ──────────────────────────────────────
        x = self.bottleneck_res1(x, t_hidden)
        x = self.bottleneck_attn(x)
        x = self.bottleneck_res2(x, t_hidden)

        if self.debug:
            print(f"  bottleneck:    {tuple(x.shape)}")

        # ── Decoder ─────────────────────────────────────────
        for level, dec in enumerate(self.decoder):
            skip = skips[self.num_levels - 1 - level]
            x = dec(x, skip, t_hidden)

            if self.debug:
                print(f"  dec L{self.num_levels - 1 - level}: "
                      f"{tuple(x.shape)}")

        # ── Output head ─────────────────────────────────────
        x = self.out_norm(x)
        x = self.out_act(x)
        eps_pred = self.out_conv(x)                        # [B, 1, Hf, Wf]

        if self.debug:
            print(f"  eps_pred:      {tuple(eps_pred.shape)}")

        assert eps_pred.shape == (B, 1, Hf, Wf), (
            f"eps_pred shape mismatch: expected ({B},1,{Hf},{Wf}), "
            f"got {tuple(eps_pred.shape)}"
        )
        return eps_pred


# ═══════════════════════════════════════════════════════════════════════
# Config-driven builder
# ═══════════════════════════════════════════════════════════════════════

def build_residual_denoiser(cfg):
    """Build a ResidualUNetDenoiser from a ConfigDict.

    Reads cfg.denoiser: type, context_channels, base_channels, channel_mults,
    num_res_blocks, attention_levels, attention_heads, time_embed_dim,
    time_hidden_dim, dropout, norm_groups, debug.

    Args:
        cfg:  ConfigDict.

    Returns:
        ResidualUNetDenoiser.
    """
    dn = cfg.get("denoiser", {})
    dn_type = dn.get("type", "unet")

    if dn_type not in ("unet",):
        raise ValueError(f"denoiser.type '{dn_type}' not yet implemented. "
                         f"Use 'unet'.")

    ctx_ch = dn.get("context_channels", cfg.get("cost_context", {}).get(
        "feature_context_channels", 16) + 6 + 1)

    print(f"[build_denoiser] ResidualUNetDenoiser")
    print(f"  type={dn_type}, context_channels={ctx_ch}")
    print(f"  base_channels={dn.get('base_channels', 64)}, "
          f"mults={dn.get('channel_mults', [1,2,4,4])}")

    return ResidualUNetDenoiser(
        context_channels=ctx_ch,
        base_channels=dn.get("base_channels", 64),
        channel_mults=tuple(dn.get("channel_mults", [1, 2, 4, 4])),
        num_res_blocks=dn.get("num_res_blocks", 2),
        attention_levels=tuple(dn.get("attention_levels", [2, 3])),
        time_embed_dim=dn.get("time_embed_dim", 128),
        time_hidden_dim=dn.get("time_hidden_dim", 256),
        dropout=dn.get("dropout", 0.0),
        norm_groups=dn.get("norm_groups", 8),
        num_heads=dn.get("attention_heads", 4),
        debug=dn.get("debug", False),
    )


# ═══════════════════════════════════════════════════════════════════════
# Self-test
# ═══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("=" * 55)
    print("ResidualDenoiser — Self Test")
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

    # ── 1. SinusoidalTimeEmbedding shape ───────────────────
    print("\n--- Test 1: SinusoidalTimeEmbedding shape ---")
    sin_emb = SinusoidalTimeEmbedding(time_embed_dim=128)
    t = torch.tensor([0, 1, 999], dtype=torch.long)
    emb = sin_emb(t)
    check(emb.shape == (3, 128), f"shape (3,128) (got {tuple(emb.shape)})")
    check(emb.dtype == torch.float32, "dtype float32")
    check(torch.isfinite(emb).all(), "all finite")

    # ── 2. SinusoidalTimeEmbedding — different t different emb ──
    print("\n--- Test 2: different t → different embeddings ---")
    diff = (emb[0] - emb[1]).abs().sum().item()
    check(diff > 0.01,
          f"t=0 vs t=1 embeddings differ (sum|diff|={diff:.4f})")
    diff2 = (emb[0] - emb[2]).abs().sum().item()
    check(diff2 > 0.01,
          f"t=0 vs t=999 embeddings differ (sum|diff|={diff2:.4f})")

    # ── 3. odd time_embed_dim → rounded to even ─────────────
    print("\n--- Test 3: odd time_embed_dim → rounded even ---")
    sin_odd = SinusoidalTimeEmbedding(time_embed_dim=129)
    check(sin_odd.time_embed_dim == 130,
          f"129 → 130 (got {sin_odd.time_embed_dim})")
    emb_odd = sin_odd(t)
    check(emb_odd.shape == (3, 130), f"shape (3,130) (got {tuple(emb_odd.shape)})")

    # ── 4. TimeEmbeddingMLP shape ───────────────────────────
    print("\n--- Test 4: TimeEmbeddingMLP shape ---")
    mlp = TimeEmbeddingMLP(time_embed_dim=128, time_hidden_dim=256)
    hidden = mlp(emb)
    check(hidden.shape == (3, 256), f"shape (3,256) (got {tuple(hidden.shape)})")
    check(torch.isfinite(hidden).all(), "all finite")

    # ── 5. Backward through embedding chain ─────────────────
    print("\n--- Test 5: backward through embedding chain ---")
    t_g = torch.tensor([42, 137, 888], dtype=torch.long)
    emb_g = sin_emb(t_g)                           # non-trainable, no grad needed
    # The MLP has learnable params — test backward through MLP only
    mlp_g = TimeEmbeddingMLP(time_embed_dim=128, time_hidden_dim=256)
    hidden_g = mlp_g(emb_g)
    loss = hidden_g.mean()
    loss.backward()
    grad_ok = all(p.grad is not None for p in mlp_g.parameters())
    check(grad_ok, "backward OK — MLP params have grad")

    # ── 6. Large batch ──────────────────────────────────────
    print("\n--- Test 6: large batch ---")
    t_big = torch.randint(0, 1000, (128,), dtype=torch.long)
    emb_big = sin_emb(t_big)
    hidden_big = mlp(emb_big)
    check(emb_big.shape == (128, 128), f"emb shape (128,128)")
    check(hidden_big.shape == (128, 256), f"hidden shape (128,256)")
    check(torch.isfinite(hidden_big).all(), "large batch: all finite")

    # ── 7. End-to-end: t → sin → MLP ────────────────────────
    print("\n--- Test 7: end-to-end t → sin → MLP ---")
    sin7 = SinusoidalTimeEmbedding(time_embed_dim=128)
    mlp7 = TimeEmbeddingMLP(time_embed_dim=128, time_hidden_dim=256)
    t7 = torch.tensor([0, 500, 999], dtype=torch.long)
    out7 = mlp7(sin7(t7))
    check(out7.shape == (3, 256), f"shape (3,256) (got {tuple(out7.shape)})")
    n_p = sum(p.numel() for p in mlp7.parameters())
    print(f"  MLP params: {n_p:,}")

    # ── 8. TimeConditionedResBlock2D — same channels ─────────
    print("\n--- Test 8: TimeConditionedResBlock2D same channels ---")
    blk = TimeConditionedResBlock2D(64, 64, time_hidden_dim=256)
    x = torch.randn(2, 64, 64, 128)
    t_h = torch.randn(2, 256)
    out = blk(x, t_h)
    check(out.shape == (2, 64, 64, 128),
          f"shape (2,64,64,128) (got {tuple(out.shape)})")
    check(torch.isfinite(out).all(), "all finite")

    n_p_blk = sum(p.numel() for p in blk.parameters())
    print(f"  ResBlock params (same ch): {n_p_blk:,}")

    # ── 9. TimeConditionedResBlock2D — channel expansion ─────
    print("\n--- Test 9: TimeConditionedResBlock2D channel expansion ---")
    blk2 = TimeConditionedResBlock2D(64, 128, time_hidden_dim=256)
    x2 = torch.randn(2, 64, 64, 128)
    out2 = blk2(x2, t_h)
    check(out2.shape == (2, 128, 64, 128),
          f"shape (2,128,64,128) (got {tuple(out2.shape)})")
    check(torch.isfinite(out2).all(), "all finite")

    # ── 10. TimeConditionedResBlock2D — backward ─────────────
    print("\n--- Test 10: TimeConditionedResBlock2D backward ---")
    x_g = torch.randn(2, 64, 32, 48, requires_grad=True)
    blk_g = TimeConditionedResBlock2D(64, 128, time_hidden_dim=256)
    out_g = blk_g(x_g, t_h)
    loss_g = out_g.mean()
    loss_g.backward()
    check(x_g.grad is not None, "input has grad")
    check(all(p.grad is not None for p in blk_g.parameters()),
          "block params have grad")

    # ── 11. AttentionBlock2D — shape unchanged ──────────────
    print("\n--- Test 11: AttentionBlock2D shape unchanged ---")
    attn = AttentionBlock2D(channels=128, num_heads=4)
    x_a = torch.randn(2, 128, 16, 32)
    out_a = attn(x_a)
    check(out_a.shape == (2, 128, 16, 32),
          f"shape (2,128,16,32) (got {tuple(out_a.shape)})")
    check(torch.isfinite(out_a).all(), "all finite")
    n_p_attn = sum(p.numel() for p in attn.parameters())
    print(f"  Attention params: {n_p_attn:,}")

    # ── 12. AttentionBlock2D — different resolution ─────────
    print("\n--- Test 12: AttentionBlock2D 256ch, 8 heads, 8×16 ---")
    attn2 = AttentionBlock2D(channels=256, num_heads=8)
    x_b = torch.randn(2, 256, 8, 16)
    out_b = attn2(x_b)
    check(out_b.shape == (2, 256, 8, 16),
          f"shape (2,256,8,16) (got {tuple(out_b.shape)})")
    check(torch.isfinite(out_b).all(), "all finite")

    # ── 13. AttentionBlock2D — backward ─────────────────────
    print("\n--- Test 13: AttentionBlock2D backward ---")
    attn_g = AttentionBlock2D(channels=64, num_heads=4)
    x_g = torch.randn(1, 64, 8, 16, requires_grad=True)
    out_g = attn_g(x_g)
    loss_g = out_g.mean()
    loss_g.backward()
    check(all(p.grad is not None for p in attn_g.parameters()),
          "all params have grad")

    # ── 14. AttentionBlock2D — without FFN ──────────────────
    print("\n--- Test 14: AttentionBlock2D no FFN ---")
    attn_nf = AttentionBlock2D(channels=128, num_heads=4, use_ffn=False)
    out_nf = attn_nf(x_a)
    check(out_nf.shape == (2, 128, 16, 32),
          f"no FFN: shape (2,128,16,32) (got {tuple(out_nf.shape)})")

    # ── 15. DownBlock2D — basic ─────────────────────────────
    print("\n--- Test 15: DownBlock2D [2,64,64,128] → [2,128,32,64] ---")
    down = DownBlock2D(64, 128, time_hidden_dim=256, num_res_blocks=2)
    x_d = torch.randn(2, 64, 64, 128)
    t_h = torch.randn(2, 256)
    x_down, skips = down(x_d, t_h)
    check(x_down.shape == (2, 128, 32, 64),
          f"x_down (2,128,32,64) (got {tuple(x_down.shape)})")
    check(len(skips) == 2, f"2 skip features (got {len(skips)})")
    for i, s in enumerate(skips):
        check(s.shape == (2, 128, 64, 128),
              f"skip[{i}] (2,128,64,128) (got {tuple(s.shape)})")
    check(torch.isfinite(x_down).all(), "all finite")
    n_p = sum(p.numel() for p in down.parameters())
    print(f"  DownBlock params: {n_p:,}")

    # ── 16. DownBlock2D — with attention ────────────────────
    print("\n--- Test 16: DownBlock2D with attention ---")
    down_a = DownBlock2D(128, 256, time_hidden_dim=256,
                         add_attention=True, attention_heads=4)
    x_a2 = torch.randn(2, 128, 32, 64)
    x_da, skips_a = down_a(x_a2, t_h)
    check(x_da.shape == (2, 256, 16, 32),
          f"shape (2,256,16,32) (got {tuple(x_da.shape)})")
    check(torch.isfinite(x_da).all(), "with attn: finite")

    # ── 17. UpBlock2D — basic ───────────────────────────────
    print("\n--- Test 17: UpBlock2D [2,256,16,32] + skip [2,128,32,64] → [2,128,32,64] ---")
    up = UpBlock2D(256, 128, 128, time_hidden_dim=256, num_res_blocks=2)
    x_u = torch.randn(2, 256, 16, 32)
    skip_u = torch.randn(2, 128, 32, 64)
    x_up = up(x_u, skip_u, t_h)
    check(x_up.shape == (2, 128, 32, 64),
          f"shape (2,128,32,64) (got {tuple(x_up.shape)})")
    check(torch.isfinite(x_up).all(), "all finite")

    # ── 18. UpBlock2D — odd sizes ───────────────────────────
    print("\n--- Test 18: UpBlock2D odd sizes align to skip ---")
    x_o = torch.randn(1, 128, 17, 33)
    skip_o = torch.randn(1, 64, 35, 67)
    up_o = UpBlock2D(128, 64, 64, time_hidden_dim=256)
    x_up_o = up_o(x_o, skip_o, torch.randn(1, 256))
    check(x_up_o.shape == (1, 64, 35, 67),
          f"upsampled to skip shape (1,64,35,67) (got {tuple(x_up_o.shape)})")
    check(torch.isfinite(x_up_o).all(), "odd sizes: finite")

    # ── 19. DownBlock + UpBlock backward ────────────────────
    print("\n--- Test 19: DownBlock + UpBlock backward ---")
    down_g = DownBlock2D(64, 128, time_hidden_dim=256)
    up_g = UpBlock2D(128, 128, 64, time_hidden_dim=256)
    x_g = torch.randn(2, 64, 64, 128, requires_grad=True)
    x_dg, skips_g = down_g(x_g, t_h)
    # skips_g[-1] = [2, 128, 64, 128], matches skip_channels=128
    x_ug = up_g(x_dg, skips_g[-1], t_h)
    check(x_ug.shape == (2, 64, 64, 128), "round-trip shape match")
    loss = x_ug.mean()
    loss.backward()
    check(all(p.grad is not None for p in down_g.parameters()),
          "DownBlock: params have grad")
    check(all(p.grad is not None for p in up_g.parameters()),
          "UpBlock: params have grad")

    # ── 20. ResidualUNetDenoiser — forward shape ────────────
    print("\n--- Test 20: ResidualUNetDenoiser forward shape ---")
    B, Hf, Wf = 2, 64, 128
    x_t = torch.randn(B, 1, Hf, Wf)
    t = torch.randint(0, 1000, (B,))
    context = torch.randn(B, 23, Hf, Wf)
    d0_low = torch.rand(B, Hf, Wf) * 47

    unet = ResidualUNetDenoiser(context_channels=23, base_channels=64,
                                 channel_mults=(1, 2, 4, 4),
                                 num_res_blocks=2, attention_levels=(2, 3))
    eps_pred = unet(x_t, t, context, d0_low)

    check(eps_pred.shape == (B, 1, Hf, Wf),
          f"eps_pred ({B},1,{Hf},{Wf}) (got {tuple(eps_pred.shape)})")
    check(torch.isfinite(eps_pred).all(), "eps_pred all finite")

    n_p = sum(p.numel() for p in unet.parameters())
    print(f"  ResidualUNetDenoiser params: {n_p:,}")

    # ── 21. ResidualUNetDenoiser — backward ────────────────
    print("\n--- Test 21: ResidualUNetDenoiser backward ---")
    x_t_g = torch.randn(1, 1, 32, 48, requires_grad=True)
    ctx_g = torch.randn(1, 23, 32, 48, requires_grad=True)
    d0_g = torch.rand(1, 32, 48, requires_grad=True) * 47

    unet_g = ResidualUNetDenoiser(context_channels=23, base_channels=32,
                                   channel_mults=(1, 2, 4),
                                   num_res_blocks=2, attention_levels=(2,))
    out_g = unet_g(x_t_g, torch.tensor([42]), ctx_g, d0_g)
    loss = out_g.mean()
    loss.backward()
    check(all(p.grad is not None for p in unet_g.parameters()),
          "all params have grad")

    # ── 22. ResidualUNetDenoiser — debug mode ───────────────
    print("\n--- Test 22: ResidualUNetDenoiser debug mode ---")
    unet_dbg = ResidualUNetDenoiser(context_channels=23, base_channels=32,
                                     channel_mults=(1, 2, 4),
                                     num_res_blocks=1, attention_levels=(2,),
                                     debug=True)
    out_dbg = unet_dbg(
        torch.randn(1, 1, 16, 32),
        torch.tensor([500]),
        torch.randn(1, 23, 16, 32),
        torch.rand(1, 16, 32) * 47,
    )
    check(out_dbg.shape == (1, 1, 16, 32), "debug: shape correct")

    # ── Summary ─────────────────────────────────────────────
    total = passed + failed
    print(f"\n{'=' * 55}")
    print(f"Results: {passed}/{total} passed")
    if failed:
        print(f"         {failed} FAILED")
    else:
        print("All tests passed.")
    print("=" * 55)
