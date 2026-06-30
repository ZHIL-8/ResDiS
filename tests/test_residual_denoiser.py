"""Unit tests for ResidualUNetDenoiser and its building blocks.

Run from project root:
    python tests/test_residual_denoiser.py
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch

from model.diffusion.residual_denoiser import (
    SinusoidalTimeEmbedding,
    TimeEmbeddingMLP,
    TimeConditionedResBlock2D,
    AttentionBlock2D,
    DownBlock2D,
    UpBlock2D,
    ResidualUNetDenoiser,
    build_residual_denoiser,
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
# Test 1: SinusoidalTimeEmbedding
# ═══════════════════════════════════════════════════════

def test_sinusoidal_embedding():
    print("\n--- Test 1: SinusoidalTimeEmbedding ---")
    emb = SinusoidalTimeEmbedding(time_embed_dim=128)
    t = torch.tensor([0, 1, 999], dtype=torch.long)
    out = emb(t)
    check(out.shape == (3, 128), f"shape (3,128) (got {tuple(out.shape)})")
    check(out.dtype == torch.float32, "dtype float32")
    check(torch.isfinite(out).all(), "all finite")

    # Different t → different embeddings
    diff = (out[0] - out[2]).abs().mean().item()
    check(diff > 0.5, f"t=0 vs t=999 differ (mean|diff|={diff:.4f})")


# ═══════════════════════════════════════════════════════
# Test 2: TimeConditionedResBlock2D
# ═══════════════════════════════════════════════════════

def test_resblock():
    print("\n--- Test 2: TimeConditionedResBlock2D ---")
    x = torch.randn(2, 64, 64, 128)
    t_h = torch.randn(2, 256)

    # Same channels
    blk = TimeConditionedResBlock2D(64, 64, time_hidden_dim=256)
    out = blk(x, t_h)
    check(out.shape == (2, 64, 64, 128),
          f"same ch: (2,64,64,128) (got {tuple(out.shape)})")
    check(torch.isfinite(out).all(), "same ch: finite")

    # Channel expansion
    blk2 = TimeConditionedResBlock2D(64, 128, time_hidden_dim=256)
    out2 = blk2(x, t_h)
    check(out2.shape == (2, 128, 64, 128),
          f"expand: (2,128,64,128) (got {tuple(out2.shape)})")
    check(torch.isfinite(out2).all(), "expand: finite")

    # Backward
    x_g = torch.randn(2, 64, 32, 48, requires_grad=True)
    blk_g = TimeConditionedResBlock2D(64, 128, time_hidden_dim=256)
    out_g = blk_g(x_g, t_h)
    out_g.mean().backward()
    check(all(p.grad is not None for p in blk_g.parameters()),
          "backward: params have grad")


# ═══════════════════════════════════════════════════════
# Test 3: AttentionBlock2D
# ═══════════════════════════════════════════════════════

def test_attention():
    print("\n--- Test 3: AttentionBlock2D ---")
    x = torch.randn(2, 128, 16, 32)
    attn = AttentionBlock2D(channels=128, num_heads=4)
    out = attn(x)
    check(out.shape == (2, 128, 16, 32),
          f"shape (2,128,16,32) (got {tuple(out.shape)})")
    check(torch.isfinite(out).all(), "finite")

    # Backward
    x_g = torch.randn(1, 64, 8, 16, requires_grad=True)
    a_g = AttentionBlock2D(channels=64, num_heads=4)
    a_g(x_g).mean().backward()
    check(all(p.grad is not None for p in a_g.parameters()),
          "backward OK")


# ═══════════════════════════════════════════════════════
# Test 4: DownBlock2D
# ═══════════════════════════════════════════════════════

def test_downblock():
    print("\n--- Test 4: DownBlock2D ---")
    x = torch.randn(2, 64, 64, 128)
    t_h = torch.randn(2, 256)
    down = DownBlock2D(64, 128, time_hidden_dim=256, num_res_blocks=2)
    x_down, skips = down(x, t_h)

    check(x_down.shape == (2, 128, 32, 64),
          f"x_down (2,128,32,64) (got {tuple(x_down.shape)})")
    check(len(skips) == 2, f"2 skips (got {len(skips)})")
    for i, s in enumerate(skips):
        check(s.shape == (2, 128, 64, 128),
              f"skip[{i}] (2,128,64,128) (got {tuple(s.shape)})")
    check(torch.isfinite(x_down).all(), "finite")


# ═══════════════════════════════════════════════════════
# Test 5: UpBlock2D
# ═══════════════════════════════════════════════════════

def test_upblock():
    print("\n--- Test 5: UpBlock2D ---")
    x = torch.randn(2, 256, 16, 32)
    skip = torch.randn(2, 128, 32, 64)
    t_h = torch.randn(2, 256)
    up = UpBlock2D(256, 128, 128, time_hidden_dim=256, num_res_blocks=2)
    out = up(x, skip, t_h)
    check(out.shape == (2, 128, 32, 64),
          f"shape (2,128,32,64) (got {tuple(out.shape)})")
    check(torch.isfinite(out).all(), "finite")


# ═══════════════════════════════════════════════════════
# Test 6: ResidualUNetDenoiser full forward
# ═══════════════════════════════════════════════════════

def test_unet_full_forward():
    print("\n--- Test 6: ResidualUNetDenoiser full forward ---")
    B, Hf, Wf = 2, 64, 128
    x_t = torch.randn(B, 1, Hf, Wf)
    t = torch.randint(0, 1000, (B,))
    ctx = torch.randn(B, 23, Hf, Wf)
    d0 = torch.rand(B, Hf, Wf) * 47

    unet = ResidualUNetDenoiser(context_channels=23, base_channels=64,
                                 channel_mults=(1, 2, 4, 4),
                                 num_res_blocks=2, attention_levels=(2, 3))
    eps_pred = unet(x_t, t, ctx, d0)

    check(eps_pred.shape == (B, 1, Hf, Wf),
          f"eps_pred ({B},1,{Hf},{Wf}) (got {tuple(eps_pred.shape)})")
    check(torch.isfinite(eps_pred).all(), "finite")

    n_p = sum(p.numel() for p in unet.parameters())
    check(n_p > 1_000_000, f"params > 1M: {n_p:,}")


# ═══════════════════════════════════════════════════════
# Test 7: finite check
# ═══════════════════════════════════════════════════════

def test_finite():
    print("\n--- Test 7: finite check — all blocks ---")
    t_h = torch.randn(2, 256)

    # ResBlock
    out_r = TimeConditionedResBlock2D(64, 64, 256)(torch.randn(2, 64, 32, 48), t_h)
    check(torch.isfinite(out_r).all(), "ResBlock: finite")

    # Attention
    out_a = AttentionBlock2D(128, 4)(torch.randn(2, 128, 8, 16))
    check(torch.isfinite(out_a).all(), "Attention: finite")

    # DownBlock
    out_d, _ = DownBlock2D(64, 128, 256)(torch.randn(2, 64, 32, 48), t_h)
    check(torch.isfinite(out_d).all(), "DownBlock: finite")

    # UpBlock
    out_u = UpBlock2D(128, 64, 64, 256)(torch.randn(2, 128, 16, 24),
                                         torch.randn(2, 64, 32, 48), t_h)
    check(torch.isfinite(out_u).all(), "UpBlock: finite")

    # Full U-Net
    unet = ResidualUNetDenoiser(context_channels=23, base_channels=32,
                                 channel_mults=(1, 2, 4),
                                 num_res_blocks=1, attention_levels=(2,))
    out = unet(torch.randn(1, 1, 16, 32), torch.tensor([42]),
               torch.randn(1, 23, 16, 32), torch.rand(1, 16, 32) * 47)
    check(torch.isfinite(out).all(), "UNet: finite")


# ═══════════════════════════════════════════════════════
# Test 8: backward
# ═══════════════════════════════════════════════════════

def test_backward():
    print("\n--- Test 8: backward through U-Net ---")
    x_t_g = torch.randn(1, 1, 32, 48, requires_grad=True)
    ctx_g = torch.randn(1, 23, 32, 48, requires_grad=True)
    d0_g = (torch.rand(1, 32, 48) * 47).requires_grad_(True)

    unet = ResidualUNetDenoiser(context_channels=23, base_channels=32,
                                 channel_mults=(1, 2, 4),
                                 num_res_blocks=1, attention_levels=(2,))
    out = unet(x_t_g, torch.tensor([42]), ctx_g, d0_g)
    out.mean().backward()

    check(x_t_g.grad is not None, "x_t has grad")
    check(ctx_g.grad is not None, "context has grad")
    check(d0_g.grad is not None, "d0 has grad")
    check(all(p.grad is not None for p in unet.parameters()),
          "all UNet params have grad")


# ═══════════════════════════════════════════════════════
# Test 9: odd shape
# ═══════════════════════════════════════════════════════

def test_odd_shape():
    print("\n--- Test 9: odd shape [1,1,63,127] ---")
    B, Hf, Wf = 1, 63, 127
    x_t = torch.randn(B, 1, Hf, Wf)
    t = torch.tensor([500], dtype=torch.long)
    ctx = torch.randn(B, 23, Hf, Wf)
    d0 = torch.rand(B, Hf, Wf) * 47

    unet = ResidualUNetDenoiser(context_channels=23, base_channels=32,
                                 channel_mults=(1, 2, 4),
                                 num_res_blocks=1, attention_levels=(2,))
    eps_pred = unet(x_t, t, ctx, d0)

    check(eps_pred.shape == (B, 1, Hf, Wf),
          f"eps_pred ({B},1,{Hf},{Wf}) (got {tuple(eps_pred.shape)})")
    check(torch.isfinite(eps_pred).all(), "odd shape: finite")


# ═══════════════════════════════════════════════════════
# Test 10: config build
# ═══════════════════════════════════════════════════════

def test_config_build():
    print("\n--- Test 10: build from config ---")
    from utils.config import build_config

    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    if not os.path.exists(cfg_path):
        print("  [SKIP] config not found")
        return

    cfg = build_config(cfg_path)
    unet = build_residual_denoiser(cfg)

    B, Hf, Wf = 2, 64, 128
    eps = unet(torch.randn(B, 1, Hf, Wf),
               torch.randint(0, 1000, (B,)),
               torch.randn(B, 23, Hf, Wf),
               torch.rand(B, Hf, Wf) * 47)
    check(eps.shape == (B, 1, Hf, Wf),
          f"config build: eps_pred ({B},1,{Hf},{Wf})")
    check(torch.isfinite(eps).all(), "config build: finite")


# ═══════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════

def main():
    global _passed, _failed

    print("=" * 55)
    print("ResidualDenoiser — Unit Tests")
    print("=" * 55)

    tests = [
        test_sinusoidal_embedding,
        test_resblock,
        test_attention,
        test_downblock,
        test_upblock,
        test_unet_full_forward,
        test_finite,
        test_backward,
        test_odd_shape,
        test_config_build,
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
