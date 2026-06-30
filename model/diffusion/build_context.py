"""Config-driven CostContextBuilder factory.

    from model.diffusion.build_context import build_cost_context_builder

    ctx_builder = build_cost_context_builder(cfg)
    context = ctx_builder(prob, disp_low, F_L)
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from model.diffusion.cost_context import CostContextBuilder


def build_cost_context_builder(cfg):
    """Build a CostContextBuilder from a ConfigDict.

    Reads cfg.cost_context:
        use_probability_stats    (bool, default True)
        use_disp_context         (bool, default True)
        use_feature_context      (bool, default True)
        feature_context_channels (int, default 16)
        norm_type                ("gn" | "bn", default "gn")
        debug                    (bool, default False)

    Args:
        cfg:  ConfigDict.

    Returns:
        CostContextBuilder (nn.Module).
    """
    cc = cfg.get("cost_context", {})

    enabled = cc.get("enabled", True)
    if not enabled:
        print("[build_context] CostContextBuilder: disabled")
        return None

    use_prob_stats = cc.get("use_probability_stats", True)
    use_disp = cc.get("use_disp_context", True)
    use_feat = cc.get("use_feature_context", True)
    feat_ch = cc.get("feature_context_channels", 16)
    norm_type = cc.get("norm_type", "gn")
    debug = cc.get("debug", False)

    print(f"[build_context] CostContextBuilder")
    print(f"  prob_stats={use_prob_stats}, disp={use_disp}, "
          f"feat={use_feat}")
    print(f"  feature_context_channels={feat_ch}, "
          f"norm_type={norm_type}")

    return CostContextBuilder(
        feature_channels=cfg.feature.get("feature_channels", 64),
        feature_context_channels=feat_ch,
        norm_type=norm_type,
        use_probability_stats=use_prob_stats,
        use_disp_context=use_disp,
        use_feature_context=use_feat,
        debug=debug,
    )


# ═══════════════════════════════════════════════════════════════════════
# Self-test
# ═══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import torch
    import torch.nn.functional as F

    from utils.config import build_config

    print("=" * 55)
    print("build_cost_context_builder — Self Test")
    print("=" * 55)

    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)

    # 1. Build from config
    print("\n[1] Building from config ...")
    builder = build_cost_context_builder(cfg)
    assert builder is not None, "builder should not be None"

    # 2. Dummy forward
    print("\n[2] Dummy forward ...")
    B, D, H, W = 2, 48, 64, 128
    prob = F.softmax(torch.randn(B, D, H, W), dim=1)
    disp_low = torch.rand(B, H, W) * (D - 1)
    F_L = torch.randn(B, 64, H, W)

    expected_C = 23
    ctx = builder(prob, disp_low, F_L)
    assert ctx.shape == (B, expected_C, H, W), (
        f"context shape mismatch: expected ({B},{expected_C},{H},{W}), "
        f"got {tuple(ctx.shape)}"
    )
    print(f"  context: {tuple(ctx.shape)}  [OK]")
    print(f"  all finite: {torch.isfinite(ctx).all().item()}")

    # 3. Stats-only
    print("\n[3] Stats-only config ...")
    cfg.cost_context.use_feature_context = False
    builder3 = build_cost_context_builder(cfg)
    ctx3 = builder3(prob, disp_low, F_L)
    assert ctx3.shape == (B, 7, H, W), (
        f"stats-only: expected (2,7,64,128), got {tuple(ctx3.shape)}"
    )
    print(f"  context: {tuple(ctx3.shape)}  [OK]")

    print(f"\n{'=' * 55}")
    print("Self test passed.")
    print("=" * 55)
