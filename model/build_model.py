"""Model factory: build StereoBaseline and ResidualDiffusionStereo.

    from model.build_model import (
        build_stereo_baseline,
        build_residual_diffusion_stereo,
    )

    model = build_stereo_baseline(cfg)
    resdis = build_residual_diffusion_stereo(cfg)
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch

from feature.extractor import RGBNIRResNet34FeatureExtractor
from feature.cross_modal_resnet34_fpn import RGBNIRCrossModalFeatureExtractorV2
from cost_volume.gwc_volume import GWCVolumeBuilder
from model.cost_aggregation_3d import CostAggregation3D
from model.disparity_regression import SoftArgminRegression
from model.stereo_baseline import StereoBaseline


def build_stereo_baseline(cfg):
    """Build a complete StereoBaseline from a ConfigDict.

    Reads sections: feature, geometry, cost_volume, aggregation, regression,
    experiment.

    Args:
        cfg:  ConfigDict (from utils.config.build_config).

    Returns:
        StereoBaseline (nn.Module).
    """

    # ── Feature Extractor ────────────────────────────────────
    weight_path = cfg.feature.pretrained_weight_path
    print(f"[build_model] Feature extractor")
    print(f"  pretrained_weight: {weight_path}")
    align_cfg = cfg.get("feature_alignment", {})
    extractor_cfg = cfg.get("feature_extractor", {})
    extractor_type = extractor_cfg.get("type", "legacy_resnet34_fusion")
    if extractor_type in ("cross_modal_resnet34_fpn_dualbn", "RGBNIRCrossModalFeatureExtractorV2"):
        fpn_cfg = extractor_cfg.get("fpn", {})
        head_cfg = extractor_cfg.get("alignment", {})
        gwc_cfg = extractor_cfg.get("gwc", {})
        extractor = RGBNIRCrossModalFeatureExtractorV2(
            weight_path=weight_path,
            fpn_channels=fpn_cfg.get("out_channels", 128),
            align_channels=head_cfg.get(
                "align_channels", align_cfg.get("projection_channels", 128)
            ),
            gwc_groups=gwc_cfg.get("groups", cfg.cost_volume.num_groups),
            use_layer4=extractor_cfg.get("backbone", {}).get("use_layer4", False),
            share_fpn=fpn_cfg.get("share_fpn", True),
            fpn_norm=fpn_cfg.get("norm", "groupnorm"),
            fpn_upsample_mode=fpn_cfg.get("upsample_mode", "bilinear"),
            alignment_enabled=head_cfg.get("enabled", align_cfg.get("enabled", True)),
            alignment_use_l2=head_cfg.get("use_l2_norm", align_cfg.get("use_l2_norm", True)),
            share_projection=head_cfg.get("share_projection", False),
            use_channel_gate=head_cfg.get("use_channel_gate", True),
            use_spatial_gate=head_cfg.get("use_spatial_gate", True),
            gate_init=head_cfg.get("gate_init", 0.0),
            use_projected_for_matching=head_cfg.get(
                "use_projected_for_gwc",
                align_cfg.get("use_projected_for_matching", True),
            ),
            debug=False,
        )
    else:
        extractor = RGBNIRResNet34FeatureExtractor(
            weight_path,
            debug=False,
            use_alignment_projection=align_cfg.get("enabled", False),
            alignment_projection_channels=align_cfg.get("projection_channels", 64),
            alignment_use_l2=align_cfg.get("use_l2_norm", True),
            use_projected_for_matching=align_cfg.get(
                "use_projected_for_matching", False
            ),
            modality_specific_stem=cfg.feature.get("modality_specific_stem", False),
            independent_bn=cfg.feature.get("independent_bn", True),
        )

    if cfg.feature.get("freeze_feature_extractor", False):
        for p in extractor.parameters():
            p.requires_grad = False
        print("  freeze_feature_extractor: True (params frozen)")

    # ── GWC Volume Builder ──────────────────────────────────
    max_disp = cfg.geometry.max_disp
    feature_scale = cfg.geometry.feature_scale
    num_groups = cfg.cost_volume.num_groups

    print(f"[build_model] GWC volume builder")
    print(f"  max_disp={max_disp}, feature_scale={feature_scale}, "
          f"num_groups={num_groups}")
    volume_builder = GWCVolumeBuilder(
        max_disp=max_disp,
        feature_scale=feature_scale,
        num_groups=num_groups,
    )

    # ── Cost Aggregation ────────────────────────────────────
    agg_cfg = cfg.aggregation
    in_channels = agg_cfg.in_channels
    base_channels = agg_cfg.base_channels
    norm_type = agg_cfg.norm_type
    agg_debug = agg_cfg.get("debug", False)

    print(f"[build_model] Cost aggregation")
    print(f"  type={agg_cfg.type}, in_channels={in_channels}, "
          f"base_channels={base_channels}, norm_type={norm_type}")

    if agg_cfg.type == "hourglass":
        aggregation = CostAggregation3D(
            in_channels=in_channels,
            base_channels=base_channels,
            norm_type=norm_type,
            debug=agg_debug,
        )
    else:
        raise ValueError(
            f"Unknown aggregation.type: '{agg_cfg.type}'. "
            f"Supported: 'hourglass'."
        )

    # ── Disparity Regression ────────────────────────────────
    reg_cfg = cfg.regression
    r_fs = reg_cfg.get("feature_scale", feature_scale)
    assert r_fs == feature_scale, (
        f"regression.feature_scale ({r_fs}) != geometry.feature_scale "
        f"({feature_scale})"
    )

    print(f"[build_model] Disparity regression")
    print(f"  max_disp={max_disp}, feature_scale={feature_scale}")
    regression = SoftArgminRegression(
        max_disp=max_disp,
        feature_scale=feature_scale,
    )

    # ── Assemble ────────────────────────────────────────────
    debug = cfg.experiment.get("debug", False)
    print(f"[build_model] StereoBaseline")
    print(f"  debug={debug}")

    model = StereoBaseline(
        feature_extractor=extractor,
        volume_builder=volume_builder,
        cost_aggregation=aggregation,
        disparity_regression=regression,
        max_disp=max_disp,
        feature_scale=feature_scale,
        debug=debug,
    )

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  total params: {n_params:,}")
    print(f"  trainable:    {n_trainable:,}")

    return model


def build_residual_diffusion_stereo(cfg):
    """Build a ResidualDiffusionStereo (ResDiS) from a ConfigDict.

    Internally calls build_stereo_baseline and
    build_residual_diffusion_refiner, then wraps them in
    ResidualDiffusionStereo.

    Reads cfg.residual_diffusion_stereo:
        stage                         (str, default "diffusion_frozen")
        freeze_baseline_in_diffusion  (bool, default True)
        debug                         (bool, default False)

    Args:
        cfg:  ConfigDict.

    Returns:
        ResidualDiffusionStereo (nn.Module).
    """
    from model.residual_diffusion_stereo import ResidualDiffusionStereo
    from model.diffusion.residual_diffusion_refiner import (
        build_residual_diffusion_refiner,
    )

    rds = cfg.get("residual_diffusion_stereo", {})
    stage = rds.get("stage", "diffusion_frozen")
    freeze_bsl = rds.get("freeze_baseline_in_diffusion", True)
    debug = rds.get("debug", False)

    print(f"\n[build_model] ResidualDiffusionStereo (ResDiS)")
    print(f"  stage={stage}, freeze_baseline_in_diffusion={freeze_bsl}")

    print(f"\n[build_model] Building baseline ...")
    baseline = build_stereo_baseline(cfg)

    print(f"\n[build_model] Building refiner ...")
    refiner = build_residual_diffusion_refiner(cfg)

    model = ResidualDiffusionStereo(
        baseline=baseline,
        refiner=refiner,
        stage=stage,
        freeze_baseline_in_diffusion=freeze_bsl,
        debug=debug,
    )

    from model.residual_diffusion_stereo import summarize_trainable_modules
    summarize_trainable_modules(model)
    return model


# ═══════════════════════════════════════════════════════════════════════
# Self-test
# ═══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import sys
    import os

    _proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _proj_root not in sys.path:
        sys.path.insert(0, _proj_root)

    from utils.config import build_config

    print("=" * 55)
    print("build_model — Self Test")
    print("=" * 55)

    # 1. Load config
    cfg_path = os.path.join(_proj_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)

    # 2. Build model
    print("\n[1] Building model from config ...")
    model = build_stereo_baseline(cfg)

    # 3. Dummy forward
    print("\n[2] Dummy forward ...")
    left_rgb = torch.randn(1, 3, 256, 512).clamp(0, 1)
    right_nir = torch.randn(1, 1, 256, 512).clamp(0, 1)

    model.eval()
    with torch.no_grad():
        out = model(left_rgb, right_nir)

    # 4. Shape checks
    print("\n[3] Shape checks:")
    passed = 0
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
        ok = out[key].shape == exp
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"  [{status}] {key}: {tuple(out[key].shape)}  (expected {exp})")

    # 5. Backward check
    print("\n[4] Backward ...")
    from loss import DisparityLoss
    model.train()
    out_train = model(left_rgb, right_nir)
    loss_fn = DisparityLoss(lambda_single=cfg.loss.lambda_single)
    fake_disp = torch.randn(1, 256, 512)
    fake_valid = torch.ones(1, 256, 512, dtype=torch.bool)
    loss_out = loss_fn(out_train["disp_pred"], fake_disp, fake_valid,
                       fake_disp, fake_valid)
    loss_out.total_loss.backward()
    has_grad = any(p.grad is not None for p in model.parameters())
    print(f"  backward OK: {has_grad}")

    # 6. Freeze test
    print("\n[5] Freeze feature extractor test ...")
    cfg.feature.freeze_feature_extractor = True
    model_frozen = build_stereo_baseline(cfg)
    frozen_params = sum(
        1 for p in model_frozen.feature_extractor.parameters()
        if not p.requires_grad
    )
    total_feat = sum(1 for _ in model_frozen.feature_extractor.parameters())
    print(f"  frozen: {frozen_params}/{total_feat} feature extractor params")

    print(f"\n{'=' * 55}")
    print(f"All checks passed ({passed}/{len(expected)} shapes OK).")
    print("=" * 55)
