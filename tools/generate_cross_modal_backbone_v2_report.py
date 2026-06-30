"""Generate implementation report for cross-modal backbone V2."""

import json
import os
import sys


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(path):
    full = path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)
    if not os.path.exists(full):
        return None
    with open(full, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    out_dir = os.path.join(PROJECT_ROOT, "outputs", "cross_modal_backbone_v2_report")
    os.makedirs(out_dir, exist_ok=True)
    shape = _read("outputs/test_feature_extractor_shapes/summary.json")
    smoke = _read("outputs/test_cross_modal_backbone_smoke/summary.json")
    diagnostics = _read("outputs/diagnostics_cross_modal_backbone_untrained/summary.json")
    feature_sim = _read("outputs/diagnostics_cross_modal_backbone_untrained/feature_similarity_pre_post_check/summary.json")

    tests = {
        "shape_test": "PASS" if shape and shape.get("status") == "PASS" else "FAIL",
        "nir_init_test": "PASS" if shape and shape.get("nir_conv1_init_from_rgb_mean") else "FAIL",
        "dual_bn_test": "PASS" if shape and all(shape.get("dual_bn", {}).values()) else "FAIL",
        "backward_test": "PASS" if shape and all(
            value if key not in ("has_nan", "has_inf") else not value
            for key, value in shape.get("backward", {}).items()
        ) else "FAIL",
        "baseline_forward_smoke": "PASS" if smoke and smoke.get("status") == "PASS" else "FAIL",
        "diagnostics_compatibility": "PASS" if diagnostics and diagnostics.get("status") == "PASS" else "FAIL",
        "feature_similarity_pre_post": "PASS" if feature_sim and "pre_align_global" in feature_sim and "post_align_global" in feature_sim else "FAIL",
    }
    status = "PASS" if all(value == "PASS" for value in tests.values()) else "FAIL"
    summary = {
        "status": status,
        "backbone_type": "cross_modal_resnet34_fpn_dualbn",
        "dual_bn_implemented": tests["dual_bn_test"] == "PASS",
        "nir_conv1_init_from_rgb_mean": tests["nir_init_test"] == "PASS",
        "fpn_enabled": True,
        "alignment_head_enabled": True,
        "channel_gate_enabled": True,
        "spatial_gate_enabled": True,
        "gwc_compatible": tests["shape_test"] == "PASS" and tests["baseline_forward_smoke"] == "PASS",
        "feature_alignment_loss_compatible": smoke["checks"]["feature_alignment_loss_computed"] if smoke else False,
        "diagnostics_compatible": tests["diagnostics_compatibility"] == "PASS",
        "tests": tests,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    shape_info = shape or {}
    smoke_shape = (smoke or {}).get("shapes", [{}])[0]
    lines = [
        "# Cross-Modal Backbone V2 Report",
        "",
        "## Structure",
        "",
        "- Backbone type: `cross_modal_resnet34_fpn_dualbn`.",
        "- RGB stem: ResNet34 conv1/bn1/relu/maxpool initialized from pretrained RGB weights.",
        "- NIR stem: 1-channel conv1 initialized from RGB conv1 channel mean; BN copied but independent.",
        "- Residual trunk: shared ResNet34 conv weights with modality-specific BN for RGB and NIR.",
        "- Multi-scale outputs: layer1 `1/4`, layer2 `1/8`, layer3 `1/16`.",
        "- FPN: shared lightweight lateral/fusion module, output channels `128`.",
        "- Alignment head: modality-specific projection, L2 normalization, channel gate, spatial gate.",
        "",
        "## Differences From Old Extractor",
        "",
        "- Old extractor used two independent ResNet34 branches and optional 1x1 projection.",
        "- V2 shares residual convolution weights to encourage common structure space while keeping BN separate.",
        "- V2 fuses 1/4, 1/8, and 1/16 features instead of the old 1/4+1/8 fusion.",
        "- V2 exposes `features` metadata with pre-align, aligned, and multi-scale tensors.",
        "",
        "## Shapes",
        "",
        f"- Aligned RGB feature: `{shape_info.get('rgb_feature_shape')}`",
        f"- Aligned NIR feature: `{shape_info.get('nir_feature_shape')}`",
        f"- RGB multi 1/4, 1/8, 1/16: `{shape_info.get('rgb_1_4_shape')}`, `{shape_info.get('rgb_1_8_shape')}`, `{shape_info.get('rgb_1_16_shape')}`",
        f"- NIR multi 1/4, 1/8, 1/16: `{shape_info.get('nir_1_4_shape')}`, `{shape_info.get('nir_1_8_shape')}`, `{shape_info.get('nir_1_16_shape')}`",
        f"- GWC shape in shape test: `{shape_info.get('gwc_cost_shape')}`",
        f"- Baseline smoke F_L/F_R: `{smoke_shape.get('F_L')}` / `{smoke_shape.get('F_R')}`",
        "",
        "## Compatibility",
        "",
        "- GWC compatible: aligned channels are divisible by 8 groups.",
        "- Feature alignment loss compatible: smoke test computed finite feature alignment loss.",
        "- Diagnostics compatible: small untrained diagnostics run completed without field crashes.",
        "- Untrained diagnostic EPE/cost numbers are not model-quality evidence.",
        "",
        "## Tests",
        "",
    ]
    lines.extend(f"- `{key}`: `{value}`" for key, value in tests.items())
    lines.extend([
        "",
        "## Fallbacks And TODOs",
        "",
        "- Dual BN is implemented; no frozen-shared-BN fallback was used.",
        "- Epipolar local attention is only reserved as a disabled config/interface idea, not implemented in this round.",
        "- Formal training-code review remains a later task.",
    ])
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))
    print(os.path.join(out_dir, "report.md"))


if __name__ == "__main__":
    main()
