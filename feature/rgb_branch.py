import sys
import os

# Ensure project root is importable when this file is run directly
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch
import torchvision

from feature.resnet_fusion import ResNet34FusionBranch
from feature.weight_loader import load_resnet34_state_dict


def build_rgb_resnet34_branch(weight_path: str) -> ResNet34FusionBranch:
    """Build an RGB ResNet34 fusion branch with pretrained weights.

    Steps:
        1. Build backbone:  torchvision.models.resnet34(weights=None)
        2. Load weights:     load_resnet34_state_dict(weight_path)
        3. Load into backbone, report missing / unexpected keys
        4. Wrap:             ResNet34FusionBranch(backbone)

    Args:
        weight_path: Path to the pretrained ResNet34 .bin file.

    Returns:
        ResNet34FusionBranch with 3-channel input, pretrained weights loaded.
    """
    # --- 1. Build backbone ---
    backbone = torchvision.models.resnet34(weights=None)
    print(f"Backbone built: torchvision.models.resnet34(weights=None)")

    # --- 2. Load pretrained state_dict ---
    state_dict = load_resnet34_state_dict(weight_path)

    # --- 3. Load weights, report key mismatches ---
    missing, unexpected = backbone.load_state_dict(state_dict, strict=False)

    if missing:
        print(f"\n[WARNING] Missing keys ({len(missing)}):")
        # Only flag non-fc keys as real issues
        non_fc_missing = [k for k in missing if not k.startswith('fc.')]
        for k in missing:
            print(f"  (missing)  {k}")
        if non_fc_missing:
            raise RuntimeError(
                f"Unexpected missing keys (non-fc): {non_fc_missing}"
            )
    else:
        print("No missing keys.")

    if unexpected:
        print(f"\n[WARNING] Unexpected keys ({len(unexpected)}):")
        for k in unexpected:
            print(f"  (unexpected) {k}")
    else:
        print("No unexpected keys.")

    print(f"Pretrained weights loaded from: {weight_path}")

    # --- 4. Wrap with fusion branch ---
    branch = ResNet34FusionBranch(backbone)
    print(f"Wrapped in ResNet34FusionBranch.")
    print(f"Total params: {sum(p.numel() for p in branch.parameters()) / 1e6:.2f} M")

    return branch