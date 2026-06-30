import sys
import os

# Ensure project root is importable when this file is run directly
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch
import torch.nn as nn
import torchvision

from feature.resnet_fusion import ResNet34FusionBranch
from feature.weight_loader import load_resnet34_state_dict


def build_nir_resnet34_branch(weight_path: str) -> ResNet34FusionBranch:
    """Build a NIR ResNet34 fusion branch with pretrained weights.

    Steps:
        1. Build backbone:  torchvision.models.resnet34(weights=None)
        2. Load pretrained weights into backbone (conv1 = [64, 3, 7, 7]).
        3. Average conv1.weight over the input-channel dimension:
               [64, 3, 7, 7]  →  [64, 1, 7, 7]
        4. Replace backbone.conv1 with Conv2d(1, 64, ...) and assign
           the averaged weight.
        5. Wrap:  ResNet34FusionBranch(backbone)

    Args:
        weight_path: Path to the pretrained ResNet34 .bin file.

    Returns:
        ResNet34FusionBranch with 1-channel input, pretrained weights loaded.
    """
    # --- 1. Build backbone ---
    backbone = torchvision.models.resnet34(weights=None)
    print("Backbone built: torchvision.models.resnet34(weights=None)")

    # --- 2. Load pretrained weights ---
    state_dict = load_resnet34_state_dict(weight_path)
    missing, unexpected = backbone.load_state_dict(state_dict, strict=False)

    if missing:
        print(f"\n[WARNING] Missing keys ({len(missing)}):")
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
        print(f"[WARNING] Unexpected keys ({len(unexpected)}):")
        for k in unexpected:
            print(f"  (unexpected) {k}")
    else:
        print("No unexpected keys.")

    # --- 3. Convert conv1:  3-channel → 1-channel ---
    # At this point backbone.conv1.weight is [64, 3, 7, 7]
    rgb_conv1_weight = backbone.conv1.weight.data.clone()      # [64, 3, 7, 7]
    nir_conv1_weight = rgb_conv1_weight.mean(dim=1, keepdim=True)  # [64, 1, 7, 7]

    print(f"\nconv1 conversion:")
    print(f"  RGB conv1.weight:  {tuple(rgb_conv1_weight.shape)}")
    print(f"  NIR conv1.weight:  {tuple(nir_conv1_weight.shape)}  (mean over input channels)")

    # Replace the conv1 layer
    backbone.conv1 = nn.Conv2d(
        in_channels=1, out_channels=64,
        kernel_size=7, stride=2, padding=3, bias=False
    )
    backbone.conv1.weight.data.copy_(nir_conv1_weight)

    # Verify
    assert backbone.conv1.weight.shape == (64, 1, 7, 7), \
        f"conv1.weight shape mismatch: {tuple(backbone.conv1.weight.shape)}"
    assert backbone.conv1.in_channels == 1, \
        f"conv1.in_channels should be 1, got {backbone.conv1.in_channels}"

    print(f"  Verified: in_channels={backbone.conv1.in_channels}, "
          f"weight.shape={tuple(backbone.conv1.weight.shape)}")

    # --- 4. Wrap with fusion branch ---
    branch = ResNet34FusionBranch(backbone)
    print(f"\nWrapped in ResNet34FusionBranch.")
    print(f"Total params: {sum(p.numel() for p in branch.parameters()) / 1e6:.2f} M")

    return branch