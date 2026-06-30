import sys
import os

# Ensure project root is importable when this file is run directly
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch
import torch.nn as nn
import torch.nn.functional as F

from feature.rgb_branch import build_rgb_resnet34_branch
from feature.nir_branch import build_nir_resnet34_branch


class RGBNIRResNet34FeatureExtractor(nn.Module):
    """RGB–NIR cross-modal feature extractor.

    Two independent ResNet34 fusion branches:
        - self.rgb_branch:  3-channel RGB input  →  F_L  [B, 64, H/4, W/4]
        - self.nir_branch:  1-channel NIR input  →  F_R  [B, 64, H/4, W/4]

    Both branches apply channel-wise L2 normalization on output.

    Args:
        weight_path: Path to the pretrained ResNet34 .bin file.
        debug:       If True, prints intermediate shapes and statistics
                     during forward. Does NOT affect gradient flow.
    """

    def __init__(self, weight_path: str, debug: bool = False,
                 use_alignment_projection: bool = False,
                 alignment_projection_channels: int = 64,
                 alignment_use_l2: bool = True,
                 use_projected_for_matching: bool = False,
                 modality_specific_stem: bool = False,
                 independent_bn: bool = True):
        super().__init__()
        self.debug = debug
        self.use_alignment_projection = bool(use_alignment_projection)
        self.alignment_use_l2 = bool(alignment_use_l2)
        self.use_projected_for_matching = bool(use_projected_for_matching)
        self.modality_specific_stem = bool(modality_specific_stem)
        self.independent_bn = bool(independent_bn)

        print("=" * 55)
        print("Building RGBNIRResNet34FeatureExtractor")
        print("=" * 55)

        print("\n[1/2] RGB branch (3-channel) ...")
        self.rgb_branch = build_rgb_resnet34_branch(weight_path)

        print("\n[2/2] NIR branch (1-channel) ...")
        self.nir_branch = build_nir_resnet34_branch(weight_path)

        if self.use_alignment_projection:
            self.rgb_alignment_proj = nn.Conv2d(
                64, alignment_projection_channels, kernel_size=1
            )
            self.nir_alignment_proj = nn.Conv2d(
                64, alignment_projection_channels, kernel_size=1
            )
        else:
            self.rgb_alignment_proj = None
            self.nir_alignment_proj = None

        print("\n" + "=" * 55)
        total = sum(p.numel() for p in self.parameters()) / 1e6
        print(f"Total params: {total:.2f} M  (two branches, unshared)")
        if self.use_alignment_projection:
            print("Alignment projection: ON")
            print(f"  channels: {alignment_projection_channels}")
            print(f"  L2 normalize: {self.alignment_use_l2}")
            print(f"  use for matching: {self.use_projected_for_matching}")
        if self.modality_specific_stem:
            print("Modality-specific stem interface: ON")
            print(f"  independent_bn: {self.independent_bn}")
        if debug:
            print(f"Debug mode:    ON  (intermediate shapes & stats will be printed)")
        print("=" * 55)

    def forward(self, left_rgb: torch.Tensor, right_nir: torch.Tensor):
        """Forward pass.

        Args:
            left_rgb:   [B, 3, H, W]
            right_nir:  [B, 1, H, W]

        Returns:
            F_L:  [B, 64, H/4, W/4]
            F_R:  [B, 64, H/4, W/4]
        """
        # --- Input validation ---
        assert left_rgb.dim() == 4, \
            f"left_rgb must be 4-D [B,C,H,W], got {left_rgb.dim()}-D"
        assert right_nir.dim() == 4, \
            f"right_nir must be 4-D [B,C,H,W], got {right_nir.dim()}-D"
        assert left_rgb.shape[1] == 3, \
            f"left_rgb must have 3 channels, got {left_rgb.shape[1]}"
        assert right_nir.shape[1] == 1, \
            f"right_nir must have 1 channel, got {right_nir.shape[1]}"

        if self.debug:
            print("\n" + "─" * 55)
            print("[DEBUG] RGBNIRResNet34FeatureExtractor.forward")
            print("─" * 55)
            print(f"  left_rgb  shape:  {tuple(left_rgb.shape)}")
            print(f"  right_nir shape:  {tuple(right_nir.shape)}")

        # --- Feature extraction ---
        if self.debug:
            # Run with intermediate feature maps for printing
            F_L, rgb_feat1, rgb_feat2 = self.rgb_branch(
                left_rgb, return_intermediates=True
            )
            F_R, nir_feat1, nir_feat2 = self.nir_branch(
                right_nir, return_intermediates=True
            )

            print(f"\n  ── RGB branch ──")
            print(f"  feat1 (layer1):  {tuple(rgb_feat1.shape)}")
            print(f"  feat2 (layer2):  {tuple(rgb_feat2.shape)}")
            print(f"  F_L output:      {tuple(F_L.shape)}")
            print(f"  F_L min / max / mean:  "
                  f"{F_L.min().item():.4f} / {F_L.max().item():.4f} / "
                  f"{F_L.mean().item():.4f}")

            print(f"\n  ── NIR branch ──")
            print(f"  feat1 (layer1):  {tuple(nir_feat1.shape)}")
            print(f"  feat2 (layer2):  {tuple(nir_feat2.shape)}")
            print(f"  F_R output:      {tuple(F_R.shape)}")
            print(f"  F_R min / max / mean:  "
                  f"{F_R.min().item():.4f} / {F_R.max().item():.4f} / "
                  f"{F_R.mean().item():.4f}")
            print("─" * 55 + "\n")
        else:
            F_L = self.rgb_branch(left_rgb)
            F_R = self.nir_branch(right_nir)

        # --- Output validation ---
        assert F_L.shape == F_R.shape, \
            f"Shape mismatch: F_L {tuple(F_L.shape)} vs F_R {tuple(F_R.shape)}"

        for name, F in [('F_L', F_L), ('F_R', F_R)]:
            assert torch.isfinite(F).all(), \
                f"{name} contains NaN or Inf"

        return F_L, F_R

    def get_alignment_features(self, F_L, F_R):
        """Return optional projected matching features and alignment metadata."""
        if not self.use_alignment_projection:
            return F_L, F_R, {
                "enabled": False,
                "use_projected_for_matching": False,
            }

        F_L_proj = self.rgb_alignment_proj(F_L)
        F_R_proj = self.nir_alignment_proj(F_R)
        if self.alignment_use_l2:
            F_L_proj = F.normalize(F_L_proj, p=2, dim=1)
            F_R_proj = F.normalize(F_R_proj, p=2, dim=1)

        return F_L_proj, F_R_proj, {
            "enabled": True,
            "use_projected_for_matching": self.use_projected_for_matching,
            "F_L_projected": F_L_proj,
            "F_R_projected": F_R_proj,
        }
