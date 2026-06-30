"""Non-diffusion stereo baseline.

Composes feature extraction, GWC volume building, 3D cost aggregation,
soft-argmin regression, and disparity upsampling into a single nn.Module.

No diffusion, no residual refinement, no denoiser.
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch
import torch.nn as nn

from model.disparity_regression import upsample_disparity


class StereoBaseline(nn.Module):
    """End-to-end RGB-NIR stereo matching baseline.

    Pipeline:
        left_rgb, right_nir
          → feature extractor → F_L, F_R
          → GWC volume builder → gwc_volume
          → 3D cost aggregation → cost
          → soft-argmin → prob, disp_low
          → upsample ×4 → disp_pred

    Args:
        feature_extractor:    RGBNIRResNet34FeatureExtractor (or compatible).
        volume_builder:       GWCVolumeBuilder.
        cost_aggregation:     CostAggregation3D.
        disparity_regression: SoftArgminRegression.
        max_disp:             maximum disparity at original image scale.
        feature_scale:        down-sampling factor (default 4).
        debug:                if True, print per-stage shapes and statistics.
    """

    def __init__(self, feature_extractor, volume_builder, cost_aggregation,
                 disparity_regression, max_disp=192, feature_scale=4,
                 debug=False):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.volume_builder = volume_builder
        self.cost_aggregation = cost_aggregation
        self.disparity_regression = disparity_regression
        self.max_disp = max_disp
        self.feature_scale = feature_scale
        self.debug = debug

        # Baseline controls extractor debug; must be off for clean (F_L, F_R) output.
        self.feature_extractor.debug = False

    def forward(self, left_rgb_rect, right_nir_rect):
        """Forward pass.

        Args:
            left_rgb_rect:   [B, 3, H, W]  float32  [0, 1]
            right_nir_rect:  [B, 1, H, W]  float32  [0, 1]

        Returns:
            dict with keys: disp_pred, disp_low, prob, cost, gwc_volume,
                            F_L, F_R
        """
        B, _, H, W = left_rgb_rect.shape

        # --- 1. Input validation ---
        assert left_rgb_rect.dim() == 4, (
            f"left_rgb_rect must be 4-D [B,3,H,W], got {left_rgb_rect.dim()}-D"
        )
        assert right_nir_rect.dim() == 4, (
            f"right_nir_rect must be 4-D [B,1,H,W], got {right_nir_rect.dim()}-D"
        )
        assert left_rgb_rect.shape[1] == 3, (
            f"left_rgb_rect must have 3 channels, got {left_rgb_rect.shape[1]}"
        )
        assert right_nir_rect.shape[1] == 1, (
            f"right_nir_rect must have 1 channel, got {right_nir_rect.shape[1]}"
        )

        if self.debug:
            self._print_tensor("left_rgb_rect", left_rgb_rect)

        # --- 2. Feature extraction ---
        F_L, F_R = self.feature_extractor(left_rgb_rect, right_nir_rect)
        F_L_raw, F_R_raw = F_L, F_R
        feature_alignment = {
            "enabled": False,
            "use_projected_for_matching": False,
        }
        if hasattr(self.feature_extractor, "get_alignment_features"):
            F_L_proj, F_R_proj, feature_alignment = (
                self.feature_extractor.get_alignment_features(F_L, F_R)
            )
            if feature_alignment.get("use_projected_for_matching", False):
                F_L, F_R = F_L_proj, F_R_proj
        features = {
            "rgb_pre_align": feature_alignment.get("rgb_pre_align", F_L_raw),
            "nir_pre_align": feature_alignment.get("nir_pre_align", F_R_raw),
            "rgb_aligned": feature_alignment.get("rgb_aligned", F_L),
            "nir_aligned": feature_alignment.get("nir_aligned", F_R),
            "rgb_multi": feature_alignment.get("rgb_multi", {}),
            "nir_multi": feature_alignment.get("nir_multi", {}),
        }

        assert F_L.shape == F_R.shape, (
            f"F_L {tuple(F_L.shape)} != F_R {tuple(F_R.shape)}"
        )
        Hf, Wf = F_L.shape[2], F_L.shape[3]

        if self.debug:
            self._print_tensor("F_L", F_L)
            self._print_tensor("F_R", F_R)

        # --- 3. GWC volume ---
        gwc_volume = self.volume_builder(F_L, F_R)
        D_feat = gwc_volume.shape[2]

        assert gwc_volume.shape == (B, 8, D_feat, Hf, Wf), (
            f"gwc_volume shape mismatch: expected ({B},8,{D_feat},{Hf},{Wf}), "
            f"got {tuple(gwc_volume.shape)}"
        )

        if self.debug:
            self._print_tensor("gwc_volume", gwc_volume)

        # --- 4. 3D cost aggregation ---
        cost = self.cost_aggregation(gwc_volume)

        assert cost.shape == (B, D_feat, Hf, Wf), (
            f"cost shape mismatch: expected ({B},{D_feat},{Hf},{Wf}), "
            f"got {tuple(cost.shape)}"
        )

        if self.debug:
            self._print_tensor("cost", cost)

        # --- 5. Soft-argmin regression ---
        prob, disp_low = self.disparity_regression(cost)

        assert prob.shape == (B, D_feat, Hf, Wf), (
            f"prob shape mismatch: expected ({B},{D_feat},{Hf},{Wf}), "
            f"got {tuple(prob.shape)}"
        )
        assert disp_low.shape == (B, Hf, Wf), (
            f"disp_low shape mismatch: expected ({B},{Hf},{Wf}), "
            f"got {tuple(disp_low.shape)}"
        )

        if self.debug:
            self._print_tensor("prob", prob.unsqueeze(1))
            self._print_tensor("disp_low", disp_low)

        # --- 6. Upsample → original resolution ---
        disp_pred = upsample_disparity(
            disp_low, target_size=(H, W), feature_scale=self.feature_scale
        )

        assert disp_pred.shape == (B, H, W), (
            f"disp_pred shape mismatch: expected ({B},{H},{W}), "
            f"got {tuple(disp_pred.shape)}"
        )

        if self.debug:
            self._print_tensor("disp_pred", disp_pred)

        # --- 7. Finite check on all outputs ---
        for name, t in [("F_L", F_L), ("F_R", F_R),
                         ("gwc_volume", gwc_volume),
                         ("cost", cost),
                         ("prob", prob),
                         ("disp_low", disp_low),
                         ("disp_pred", disp_pred)]:
            assert torch.isfinite(t).all(), f"{name} contains NaN or Inf"

        return {
            "disp_pred":   disp_pred,    # [B, H, W]
            "disp_low":    disp_low,     # [B, Hf, Wf]
            "prob":        prob,         # [B, D, Hf, Wf]
            "cost":        cost,         # [B, D, Hf, Wf]
            "gwc_volume":  gwc_volume,   # [B, 8, D, Hf, Wf]
            "F_L":         F_L,          # [B, 64, Hf, Wf]
            "F_R":         F_R,          # [B, 64, Hf, Wf]
            "F_L_raw":     F_L_raw,      # pre-alignment projection
            "F_R_raw":     F_R_raw,
            "feature_alignment": feature_alignment,
            "features": feature_alignment.get("features", features),
        }

    # ------------------------------------------------------------------
    # Debug helper
    # ------------------------------------------------------------------

    @staticmethod
    def _print_tensor(name, t):
        """Print shape, min, max, mean, std for a tensor."""
        v = t.float()
        print(f"  [{name}]  shape={tuple(t.shape)}  "
              f"min={v.min().item():.4f}  max={v.max().item():.4f}  "
              f"mean={v.mean().item():.4f}  std={v.std().item():.4f}")
