"""Soft-argmin disparity regression from aggregated cost volume.

Input:  cost     [B, D, Hf, Wf]
Output: prob     [B, D, Hf, Wf]
        disp_low [B, Hf, Wf]  (feature-scale disparity)

Utility:
    disp_full = upsample_disparity(disp_low, target_size, feature_scale)

No cost aggregation, no loss, no diffusion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftArgminRegression(nn.Module):
    """Differentiable soft-argmin disparity regression.

    prob     = softmax(-cost, dim=1)
    disp_low = sum_d prob[:, d] * d

    disp_low is in feature-map pixels.  Multiply by feature_scale to get
    original-image disparity.

    Args:
        max_disp:      maximum disparity at original image scale (e.g. 192).
        feature_scale: down-sampling factor from image to features (default 4).
    """

    def __init__(self, max_disp=192, feature_scale=4):
        super().__init__()
        assert max_disp % feature_scale == 0, (
            f"max_disp ({max_disp}) must be divisible by feature_scale ({feature_scale})"
        )
        D_feat = max_disp // feature_scale
        self.max_disp = max_disp
        self.feature_scale = feature_scale
        self.D_feat = D_feat

        # disparity candidates: [D_feat] → [1, D_feat, 1, 1] for broadcasting
        candidates = torch.arange(D_feat, dtype=torch.float32)
        self.register_buffer('candidates', candidates.view(1, D_feat, 1, 1))

    def forward(self, cost):
        assert cost.dim() == 4, (
            f"cost must be 4-D [B,D,H,W], got {cost.dim()}-D"
        )
        B, D, H, W = cost.shape
        assert D == self.D_feat, (
            f"Expected D={self.D_feat} (max_disp={self.max_disp} // "
            f"feature_scale={self.feature_scale}), got D={D}"
        )

        prob = F.softmax(-cost, dim=1)                    # [B, D, H, W]

        assert prob.shape == cost.shape, (
            f"prob shape {tuple(prob.shape)} != cost shape {tuple(cost.shape)}"
        )

        disp_low = (prob * self.candidates).sum(dim=1)    # [B, H, W]

        assert disp_low.shape == (B, H, W), (
            f"disp_low shape mismatch: expected ({B},{H},{W}), "
            f"got {tuple(disp_low.shape)}"
        )

        return prob, disp_low


def upsample_disparity(disp_low, target_size, feature_scale=4):
    """Upsample feature-scale disparity to original image resolution.

    Args:
        disp_low:      [B, Hf, Wf]  feature-map-scale disparity.
        target_size:   (H, W)       target image resolution.
        feature_scale: int          down-sampling factor (default 4).

    Returns:
        disp_full:  [B, H, W]  original-image-scale disparity.
    """
    assert disp_low.dim() == 3, (
        f"disp_low must be 3-D [B,Hf,Wf], got {disp_low.dim()}-D"
    )

    H_out, W_out = target_size

    disp_low_4d = disp_low.unsqueeze(1)                         # [B, 1, Hf, Wf]
    disp_up = F.interpolate(disp_low_4d, size=(H_out, W_out),
                           mode='bilinear', align_corners=False) # [B, 1, H, W]
    disp_up = disp_up.squeeze(1)                                 # [B, H, W]
    disp_full = disp_up * feature_scale

    assert disp_full.shape == (disp_low.shape[0], H_out, W_out), (
        f"disp_full shape mismatch: expected ({disp_low.shape[0]},{H_out},{W_out}), "
        f"got {tuple(disp_full.shape)}"
    )
    return disp_full
