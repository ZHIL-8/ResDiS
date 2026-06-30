import torch
import torch.nn as nn


def groupwise_correlation(fea_l, fea_r, num_groups, check_finite=False):
    """Group-wise correlation between two feature maps.

    Splits the channel dimension into ``num_groups`` groups, computes
    element-wise product within each group, then averages over the
    channels inside each group.

    Args:
        fea_l:        [B, C, H, W]
        fea_r:        [B, C, H, W]
        num_groups:   number of groups (must evenly divide C).
        check_finite: if True, assert inputs and output are all-finite.

    Returns:
        corr:  [B, num_groups, H, W]
    """
    # --- Input validation ---
    assert fea_l.dim() == 4, f"fea_l must be 4-D, got {fea_l.dim()}-D"
    assert fea_r.dim() == 4, f"fea_r must be 4-D, got {fea_r.dim()}-D"
    assert fea_l.shape == fea_r.shape, \
        f"Shape mismatch: fea_l {tuple(fea_l.shape)} vs fea_r {tuple(fea_r.shape)}"

    B, C, H, W = fea_l.shape
    assert C % num_groups == 0, \
        f"num_groups ({num_groups}) must evenly divide channels ({C})"

    if check_finite:
        assert torch.isfinite(fea_l).all(), "fea_l contains NaN / Inf"
        assert torch.isfinite(fea_r).all(), "fea_r contains NaN / Inf"

    # --- Group-wise correlation ---
    ch_per_group = C // num_groups

    corr = fea_l * fea_r                              # [B, C, H, W]
    corr = corr.reshape(B, num_groups, ch_per_group, H, W)
    corr = corr.mean(dim=2)                           # [B, num_groups, H, W]

    if check_finite:
        assert torch.isfinite(corr).all(), "corr contains NaN / Inf"

    return corr


def build_gwc_volume(fea_l, fea_r, max_disp, feature_scale=4, num_groups=8,
                     check_finite=False):
    """Build a group-wise correlation cost volume over disparity candidates.

    Left-view convention:  x_right = x_left - disparity.

    For each disparity d (in feature-map pixels), the left feature map is
    cropped from column d onward and compared with the right feature map
    cropped up to column Wf - d.  Invalid regions (where no overlap exists)
    are left as zeros.

    Args:
        fea_l:         [B, C, Hf, Wf]
        fea_r:         [B, C, Hf, Wf]
        max_disp:      maximum disparity at original image scale (e.g. 192).
        feature_scale: down-sampling factor from image to features (default 4).
        num_groups:    number of channel groups for correlation (default 8).
        check_finite:  if True, assert inputs and volume are all-finite
                       (checked once before the loop and once after, never
                       inside the disparity loop — no training slowdown).

    Returns:
        volume:  [B, num_groups, max_disp // feature_scale, Hf, Wf]
                 contiguous, zeros in invalid regions.
    """
    # --- Input validation ---
    assert fea_l.dim() == 4, f"fea_l must be 4-D, got {fea_l.dim()}-D"
    assert fea_r.dim() == 4, f"fea_r must be 4-D, got {fea_r.dim()}-D"
    assert fea_l.shape == fea_r.shape, \
        f"Shape mismatch: fea_l {tuple(fea_l.shape)} vs fea_r {tuple(fea_r.shape)}"

    B, C, Hf, Wf = fea_l.shape
    assert C % num_groups == 0, \
        f"num_groups ({num_groups}) must evenly divide channels ({C})"
    assert max_disp % feature_scale == 0, \
        f"max_disp ({max_disp}) must be divisible by feature_scale ({feature_scale})"

    if check_finite:
        assert torch.isfinite(fea_l).all(), "fea_l contains NaN / Inf"
        assert torch.isfinite(fea_r).all(), "fea_r contains NaN / Inf"

    D_feat = max_disp // feature_scale    # disparity levels in feature space

    # Pre-allocate (same device / dtype as input)
    volume = fea_l.new_zeros(B, num_groups, D_feat, Hf, Wf)

    for d in range(D_feat):
        if d == 0:
            corr = groupwise_correlation(fea_l, fea_r, num_groups)
            volume[:, :, d, :, :] = corr                # full spatial extent
        else:
            # x_right = x_left - d
            #   left  at column (d + u)   →  right  at column u
            left_slice = fea_l[:, :, :, d:]             # [B, C, Hf, Wf - d]
            right_slice = fea_r[:, :, :, :-d]            # [B, C, Hf, Wf - d]
            corr = groupwise_correlation(left_slice, right_slice, num_groups)
            volume[:, :, d, :, d:] = corr               # valid region

    if check_finite:
        assert torch.isfinite(volume).all(), "volume contains NaN / Inf"

    return volume.contiguous()


class GWCVolumeBuilder(nn.Module):
    """Group-wise correlation cost volume builder (parameter-free nn.Module).

    Wraps :func:`build_gwc_volume` so it can be placed inside a larger
    network.  The builder has no learnable parameters.

    Args:
        max_disp:      maximum disparity at original image scale (e.g. 192).
        feature_scale: down-sampling factor from image to features (default 4).
        num_groups:    number of channel groups for correlation (default 8).
    """

    def __init__(self, max_disp, feature_scale=4, num_groups=8):
        super().__init__()
        assert max_disp % feature_scale == 0, \
            f"max_disp ({max_disp}) must be divisible by feature_scale ({feature_scale})"
        self.max_disp = max_disp
        self.feature_scale = feature_scale
        self.num_groups = num_groups

    def forward(self, fea_l, fea_r, check_finite=False):
        """Build the group-wise correlation volume.

        Args:
            fea_l:        [B, C, Hf, Wf]
            fea_r:        [B, C, Hf, Wf]
            check_finite: passed through to :func:`build_gwc_volume`.

        Returns:
            volume:  [B, num_groups, max_disp // feature_scale, Hf, Wf]
        """
        return build_gwc_volume(
            fea_l, fea_r,
            self.max_disp, self.feature_scale, self.num_groups,
            check_finite=check_finite,
        )
