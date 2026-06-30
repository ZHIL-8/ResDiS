"""Stereo geometry helpers shared by datasets, losses, and diagnostics."""

from __future__ import annotations

from typing import Optional

import torch


def build_stereo_valid_mask(
    disp_gt: torch.Tensor,
    base_valid_mask: torch.Tensor,
    max_disp: Optional[float] = None,
    width: Optional[int] = None,
    scale: float = 1.0,
    min_disp: float = 0.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Filter a disparity supervision mask with stereo correspondence bounds.

    Args:
        disp_gt: [H,W] or [B,H,W] disparity values. Values are interpreted in
            full-resolution pixels unless ``scale`` is set. The right image
            coordinate at this tensor resolution is ``x - disp_gt / scale``.
        base_valid_mask: [H,W] or [B,H,W] base validity mask.
        max_disp: Optional maximum disparity in full-resolution pixels.
        width: Optional right-image width at the same tensor resolution as
            ``disp_gt``. Defaults to ``disp_gt.shape[-1]``.
        scale: Coordinate scale between disparity units and tensor pixels.
            Use 1.0 for full-resolution masks. Use 4.0 when checking a
            feature-grid mask against full-resolution disparity values.
        min_disp: Minimum accepted disparity in full-resolution pixels.
        eps: Numerical tolerance for lower/upper comparisons.

    Returns:
        Boolean mask with the same shape as ``disp_gt``.
    """
    if disp_gt.dim() not in (2, 3):
        raise ValueError(
            f"disp_gt must be [H,W] or [B,H,W], got {tuple(disp_gt.shape)}"
        )
    if base_valid_mask.shape != disp_gt.shape:
        raise ValueError(
            f"base_valid_mask shape {tuple(base_valid_mask.shape)} does not "
            f"match disp_gt shape {tuple(disp_gt.shape)}"
        )
    if scale <= 0:
        raise ValueError(f"scale must be > 0, got {scale}")

    disp = disp_gt.float()
    valid = base_valid_mask.bool() & torch.isfinite(disp)
    valid = valid & (disp >= float(min_disp) - eps)
    if max_disp is not None:
        valid = valid & (disp <= float(max_disp) + eps)

    W = int(width) if width is not None else int(disp.shape[-1])
    x = torch.arange(W, device=disp.device, dtype=disp.dtype)
    if disp.dim() == 2:
        x = x.view(1, W).expand_as(disp)
    else:
        x = x.view(1, 1, W).expand_as(disp)

    x_right = x - disp / float(scale)
    valid = valid & (x_right >= -eps) & (x_right < float(W) - eps)
    return valid


def stereo_mask_stats(
    before_mask: torch.Tensor,
    after_mask: torch.Tensor,
) -> dict:
    """Return compact before/after statistics for a mask filtering step."""
    before = before_mask.bool()
    after = after_mask.bool()
    total = before.numel()
    before_count = int(before.sum().item())
    after_count = int(after.sum().item())
    removed_count = int((before & ~after).sum().item())
    return {
        "valid_before": before_count,
        "valid_after": after_count,
        "removed": removed_count,
        "valid_ratio_before": before_count / max(total, 1),
        "valid_ratio_after": after_count / max(total, 1),
        "removed_ratio_of_before": removed_count / max(before_count, 1),
    }
