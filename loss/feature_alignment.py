import torch
import torch.nn.functional as F

from model.diffusion.residual_target import mask_aware_downsample_disparity


def feature_alignment_ranking_loss(
    F_L,
    F_R,
    batch,
    feature_scale=4,
    margin=0.2,
    negative_offset=4.0,
):
    """Margin ranking loss for RGB/NIR features at GT correspondences.

    The loss is intentionally small and diagnostic-friendly: it compares
    cosine(F_L[y, x], F_R[y, x - d_gt]) against a nearby wrong disparity.
    """
    disp_gt = batch.get("disp_filtered", batch.get("disp_filtered_rect"))
    valid_gt = batch.get("valid_filtered", batch.get("valid_filtered_mask"))
    if disp_gt is None or valid_gt is None:
        return _zero_loss(F_L), {}

    disp_low, valid_low = mask_aware_downsample_disparity(
        disp_gt, valid_gt, feature_scale=feature_scale
    )
    b, c, h, w = F_L.shape
    device = F_L.device
    ys = torch.arange(h, device=device).view(1, h, 1).expand(b, h, w)
    xs = torch.arange(w, device=device).view(1, 1, w).expand(b, h, w)

    x_pos = torch.round(xs.float() - disp_low).long()
    x_neg = x_pos + int(round(float(negative_offset)))
    x_neg = torch.where(x_neg < w, x_neg, x_pos - int(round(float(negative_offset))))

    valid = (
        valid_low.bool()
        & torch.isfinite(disp_low)
        & (x_pos >= 0) & (x_pos < w)
        & (x_neg >= 0) & (x_neg < w)
        & (x_neg != x_pos)
    )
    if valid.sum() == 0:
        return _zero_loss(F_L), {"feature_align_valid_ratio": 0.0}

    batch_idx = torch.arange(b, device=device).view(b, 1, 1).expand(b, h, w)
    f_l = F_L.permute(0, 2, 3, 1)[valid]
    f_pos = F_R.permute(0, 2, 3, 1)[batch_idx[valid], ys[valid], x_pos[valid]]
    f_neg = F_R.permute(0, 2, 3, 1)[batch_idx[valid], ys[valid], x_neg[valid]]

    sim_pos = F.cosine_similarity(f_l, f_pos, dim=1)
    sim_neg = F.cosine_similarity(f_l, f_neg, dim=1)
    loss = F.relu(float(margin) - sim_pos + sim_neg).mean()

    with torch.no_grad():
        stats = {
            "feature_align_valid_ratio": valid.float().mean().item(),
            "feature_align_sim_pos": sim_pos.mean().item(),
            "feature_align_sim_neg": sim_neg.mean().item(),
            "feature_align_margin": (sim_pos - sim_neg).mean().item(),
            "feature_align_pos_gt_neg_ratio": (
                sim_pos > sim_neg
            ).float().mean().item(),
        }
    return loss, stats


def _zero_loss(ref):
    return ref.sum() * 0.0
