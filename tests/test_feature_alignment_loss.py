import torch

from loss.feature_alignment import feature_alignment_ranking_loss


def _batch(h=16, w=20, disp=8.0):
    return {
        "disp_filtered": torch.full((1, h, w), disp),
        "valid_filtered": torch.ones(1, h, w, dtype=torch.bool),
    }


def test_feature_alignment_loss_is_finite_and_backward():
    F_L = torch.randn(1, 64, 4, 5, requires_grad=True)
    F_R = torch.randn(1, 64, 4, 5, requires_grad=True)

    loss, stats = feature_alignment_ranking_loss(
        F_L, F_R, _batch(), feature_scale=4
    )

    assert loss.dim() == 0
    assert torch.isfinite(loss)
    assert "feature_align_valid_ratio" in stats
    loss.backward()
    assert F_L.grad is not None
    assert F_R.grad is not None


def test_feature_alignment_loss_zero_when_no_valid_correspondence():
    F_L = torch.randn(1, 64, 4, 5, requires_grad=True)
    F_R = torch.randn(1, 64, 4, 5, requires_grad=True)
    batch = {
        "disp_filtered": torch.full((1, 16, 20), 1000.0),
        "valid_filtered": torch.ones(1, 16, 20, dtype=torch.bool),
    }

    loss, stats = feature_alignment_ranking_loss(F_L, F_R, batch)

    assert loss.item() == 0.0
    assert stats["feature_align_valid_ratio"] == 0.0
