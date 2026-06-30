import os
import sys

import torch
import torch.nn as nn

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from model.diffusion.diffusion_encoder import ResidualDiffusionEncoder
from model.diffusion.residual_diffusion_refiner import ResidualDiffusionRefiner


class DummyContextBuilder(nn.Module):
    def forward(self, prob, disp_low, left_feature):
        b, _, h, w = left_feature.shape
        return torch.zeros(b, 3, h, w, device=left_feature.device)


class ZeroDenoiser(nn.Module):
    def forward(self, x_t, timesteps, context, disp_low):
        return torch.zeros_like(x_t)


def _baseline_outputs():
    return {
        "disp_pred": torch.full((2, 32, 40), 12.0),
        "disp_low": torch.full((2, 8, 10), 3.0),
        "prob": torch.full((2, 8, 8, 10), 0.125),
        "F_L": torch.randn(2, 4, 8, 10),
    }


def test_refiner_ddim_inference_is_no_gt_and_deterministic():
    refiner = ResidualDiffusionRefiner(
        context_builder=DummyContextBuilder(),
        target_builder=nn.Identity(),
        diffusion_encoder=ResidualDiffusionEncoder(num_timesteps=20),
        denoiser=ZeroDenoiser(),
        residual_clip_range=4.0,
        feature_scale=4,
        sampling_steps=4,
        sampling_eta=0.0,
        sampling_seed=123,
    )

    out_a = refiner.forward_infer(_baseline_outputs())
    out_b = refiner.forward_infer(_baseline_outputs())

    assert out_a["sampling_mode"] == "ddim"
    assert out_a["sampling_steps"] == 4
    assert out_a["used_gt_in_infer"] is False
    assert out_a["infer_available"] is True
    assert out_a["d_final"].shape == (2, 32, 40)
    assert torch.isfinite(out_a["d_final"]).all()
    assert torch.allclose(out_a["d_final"], out_b["d_final"])
    assert not torch.allclose(out_a["d_final"], out_a["d0"])


if __name__ == "__main__":
    test_refiner_ddim_inference_is_no_gt_and_deterministic()
    print("DDIM inference test passed.")
