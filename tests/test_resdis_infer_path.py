import torch
import torch.nn as nn

from model.residual_diffusion_stereo import ResidualDiffusionStereo
from utils.checkpoint import load_checkpoint


class DummyBaseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm2d(3)
        self.weight = nn.Parameter(torch.ones(()))

    def forward(self, left, right):
        b, _, h, w = left.shape
        hf, wf = h // 4, w // 4
        d0 = torch.full((b, h, w), 3.0, device=left.device)
        d0_low = torch.full((b, hf, wf), 0.75, device=left.device)
        return {
            "disp_pred": d0,
            "disp_low": d0_low,
            "prob": torch.ones(b, 4, hf, wf, device=left.device) / 4.0,
            "cost": torch.zeros(b, 4, hf, wf, device=left.device),
            "F_L": torch.zeros(b, 2, hf, wf, device=left.device),
            "F_R": torch.zeros(b, 2, hf, wf, device=left.device),
            "gwc_volume": torch.zeros(b, 1, 4, hf, wf, device=left.device),
        }


class DummyRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.full((), 2.0))

    def forward_infer(self, baseline_outputs):
        d0 = baseline_outputs["disp_pred"]
        d0_low = baseline_outputs["disp_low"]
        residual_low = torch.full_like(d0_low, 0.25)
        return {
            "residual_pred_low": residual_low,
            "d_final_low": d0_low + residual_low,
            "d_final": d0 + 1.0,
            "sampling_mode": "ddim",
            "sampling_steps": 4,
            "used_gt_in_infer": False,
            "infer_available": True,
        }

    def forward_train(self, baseline_outputs, batch):
        raise AssertionError("forward_train must not run in infer/sample mode")


def _batch():
    return {
        "left_rgb": torch.rand(1, 3, 16, 20),
        "right_nir": torch.rand(1, 1, 16, 20),
        "disp_filtered": torch.rand(1, 16, 20),
        "valid_filtered": torch.ones(1, 16, 20, dtype=torch.bool),
    }


def test_infer_path_does_not_use_gt_and_preserves_sampler_output():
    model = ResidualDiffusionStereo(
        DummyBaseline(), DummyRefiner(), stage="sample"
    )
    out = model(_batch())

    assert out["mode"] == "sample"
    assert out["infer_available"] is True
    assert out["used_gt_in_infer"] is False
    assert out["sampling_steps"] == 4
    assert out["sampling_mode"] == "ddim"
    assert torch.allclose(out["d_final"], out["d0"] + 1.0)


def test_diffusion_frozen_train_keeps_baseline_eval():
    model = ResidualDiffusionStereo(
        DummyBaseline(), DummyRefiner(), stage="diffusion_frozen"
    )
    model.train()

    assert model.training is True
    assert model.baseline.training is False
    assert model.refiner.training is True


def test_diffusion_checkpoint_resume_restores_split_schema(tmp_path):
    model = ResidualDiffusionStereo(
        DummyBaseline(), DummyRefiner(), stage="diffusion_frozen"
    )
    optimizer = torch.optim.SGD(model.refiner.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    optimizer.zero_grad()
    loss = model.refiner.weight.pow(2)
    loss.backward()
    optimizer.step()
    scheduler.step()

    ckpt_path = tmp_path / "diffusion_last.pt"
    torch.save(
        {
            "checkpoint_type": "diffusion_refiner",
            "checkpoint_version": 2,
            "epoch": 3,
            "global_step": 7,
            "baseline_model_state_dict": model.baseline.state_dict(),
            "refiner_state_dict": model.refiner.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "metrics": {"teacher_forced_final_epe_filtered": 1.23},
        },
        ckpt_path,
    )

    restored = ResidualDiffusionStereo(
        DummyBaseline(), DummyRefiner(), stage="diffusion_frozen"
    )
    restored.refiner.weight.data.fill_(99.0)
    optimizer2 = torch.optim.SGD(restored.refiner.parameters(), lr=0.1)
    scheduler2 = torch.optim.lr_scheduler.StepLR(optimizer2, step_size=1)

    ckpt = load_checkpoint(
        ckpt_path,
        model=restored,
        optimizer=optimizer2,
        scheduler=scheduler2,
        strict=True,
    )

    assert ckpt["epoch"] == 3
    assert ckpt["global_step"] == 7
    assert torch.allclose(restored.refiner.weight, model.refiner.weight)
    assert scheduler2.state_dict()["last_epoch"] == scheduler.state_dict()[
        "last_epoch"
    ]
