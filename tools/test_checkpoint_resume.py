"""Smoke-test baseline, diffusion_refiner, and joint checkpoint resume paths."""

import argparse
import json
import os
import sys

import torch


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.build_model import build_residual_diffusion_stereo
from utils.checkpoint import load_checkpoint, save_checkpoint, validate_checkpoint_schema
from utils.diagnostic_dataset import build_diagnostic_config, build_diagnostic_dataset


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def _state_equal(a, b):
    if a.keys() != b.keys():
        return False
    return all(torch.equal(a[k].detach().cpu(), b[k].detach().cpu()) for k in a)


def _batch_to_device(batch, device):
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return {k: (v.unsqueeze(0) if torch.is_tensor(v) else [v]) for k, v in moved.items()}


def _write_diffusion_checkpoint(path, model, optimizer, scheduler, scaler):
    ckpt = {
        "checkpoint_version": 2,
        "checkpoint_type": "diffusion_refiner",
        "epoch": 3,
        "global_step": 17,
        "baseline_model_state_dict": model.baseline.state_dict(),
        "refiner_state_dict": model.refiner.state_dict(),
        "denoiser_state_dict": model.refiner.denoiser.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "metrics": {"loss_diff": 1.23},
    }
    validate_checkpoint_schema(ckpt)
    torch.save(ckpt, path)


def parse_args():
    parser = argparse.ArgumentParser(description="Test checkpoint resume schemas.")
    parser.add_argument("--config", default="config/baseline_hourglass.yaml")
    parser.add_argument("--output-dir", default="outputs/test_checkpoint_resume")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = _abs(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device(args.device)

    cfg = build_diagnostic_config(args.config)
    cfg.train.stage = "diffusion_frozen"
    cfg.residual_diffusion_stereo.stage = "diffusion_frozen"
    cfg.residual_diffusion_stereo.freeze_baseline_in_diffusion = True

    _, dataset, _, _, _ = build_diagnostic_dataset(
        args.config,
        split="diagnostic_all",
        use_all_available=True,
        max_samples=1,
        crop_mode="center",
    )
    batch = _batch_to_device(dataset[0], device)

    model_a = build_residual_diffusion_stereo(cfg).to(device)
    model_a.set_stage("diffusion_frozen")
    optimizer_a = torch.optim.AdamW(
        [p for p in model_a.parameters() if p.requires_grad], lr=1e-4
    )
    scheduler_a = torch.optim.lr_scheduler.StepLR(optimizer_a, step_size=1)
    scaler_a = torch.cuda.amp.GradScaler(enabled=False)

    out = model_a(batch, mode="diffusion_frozen")
    out["loss_diff"].backward()
    optimizer_a.step()
    scheduler_a.step()

    baseline_path = os.path.join(output_dir, "baseline_resume.pt")
    diffusion_path = os.path.join(output_dir, "diffusion_refiner_resume.pt")
    joint_path = os.path.join(output_dir, "joint_resume.pt")
    save_checkpoint(
        baseline_path,
        model_a.baseline,
        optimizer=None,
        scheduler=None,
        scaler=None,
        epoch=3,
        global_step=17,
        metrics={"epe_filtered": 9.99},
        checkpoint_type="baseline",
    )
    _write_diffusion_checkpoint(diffusion_path, model_a, optimizer_a, scheduler_a, scaler_a)
    save_checkpoint(
        joint_path,
        model_a,
        optimizer=optimizer_a,
        scheduler=scheduler_a,
        scaler=scaler_a,
        epoch=3,
        global_step=17,
        metrics={"loss": 1.23},
        checkpoint_type="joint",
    )

    model_b = build_residual_diffusion_stereo(cfg).to(device)
    load_checkpoint(diffusion_path, model_b, strict=True, map_location=device)
    optimizer_b = torch.optim.AdamW(
        [p for p in model_b.parameters() if p.requires_grad], lr=1e-4
    )
    scheduler_b = torch.optim.lr_scheduler.StepLR(optimizer_b, step_size=1)
    scaler_b = torch.cuda.amp.GradScaler(enabled=False)
    ckpt = load_checkpoint(
        diffusion_path,
        model_b,
        optimizer=optimizer_b,
        scheduler=scheduler_b,
        scaler=scaler_b,
        strict=True,
        map_location=device,
    )
    model_b.set_stage("diffusion_frozen")
    with torch.no_grad():
        forward_ok = torch.isfinite(model_b(batch, mode="infer")["d_final"]).all().item()

    model_c = build_residual_diffusion_stereo(cfg).to(device)
    load_checkpoint(joint_path, model_c, strict=True, map_location=device)

    summary = {
        "status": "PASS",
        "checks": {
            "baseline_checkpoint_written": os.path.exists(baseline_path),
            "diffusion_checkpoint_written": os.path.exists(diffusion_path),
            "joint_checkpoint_written": os.path.exists(joint_path),
            "diffusion_schema_valid": ckpt.get("checkpoint_type") == "diffusion_refiner",
            "epoch_restored": ckpt.get("epoch") == 3,
            "global_step_restored": ckpt.get("global_step") == 17,
            "baseline_state_restored": _state_equal(
                model_a.baseline.state_dict(), model_b.baseline.state_dict()
            ),
            "refiner_state_restored": _state_equal(
                model_a.refiner.state_dict(), model_b.refiner.state_dict()
            ),
            "optimizer_restored": len(optimizer_b.state_dict().get("state", {})) > 0,
            "scheduler_restored": scheduler_b.state_dict().get("last_epoch") == scheduler_a.state_dict().get("last_epoch"),
            "infer_forward_after_resume_finite": bool(forward_ok),
            "joint_state_restored": _state_equal(model_a.state_dict(), model_c.state_dict()),
        },
        "paths": {
            "baseline": baseline_path,
            "diffusion_refiner": diffusion_path,
            "joint": joint_path,
        },
    }
    summary["status"] = "PASS" if all(summary["checks"].values()) else "FAIL"
    path = os.path.join(output_dir, "summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
