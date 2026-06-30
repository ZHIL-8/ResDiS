"""Run one FP32 and one AMP-compatible baseline training step."""

import argparse
import os
import sys

import torch
from torch.cuda.amp import GradScaler, autocast

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from loss.resdis_loss import build_resdis_loss
from model.build_model import build_residual_diffusion_stereo
from tools.pretrain_check_utils import first_batch, scalar, write_json
from training.optim import build_optimizer, build_scheduler, set_training_stage
from training.utils import compute_grad_norm, clip_gradients


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--split-file", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def run_step(cfg, batch, device, use_amp):
    cfg.train.stage = "baseline"
    cfg.residual_diffusion_stereo.stage = "baseline"
    model = build_residual_diffusion_stereo(cfg).to(device)
    set_training_stage(model, cfg)
    loss_fn = build_resdis_loss(cfg)
    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer, steps_per_epoch=1)
    scaler = GradScaler(enabled=use_amp and device.type == "cuda")
    optimizer.zero_grad(set_to_none=True)
    model.train()
    with autocast(enabled=use_amp and device.type == "cuda"):
        outputs = model(batch, mode="baseline")
        loss_out = loss_fn(outputs, batch)
        loss = loss_out["total_loss"]
    if scaler.is_enabled():
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
    else:
        loss.backward()
    grad_norm = compute_grad_norm(model)
    clip_gradients(model, cfg.train.get("grad_clip", 0.0))
    if scaler.is_enabled():
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    if scheduler and scheduler.get("scheduler"):
        scheduler["scheduler"].step()
    finite = bool(torch.isfinite(loss).item()) and bool(torch.isfinite(outputs["d0"]).all().item())
    return {
        "pass": finite,
        "loss_total": scalar(loss),
        "loss_base": scalar(loss_out.get("loss_base")),
        "loss_feature_align": scalar(loss_out.get("loss_feature_align")),
        "grad_norm": float(grad_norm),
        "scaler_enabled": bool(scaler.is_enabled()),
        "scaler_state_keys": list(scaler.state_dict().keys()),
    }


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg, _, batch, data_meta = first_batch(
        args.config,
        args.split_file,
        batch_size=args.batch_size,
        device=str(device),
        preferred_split="train",
        crop_mode="center",
    )
    fp32 = run_step(cfg, batch, device, use_amp=False)
    amp = run_step(cfg, batch, device, use_amp=True)
    summary = {
        "status": "PASS" if fp32["pass"] and amp["pass"] else "FAIL",
        "device": str(device),
        "amp_requested": True,
        "amp_runtime_enabled": bool(device.type == "cuda"),
        "data": data_meta,
        "fp32_step": fp32,
        "amp_step": amp,
    }
    write_json(os.path.join(args.output_dir, "summary.json"), summary)
    print(summary)
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
