"""Verify baseline Cross-Modal V2 checkpoint save/resume semantics."""

import argparse
import os
import sys

import torch
from torch.cuda.amp import GradScaler

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from loss.resdis_loss import build_resdis_loss
from model.build_model import build_residual_diffusion_stereo
from tools.pretrain_check_utils import first_batch, scalar, write_json
from training.optim import build_optimizer, build_scheduler, set_training_stage
from utils.checkpoint import load_checkpoint, strip_module_prefix


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--split-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def one_step(model, optimizer, scheduler_info, scaler, loss_fn, batch, device):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    out = model(batch, mode="baseline")
    loss_out = loss_fn(out, batch)
    loss = loss_out["total_loss"]
    loss.backward()
    optimizer.step()
    if scheduler_info and scheduler_info.get("scheduler"):
        scheduler_info["scheduler"].step()
    return {"loss_total": scalar(loss), "loss_base": scalar(loss_out.get("loss_base"))}


def state_max_abs_diff(a, b):
    max_diff = 0.0
    mismatch = []
    for key, va in a.items():
        if key not in b:
            mismatch.append(key)
            continue
        vb = b[key]
        if torch.is_tensor(va):
            diff = (va.detach().cpu() - vb.detach().cpu()).abs().max().item()
            max_diff = max(max_diff, float(diff))
    return max_diff, mismatch


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg, loader, batch, data_meta = first_batch(
        args.config,
        args.split_file,
        batch_size=args.batch_size,
        device=str(device),
        preferred_split="train",
        crop_mode="center",
    )
    cfg.train.stage = "baseline"
    cfg.residual_diffusion_stereo.stage = "baseline"

    model = build_residual_diffusion_stereo(cfg).to(device)
    set_training_stage(model, cfg)
    loss_fn = build_resdis_loss(cfg)
    optimizer = build_optimizer(cfg, model)
    scheduler_info = build_scheduler(cfg, optimizer, steps_per_epoch=1)
    scheduler = scheduler_info.get("scheduler") if scheduler_info else None
    scaler = GradScaler(enabled=False)

    step1 = one_step(model, optimizer, scheduler_info, scaler, loss_fn, batch, device)
    saved_model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ckpt_path = os.path.join(args.output_dir, "latest.pth")
    ckpt = {
        "checkpoint_version": 2,
        "checkpoint_type": "baseline_cross_modal_v2",
        "epoch": 1,
        "global_step": 1,
        "model_state_dict": strip_module_prefix(model.state_dict()),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "scaler_state_dict": scaler.state_dict(),
        "metrics": {"loss_total": step1["loss_total"]},
        "config": {"config_path": args.config},
        "split_files": {"train_or_combined": args.split_file},
    }
    torch.save(ckpt, ckpt_path)

    model2 = build_residual_diffusion_stereo(cfg).to(device)
    set_training_stage(model2, cfg)
    optimizer2 = build_optimizer(cfg, model2)
    scheduler_info2 = build_scheduler(cfg, optimizer2, steps_per_epoch=1)
    scheduler2 = scheduler_info2.get("scheduler") if scheduler_info2 else None
    scaler2 = GradScaler(enabled=False)
    loaded = load_checkpoint(
        ckpt_path,
        model=model2,
        optimizer=optimizer2,
        scheduler=scheduler2,
        scaler=scaler2,
        map_location=str(device),
        strict=True,
        load_optimizer=True,
        load_scheduler=True,
        load_scaler=True,
    )
    loaded_model_state = {k: v.detach().cpu().clone() for k, v in model2.state_dict().items()}
    max_diff, mismatch = state_max_abs_diff(saved_model_state, loaded_model_state)
    optimizer_restored = bool(optimizer2.state_dict()["state"])
    scheduler_restored = (
        True if scheduler is None or scheduler2 is None
        else scheduler.state_dict() == scheduler2.state_dict()
    )
    scaler_restored = scaler.state_dict() == scaler2.state_dict()
    step2 = one_step(model2, optimizer2, scheduler_info2, scaler2, loss_fn, batch, device)
    summary = {
        "status": "PASS" if (
            max_diff < 1e-7 and not mismatch and optimizer_restored
            and scheduler_restored and scaler_restored
            and loaded.get("epoch") == 1 and loaded.get("global_step") == 1
            and torch.isfinite(torch.tensor(step2["loss_total"])).item()
        ) else "FAIL",
        "checkpoint_path": ckpt_path,
        "checkpoint_type": loaded.get("checkpoint_type"),
        "data": data_meta,
        "step_before_save": step1,
        "step_after_resume": step2,
        "model_max_abs_diff_after_load": max_diff,
        "model_missing_keys_after_compare": mismatch[:50],
        "optimizer_restored": optimizer_restored,
        "scheduler_restored": scheduler_restored,
        "scaler_restored": scaler_restored,
        "epoch_restored": loaded.get("epoch"),
        "global_step_restored": loaded.get("global_step"),
    }
    write_json(os.path.join(args.output_dir, "summary.json"), summary)
    print(summary)
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
