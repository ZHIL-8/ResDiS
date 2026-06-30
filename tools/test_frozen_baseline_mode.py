"""Verify diffusion_frozen keeps baseline weights/BN frozen while refiner trains."""

import argparse
import hashlib
import json
import os
import sys

import torch


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.build_model import build_residual_diffusion_stereo
from utils.diagnostic_dataset import build_diagnostic_config, build_diagnostic_dataset


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def _hash_module(module):
    digest = hashlib.sha256()
    for key, value in module.state_dict().items():
        digest.update(key.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _bn_state(module):
    state = {}
    for name, submodule in module.named_modules():
        if hasattr(submodule, "running_mean") and submodule.running_mean is not None:
            state[f"{name}.running_mean"] = submodule.running_mean.detach().cpu().clone()
        if hasattr(submodule, "running_var") and submodule.running_var is not None:
            state[f"{name}.running_var"] = submodule.running_var.detach().cpu().clone()
    return state


def _bn_equal(before, after):
    if before.keys() != after.keys():
        return False
    return all(torch.equal(before[key], after[key]) for key in before)


def _batch_to_device(batch, device):
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return moved


def parse_args():
    parser = argparse.ArgumentParser(description="Test diffusion_frozen baseline freeze behavior.")
    parser.add_argument("--config", default="config/baseline_hourglass.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output-dir", default="outputs/test_frozen_baseline_mode")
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

    model = build_residual_diffusion_stereo(cfg).to(device)
    if args.checkpoint:
        model.load_baseline_weights(_abs(args.checkpoint), strict=True, map_location=device)
    model.set_stage("diffusion_frozen")
    model.train()

    _, dataset, _, _, _ = build_diagnostic_dataset(
        args.config,
        split="diagnostic_all",
        use_all_available=True,
        max_samples=1,
        crop_mode="center",
    )
    batch = _batch_to_device(dataset[0], device)
    batch = {k: (v.unsqueeze(0) if torch.is_tensor(v) else [v]) for k, v in batch.items()}

    baseline_hash_before = _hash_module(model.baseline)
    bn_before = _bn_state(model.baseline)

    out = model(batch, mode="diffusion_frozen")
    loss = out["loss_diff"]
    model.zero_grad(set_to_none=True)
    loss.backward()

    baseline_hash_after = _hash_module(model.baseline)
    bn_after = _bn_state(model.baseline)

    baseline_grad_tensors = sum(1 for p in model.baseline.parameters() if p.grad is not None)
    refiner_grad_tensors = sum(
        1 for p in model.refiner.parameters()
        if p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all()
    )
    baseline_requires_grad = sum(1 for p in model.baseline.parameters() if p.requires_grad)
    refiner_requires_grad = sum(1 for p in model.refiner.parameters() if p.requires_grad)

    checks = {
        "stage_is_diffusion_frozen": model.stage == "diffusion_frozen",
        "baseline_eval_after_model_train": not model.baseline.training,
        "baseline_requires_grad_zero": baseline_requires_grad == 0,
        "refiner_has_trainable_params": refiner_requires_grad > 0,
        "baseline_has_no_grad": baseline_grad_tensors == 0,
        "refiner_has_grad": refiner_grad_tensors > 0,
        "baseline_weights_unchanged": baseline_hash_before == baseline_hash_after,
        "baseline_bn_stats_unchanged": _bn_equal(bn_before, bn_after),
        "loss_diff_finite": torch.isfinite(loss).item(),
    }
    summary = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "baseline_grad_tensors": baseline_grad_tensors,
        "refiner_grad_tensors": refiner_grad_tensors,
        "baseline_requires_grad": baseline_requires_grad,
        "refiner_requires_grad": refiner_requires_grad,
        "loss_diff": float(loss.detach().cpu()),
    }
    path = os.path.join(output_dir, "summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
