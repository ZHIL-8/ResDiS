"""Inspect optimizer parameter groups for baseline V2 training."""

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.build_model import build_residual_diffusion_stereo
from tools.pretrain_check_utils import write_json
from training.optim import build_optimizer, set_training_stage
from utils.config import build_config


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    cfg = build_config(args.config)
    cfg.train.stage = "baseline"
    cfg.residual_diffusion_stereo.stage = "baseline"
    model = build_residual_diffusion_stereo(cfg)
    set_training_stage(model, cfg)
    optimizer = build_optimizer(cfg, model)

    name_by_id = {id(p): n for n, p in model.named_parameters()}
    trainable = {id(p): n for n, p in model.named_parameters() if p.requires_grad}
    frozen = {id(p): n for n, p in model.named_parameters() if not p.requires_grad}
    seen = {}
    duplicates = []
    groups = []
    for idx, group in enumerate(optimizer.param_groups):
        ids = [id(p) for p in group["params"]]
        names = group.get("param_names") or [name_by_id.get(pid, "<unknown>") for pid in ids]
        for pid, name in zip(ids, names):
            if pid in seen:
                duplicates.append({"param": name, "first_group": seen[pid], "duplicate_group": idx})
            seen[pid] = idx
        groups.append({
            "name": group.get("name", f"group_{idx}"),
            "lr": float(group.get("lr", 0.0)),
            "weight_decay": float(group.get("weight_decay", 0.0)),
            "num_params": int(sum(p.numel() for p in group["params"])),
            "num_tensors": len(group["params"]),
            "param_names_first_10": list(names[:10]),
        })
    opt_ids = set(seen.keys())
    unassigned = [name for pid, name in trainable.items() if pid not in opt_ids]
    frozen_in_optimizer = [name for pid, name in frozen.items() if pid in opt_ids]
    group_names = [g["name"] for g in groups]
    expected = {
        "stems": any("stems" in name for name in group_names),
        "backbone_conv": any("backbone_conv" in name for name in group_names),
        "dual_bn": any("dual_bn" in name for name in group_names),
        "fpn": any("fpn" in name for name in group_names),
        "alignment_head": any("alignment_head" in name for name in group_names),
        "head": any("/head/" in name for name in group_names),
    }
    status = "PASS" if (
        not unassigned and not duplicates and not frozen_in_optimizer
        and all(expected.values())
    ) else "FAIL"
    summary = {
        "status": status,
        "num_param_groups": len(groups),
        "groups": groups,
        "expected_groups_present": expected,
        "unassigned_params": unassigned[:100],
        "frozen_params": frozen_in_optimizer[:100],
        "duplicate_params": duplicates[:100],
        "total_trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "total_optimizer_params": int(sum(sum(p.numel() for p in g["params"]) for g in optimizer.param_groups)),
    }
    write_json(os.path.join(args.output_dir, "summary.json"), summary)
    print(summary)
    if status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
