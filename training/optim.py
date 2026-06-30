"""Optimizer, scheduler, and stage-setting utilities for train_resdis.py.

    from training.optim import (
        build_optimizer,
        build_scheduler,
        set_training_stage,
    )
"""

import sys
import os
import math

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch
import torch.optim as optim

from model.residual_diffusion_stereo import (
    ResidualDiffusionStereo,
    freeze_module,
    unfreeze_module,
    count_parameters,
)


# ════════════════════════════════════════════════════════════
# Stage configuraion
# ════════════════════════════════════════════════════════════

def set_training_stage(model, cfg):
    """Set the model's training stage and manage per-module freeze/unfreeze.

    Args:
        model:  ResidualDiffusionStereo.
        cfg:    ConfigDict.

    Side-effects:
        - Calls model.set_stage() to set requires_grad for baseline/refiner.
        - In joint mode: freezes feature_extractor, keeps hourglass + refiner
          trainable (unless optimizer.joint.lr_feature > 0).
        - If cfg.feature.freeze_backbone: freezes ResNet branches but
          keeps alignment projection trainable.
    """
    stage = cfg.train.stage

    # Delegate to model-level stage management
    model.set_stage(stage)

    # ── feature_alignment: freeze backbone only ──────────
    if cfg.feature.get("freeze_backbone", False) and stage == "baseline":
        _freeze_backbone_for_alignment(model)

    if stage == "joint":
        _configure_joint_freeze(model, cfg)

    if cfg.get("experiment", {}).get("debug", False):
        _print_trainable_summary(model)


def _configure_joint_freeze(model, cfg):
    """In joint mode, freeze feature extractor by default.

    Only unfreeze it if cfg.optimizer.joint.lr_feature > 0.
    """
    opt_cfg = cfg.get("optimizer", {}).get("joint", {})
    lr_feature = opt_cfg.get("lr_feature", 0.0)

    if lr_feature > 0:
        unfreeze_module(model.baseline.feature_extractor)
        print("[set_stage] joint: feature_extractor unfrozen "
              f"(lr_feature={lr_feature})")
    else:
        freeze_module(model.baseline.feature_extractor)
        print("[set_stage] joint: feature_extractor frozen")

    # Always ensure hourglass + refiner are trainable
    if hasattr(model.baseline, 'cost_aggregation'):
        unfreeze_module(model.baseline.cost_aggregation)
    if model.refiner is not None:
        unfreeze_module(model.refiner)


def _freeze_backbone_for_alignment(model):
    """Freeze ResNet34 branches but keep alignment projection trainable.

    Used for feature-alignment warmup: freeze the pretrained ResNet
    backbones while allowing the 1×1 alignment projection convs
    (rgb_alignment_proj / nir_alignment_proj) to be trained.
    """
    feat = model.baseline.feature_extractor
    # First unfreeze everything (model.set_stage() may have frozen all)
    unfreeze_module(feat)
    # Then selectively freeze only the ResNet branches
    if hasattr(feat, "rgb_branch"):
        freeze_module(feat.rgb_branch)
    if hasattr(feat, "nir_branch"):
        freeze_module(feat.nir_branch)
    # alignment projection convs + L2 remain trainable
    n_trainable = sum(p.numel() for p in feat.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in feat.parameters())
    print(f"[set_stage] freeze_backbone: {n_trainable:,}/{n_total:,} "
          f"feature-extractor params trainable "
          f"(ResNet branches frozen, alignment projection free)")


def _print_trainable_summary(model):
    """Print per-submodule trainable parameter counts."""
    print(f"\n[set_stage] Parameter state:")
    for name in ("baseline",):
        sub = getattr(model, name, None)
        if sub is not None:
            t, tr = count_parameters(sub)
            print(f"  {name}: {t:>10,} total  {tr:>10,} trainable")
            for child_name, child in sub.named_children():
                ct, ctr = count_parameters(child)
                if ct > 0:
                    print(f"    {child_name:30s} {ct:>10,} total  {ctr:>10,} trainable")
    if model.refiner is not None:
        t, tr = count_parameters(model.refiner)
        print(f"  refiner: {t:>10,} total  {tr:>10,} trainable")


# ════════════════════════════════════════════════════════════
# Optimizer
# ════════════════════════════════════════════════════════════

def build_optimizer(cfg, model):
    """Build an optimizer with per-stage parameter groups.

    Args:
        cfg:    ConfigDict.
        model:  ResidualDiffusionStereo.

    Returns:
        torch.optim.Optimizer (AdamW).
    """
    stage = cfg.train.stage
    opt_cfg = cfg.get("optimizer", {})
    opt_type = opt_cfg.get("type", "adamw")
    wd = float(opt_cfg.get("weight_decay", 0.0001))

    if stage == "baseline":
        groups = _make_baseline_groups(model, opt_cfg)
    elif stage == "diffusion_frozen":
        groups = _make_diffusion_frozen_groups(model, opt_cfg)
    elif stage == "joint":
        groups = _make_joint_groups(model, opt_cfg)
    else:
        raise ValueError(f"Unknown stage: {stage}")

    # Filter out empty groups
    groups = [g for g in groups if g.get("params")]

    if not groups:
        raise RuntimeError(
            f"No trainable parameters for stage='{stage}'. "
            f"Check set_training_stage() was called first."
        )

    # Build
    if opt_type == "adamw":
        optimizer = optim.AdamW(groups, weight_decay=wd)
    elif opt_type == "adam":
        optimizer = optim.Adam(groups, weight_decay=wd)
    elif opt_type == "sgd":
        optimizer = optim.SGD(groups, weight_decay=wd, momentum=0.9)
    else:
        raise ValueError(f"Unknown optimizer type: {opt_type}")

    # Print summary
    total_params = sum(
        sum(p.numel() for p in g["params"]) for g in groups
    )
    print(f"\n[build_optimizer] stage={stage}  type={opt_type}  wd={wd}")
    for g in groups:
        n = sum(p.numel() for p in g["params"])
        print(f"  {g['name']:30s}  lr={g.get('lr', '?'):.2e}  "
              f"params={n:>10,}")
    print(f"  {'TOTAL':30s}  {'':>8s}  params={total_params:>10,}")

    return optimizer


def _make_baseline_groups(model, opt_cfg):
    """Parameter groups for stage='baseline'."""
    stage_cfg = opt_cfg.get("baseline", {})
    lr = float(stage_cfg.get("lr", 0.001))
    lr_feat = float(stage_cfg.get("lr_feature", lr * 0.1))
    if getattr(model.baseline.feature_extractor, "align_channels", None) is not None:
        return _make_cross_modal_v2_baseline_groups(model, opt_cfg)

    groups = []

    # Feature extractor (lower LR)
    feat_params = list(model.baseline.feature_extractor.parameters())
    feat_params = [p for p in feat_params if p.requires_grad]
    if feat_params:
        groups.append({
            "params": feat_params,
            "lr": lr_feat,
            "name": "baseline/feature_extractor",
        })

    # Rest of baseline
    other_params = []
    for name, child in model.baseline.named_children():
        if name == "feature_extractor":
            continue
        for p in child.parameters():
            if p.requires_grad:
                other_params.append(p)
    if other_params:
        groups.append({
            "params": other_params,
            "lr": lr,
            "name": "baseline/other",
        })

    return groups


def _make_cross_modal_v2_baseline_groups(model, opt_cfg):
    """Fine-grained parameter groups for Cross-Modal Backbone V2."""
    stage_cfg = opt_cfg.get("baseline", {})
    wd = float(opt_cfg.get("weight_decay", 0.0001))
    lr_default = float(stage_cfg.get("lr", opt_cfg.get("base_lr", 0.0001)))
    lrs = {
        "stems": float(stage_cfg.get("lr_stem", stage_cfg.get("lr_feature", 1e-5))),
        "backbone_conv": float(stage_cfg.get("lr_backbone", stage_cfg.get("lr_feature", 1e-5))),
        "dual_bn": float(stage_cfg.get("lr_dual_bn", lr_default)),
        "fpn": float(stage_cfg.get("lr_fpn", lr_default)),
        "alignment_head": float(stage_cfg.get("lr_alignment", lr_default)),
        "head": float(stage_cfg.get("lr_head", lr_default)),
    }
    buckets = {}

    def bucket_for(name):
        if "feature_extractor.rgb_conv1" in name or "feature_extractor.nir_conv1" in name:
            return "stems"
        if "feature_extractor.rgb_bn1" in name or "feature_extractor.nir_bn1" in name:
            return "dual_bn"
        if ".bn" in name or "downsample_bn" in name:
            return "dual_bn"
        if "feature_extractor.layer" in name:
            return "backbone_conv"
        if "feature_extractor.rgb_fpn" in name or "feature_extractor.nir_fpn" in name:
            return "fpn"
        if "feature_extractor.alignment_head" in name:
            return "alignment_head"
        return "head"

    def no_decay(name):
        return (
            name.endswith(".bias")
            or ".bn" in name
            or "downsample_bn" in name
            or ".norm" in name
            or "rgb_bn1" in name
            or "nir_bn1" in name
            or "fusion.1" in name
            or "fusion.4" in name
        )

    seen = set()
    for name, param in model.baseline.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen:
            continue
        seen.add(pid)
        bucket = bucket_for(name)
        decay_suffix = "no_decay" if no_decay(name) else "decay"
        key = f"{bucket}/{decay_suffix}"
        buckets.setdefault(key, {"params": [], "names": []})
        buckets[key]["params"].append(param)
        buckets[key]["names"].append(name)

    groups = []
    for key, payload in sorted(buckets.items()):
        base_name, decay_suffix = key.split("/")
        groups.append({
            "params": payload["params"],
            "lr": lrs.get(base_name, lr_default),
            "weight_decay": 0.0 if decay_suffix == "no_decay" else wd,
            "name": f"baseline/{base_name}/{decay_suffix}",
            "param_names": payload["names"],
        })
    return groups


def _make_diffusion_frozen_groups(model, opt_cfg):
    """Parameter groups for stage='diffusion_frozen'."""
    stage_cfg = opt_cfg.get("diffusion_frozen", {})
    lr = float(stage_cfg.get("lr_refiner", 0.0001))

    ref_params = [p for p in model.refiner.parameters() if p.requires_grad]
    if not ref_params:
        print("[WARNING] diffusion_frozen: 0 trainable refiner params. "
              "Check set_training_stage().")
        return []

    return [{"params": ref_params, "lr": lr, "name": "refiner"}]


def _make_joint_groups(model, opt_cfg):
    """Parameter groups for stage='joint'.

    By default: feature_extractor frozen, hourglass + refiner trainable.
    If lr_feature > 0, feature_extractor is also included.
    """
    stage_cfg = opt_cfg.get("joint", {})
    lr_feat = float(stage_cfg.get("lr_feature", 0.0))
    lr_hg = float(stage_cfg.get("lr_hourglass", 0.00001))
    lr_ref = float(stage_cfg.get("lr_refiner", 0.00005))

    groups = []

    # Feature extractor (only if lr_feature > 0)
    if lr_feat > 0:
        feat_params = [
            p for p in model.baseline.feature_extractor.parameters()
            if p.requires_grad
        ]
        if feat_params:
            groups.append({
                "params": feat_params,
                "lr": lr_feat,
                "name": "baseline/feature_extractor",
            })
        else:
            print("[WARNING] joint: lr_feature>0 but feature_extractor "
                  "has 0 trainable params (may be frozen).")

    # Hourglass / cost aggregation
    hg_params = []
    for name in ("cost_aggregation",):
        child = getattr(model.baseline, name, None)
        if child is not None:
            for p in child.parameters():
                if p.requires_grad:
                    hg_params.append(p)
    if hg_params:
        groups.append({
            "params": hg_params,
            "lr": lr_hg,
            "name": "baseline/hourglass",
        })
    else:
        print("[WARNING] joint: hourglass has 0 trainable params.")

    # Refiner
    ref_params = [p for p in model.refiner.parameters() if p.requires_grad]
    if ref_params:
        groups.append({
            "params": ref_params,
            "lr": lr_ref,
            "name": "refiner",
        })
    else:
        print("[WARNING] joint: refiner has 0 trainable params.")

    return groups


# ════════════════════════════════════════════════════════════
# Scheduler
# ════════════════════════════════════════════════════════════

def build_scheduler(cfg, optimizer, steps_per_epoch):
    """Build a learning rate scheduler with warmup + cosine decay.

    Currently supports:
      - "cosine": CosineAnnealingLR with optional linear warmup.
      - "plateau": ReduceLROnPlateau (legacy, for baseline).
      - "none": no scheduler.

    Args:
        cfg:              ConfigDict.
        optimizer:        torch Optimizer.
        steps_per_epoch:  int, number of optimizer steps per epoch
                          (accounting for grad_accum).

    Returns:
        scheduler dict: {"scheduler": ..., "warmup": ...} or None.
        If warmup is configured, the returned "scheduler" is the
        CosineAnnealingLR, and "warmup" step is applied manually
        in the training loop.
    """
    tr = cfg.get("train", {})
    sched_type = tr.get("scheduler", "cosine").lower()
    epochs = tr.get("epochs", 100)
    warmup_epochs = tr.get("warmup_epochs", 0)
    min_lr = tr.get("scheduler_min_lr", 1e-6)

    if sched_type == "none":
        return None

    if sched_type == "plateau":
        patience = tr.get("scheduler_patience", 10)
        factor = tr.get("scheduler_factor", 0.5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=factor,
            patience=patience, min_lr=min_lr,
        )
        print(f"[build_scheduler] ReduceLROnPlateau: "
              f"patience={patience}, factor={factor}")
        return {"scheduler": scheduler, "warmup_steps": 0}

    if sched_type == "cosine":
        total_steps = epochs * steps_per_epoch
        warmup_steps = warmup_epochs * steps_per_epoch

        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps - warmup_steps, eta_min=min_lr,
        )
        print(f"[build_scheduler] CosineAnnealingLR: "
              f"total_steps={total_steps}, warmup_steps={warmup_steps}, "
              f"min_lr={min_lr}")

        return {
            "scheduler": scheduler,
            "warmup_steps": warmup_steps,
            "total_steps": total_steps,
            "base_lrs": [g.get("lr", g["lr"]) for g in optimizer.param_groups],
        }


# ════════════════════════════════════════════════════════════
# Self-test
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from utils.config import build_config
    from model.build_model import build_residual_diffusion_stereo

    print("=" * 55)
    print("Optimizer & Scheduler — Self Test")
    print("=" * 55)

    passed = 0
    failed = 0

    def check(cond, msg):
        global passed, failed
        if cond:
            passed += 1
            print(f"  [PASS] {msg}")
        else:
            failed += 1
            print(f"  [FAIL] {msg}")

    cfg_path = os.path.join(_project_root, "config", "baseline.yaml")
    cfg = build_config(cfg_path)

    print("\n[1] Building model ...")
    model = build_residual_diffusion_stereo(cfg)

    # ── Test 1: baseline stage ──────────────────────────
    print("\n--- Test 1: baseline optimizer ---")
    cfg.train.stage = "baseline"
    set_training_stage(model, cfg)
    opt = build_optimizer(cfg, model)

    groups = opt.param_groups
    check(len(groups) >= 1, f"at least 1 group (got {len(groups)})")
    names = [g["name"] for g in groups]
    check(any("baseline" in n for n in names),
          f"baseline group present: {names}")

    # Refiner params should NOT be in optimizer
    refiner_pids = {id(p) for p in model.refiner.parameters()}
    opt_pids = set()
    for g in groups:
        for p in g["params"]:
            opt_pids.add(id(p))
    refiner_in_opt = bool(refiner_pids & opt_pids)
    check(not refiner_in_opt,
          f"refiner params NOT in baseline optimizer "
          f"(overlap={len(refiner_pids & opt_pids)})")

    # ── Test 2: diffusion_frozen stage ──────────────────
    print("\n--- Test 2: diffusion_frozen optimizer ---")
    cfg.train.stage = "diffusion_frozen"
    set_training_stage(model, cfg)
    opt2 = build_optimizer(cfg, model)

    g2 = opt2.param_groups
    check(len(g2) == 1, f"exactly 1 group (got {len(g2)})")
    check(g2[0]["name"].startswith("refiner"),
          f"group is refiner (got '{g2[0]['name']}')")

    # All refiner params should be in optimizer
    ref_trainable = {id(p) for p in model.refiner.parameters() if p.requires_grad}
    opt2_pids = {id(p) for g in g2 for p in g["params"]}
    check(ref_trainable == opt2_pids,
          f"all refiner trainable params in optimizer "
          f"(ref={len(ref_trainable)}, opt={len(opt2_pids)})")

    # Baseline params must NOT be in optimizer
    bs_pids = {id(p) for p in model.baseline.parameters()}
    overlap = bs_pids & opt2_pids
    check(len(overlap) == 0,
          f"0 baseline params in frozen optimizer (got {len(overlap)})")

    # ── Test 3: joint stage ─────────────────────────────
    print("\n--- Test 3: joint optimizer ---")
    cfg.train.stage = "joint"
    set_training_stage(model, cfg)
    opt3 = build_optimizer(cfg, model)

    g3 = opt3.param_groups
    check(len(g3) >= 1, f"at least 1 group (got {len(g3)})")
    names3 = [g["name"] for g in g3]
    check(any("refiner" in n for n in names3),
          f"refiner group present: {names3}")

    # Feature extractor should be frozen (lr_feature=0 by default)
    feat_trainable = any(
        p.requires_grad for p in model.baseline.feature_extractor.parameters()
    )
    check(not feat_trainable,
          "feature_extractor frozen in joint (lr_feature=0)")

    # Hourglass should be trainable
    if hasattr(model.baseline, 'cost_aggregation'):
        hg_trainable = any(
            p.requires_grad
            for p in model.baseline.cost_aggregation.parameters()
        )
        check(hg_trainable, "hourglass trainable in joint")
        check(any("hourglass" in n for n in names3),
              f"hourglass group present: {names3}")

    # ── Test 4: scheduler ───────────────────────────────
    print("\n--- Test 4: scheduler (cosine) ---")
    cfg.train.scheduler = "cosine"
    cfg.train.warmup_epochs = 2
    steps_per_epoch = 10
    sched_info = build_scheduler(cfg, opt, steps_per_epoch)

    check(sched_info is not None, "scheduler not None")
    check("scheduler" in sched_info, "has 'scheduler' key")
    check(sched_info["warmup_steps"] == 2 * steps_per_epoch,
          f"warmup_steps = {2 * steps_per_epoch}")
    check(sched_info["base_lrs"] is not None, "base_lrs stored")

    # Simulate a few steps
    for step in range(3):
        opt.step()
        if step < sched_info["warmup_steps"]:
            # Warmup: linear ramp from 0 to base_lr
            pass
        else:
            sched_info["scheduler"].step()
    check(True, "scheduler stepped without error")

    # ── Test 5: plateau scheduler ───────────────────────
    print("\n--- Test 5: scheduler (plateau) ---")
    cfg.train.scheduler = "plateau"
    sched_p = build_scheduler(cfg, opt, steps_per_epoch)
    check(sched_p is not None, "plateau scheduler not None")
    sched_p["scheduler"].step(1.5)  # pretend val_loss = 1.5
    check(True, "plateau.step() without error")

    # ── Test 6: scheduler none ──────────────────────────
    print("\n--- Test 6: scheduler (none) ---")
    cfg.train.scheduler = "none"
    sched_none = build_scheduler(cfg, opt, steps_per_epoch)
    check(sched_none is None, "none -> None")

    # ── Test 7: lr_feature > 0 in joint ────────────────
    print("\n--- Test 7: joint with lr_feature > 0 ---")
    cfg.train.stage = "joint"
    cfg.optimizer.joint.lr_feature = 0.01
    set_training_stage(model, cfg)
    opt7 = build_optimizer(cfg, model)
    g7 = opt7.param_groups
    names7 = [g["name"] for g in g7]
    check(any("feature_extractor" in n for n in names7),
          f"feature_extractor group present: {names7}")
    feat_tr7 = any(
        p.requires_grad for p in model.baseline.feature_extractor.parameters()
    )
    check(feat_tr7, "feature_extractor trainable when lr_feature>0")

    # ── Summary ─────────────────────────────────────────
    total = passed + failed
    print(f"\n{'=' * 55}")
    print(f"Results: {passed}/{total} passed")
    if failed:
        print(f"         {failed} FAILED")
    else:
        print("Optimizer & scheduler: All tests passed.")
    print("=" * 55)
