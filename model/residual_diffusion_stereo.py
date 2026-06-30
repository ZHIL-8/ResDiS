"""Module-level freeze / unfreeze utilities and ResidualDiffusionStereo wrapper.

    from model.residual_diffusion_stereo import (
        set_requires_grad,
        freeze_module,
        unfreeze_module,
        count_parameters,
        summarize_trainable_modules,
        ResidualDiffusionStereo,
        build_residual_diffusion_stereo,
    )

    model = build_residual_diffusion_stereo(cfg)
    out = model(batch)                     # uses self.stage
    out = model(batch, mode="baseline")    # explicit override
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch
import torch.nn as nn


def set_requires_grad(module, requires_grad):
    """Set requires_grad on all parameters of a module (recursively).

    Args:
        module:         nn.Module.
        requires_grad:  bool.
    """
    for p in module.parameters():
        p.requires_grad = requires_grad


def freeze_module(module):
    """Freeze all parameters of a module (requires_grad = False)."""
    set_requires_grad(module, False)


def unfreeze_module(module):
    """Unfreeze all parameters of a module (requires_grad = True)."""
    set_requires_grad(module, True)


def count_parameters(module):
    """Count total and trainable parameters of a module.

    Args:
        module:  nn.Module.

    Returns:
        (total_params, trainable_params)  鈥? both ints.
    """
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total, trainable


def summarize_trainable_modules(model):
    """Print a table of sub-module parameter counts.

    Recurses one level into named_children.  For the top-level model itself
    a "whole model" total is also printed.

    Args:
        model:  the root nn.Module (typically ResidualDiffusionStereo).
    """
    total_all, trainable_all = count_parameters(model)
    print(f"\n{'=' * 55}")
    print(f"Parameter summary")
    print(f"{'=' * 55}")
    print(f"  {'Module':<30s} {'Total':>10s} {'Trainable':>10s}")
    print(f"  {'-' * 30} {'-' * 10} {'-' * 10}")

    for name, child in model.named_children():
        t, tr = count_parameters(child)
        print(f"  {name:<30s} {t:>10,} {tr:>10,}")

    print(f"  {'-' * 30} {'-' * 10} {'-' * 10}")
    print(f"  {'WHOLE MODEL':<30s} {total_all:>10,} {trainable_all:>10,}")
    print(f"{'=' * 55}")


# ============================================================
# ResidualDiffusionStereo
# ============================================================

SUPPORTED_STAGES = ("baseline", "diffusion_frozen", "joint", "sample", "infer")


class ResidualDiffusionStereo(nn.Module):
    """Full RGB-NIR stereo pipeline with optional residual diffusion refinement.

    ResDiS = Residual Diffusion Stereo.

    Owns a StereoBaseline and a ResidualDiffusionRefiner, and switches
    between training stages by managing requires_grad and the forward path.

    Args:
        baseline:                      StereoBaseline.
        refiner:                       ResidualDiffusionRefiner (or None
                                       in baseline-only mode).
        stage:                         "baseline" | "diffusion_frozen"
                                       | "joint" | "sample".
        freeze_baseline_in_diffusion:  if True, use torch.no_grad() around
                                       baseline when stage is diffusion_frozen
                                       (saves memory + guarantees no leak).
        debug:                         print per-stage info.
    """

    def __init__(self, baseline, refiner=None, stage="baseline",
                 freeze_baseline_in_diffusion=True, debug=False):
        super().__init__()
        self.baseline = baseline
        self.refiner = refiner
        self.freeze_baseline_in_diffusion = freeze_baseline_in_diffusion
        self.debug = debug

        assert stage in SUPPORTED_STAGES, (
            f"Unknown stage '{stage}'. Supported: {SUPPORTED_STAGES}"
        )

        self.stage = stage
        self.set_stage(stage)

    # 鈹€鈹€ Stage management 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€

    def set_stage(self, stage):
        """Switch the training stage and update parameter states.

        baseline:
            baseline trainable, refiner frozen.

        diffusion_frozen:
            baseline frozen, refiner trainable.
            baseline runs under torch.no_grad() in forward.

        joint:
            both trainable.

        sample / infer:
            no-GT inference path with deterministic DDIM residual sampling.
        """
        assert stage in SUPPORTED_STAGES, (
            f"Unknown stage '{stage}'. Supported: {SUPPORTED_STAGES}"
        )

        self.stage = stage

        if stage == "baseline":
            unfreeze_module(self.baseline)
            if self.refiner is not None:
                freeze_module(self.refiner)

        elif stage == "diffusion_frozen":
            freeze_module(self.baseline)
            if self.refiner is not None:
                unfreeze_module(self.refiner)
            # Ensure baseline BN stats are frozen in eval
            if self.freeze_baseline_in_diffusion:
                self.baseline.eval()

        elif stage == "joint":
            unfreeze_module(self.baseline)
            if self.refiner is not None:
                unfreeze_module(self.refiner)
            self.baseline.train()

        elif stage in ("sample", "infer"):
            freeze_module(self.baseline)
            self.baseline.eval()
            if self.refiner is not None:
                freeze_module(self.refiner)
                self.refiner.eval()

        if self.debug:
            self._print_stage_info()

    # 鈹€鈹€ Forward 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€

    def train(self, mode=True):
        """Set train/eval mode while keeping frozen baseline BN locked."""
        super().train(mode)
        if (
            mode
            and getattr(self, "stage", None) == "diffusion_frozen"
            and self.freeze_baseline_in_diffusion
        ):
            self.baseline.eval()
        if getattr(self, "stage", None) in ("sample", "infer"):
            self.baseline.eval()
            if self.refiner is not None:
                self.refiner.eval()
        return self

    def forward(self, batch, mode=None):
        """Unified forward dispatch.

        Args:
            batch:  dict from DataLoader with keys:
                    left_rgb / left_rgb_rect, right_nir / right_nir_rect,
                    disp_filtered / disp_filtered_rect, valid_filtered /
                    valid_filtered_mask, disp_single / disp_single_rect,
                    valid_single / valid_single_mask, sample_id.
            mode:   optional override for self.stage.
                    If None, uses self.stage.

        Returns:
            dict (keys depend on mode).
        """
        stage = mode if mode is not None else self.stage
        assert stage in SUPPORTED_STAGES, (
            f"Unknown stage '{stage}'. Supported: {SUPPORTED_STAGES}"
        )

        # Resolve image keys (support both naming conventions)
        left = batch.get("left_rgb", batch.get("left_rgb_rect"))
        right = batch.get("right_nir", batch.get("right_nir_rect"))

        if stage == "baseline":
            return self._forward_baseline(left, right)

        elif stage == "diffusion_frozen":
            return self._forward_diffusion_frozen(left, right, batch)

        elif stage == "joint":
            return self._forward_joint(left, right, batch)

        elif stage in ("sample", "infer"):
            return self._forward_infer(left, right, mode=stage)

    # 鈹€鈹€ Per-stage forward implementations 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€

    def _forward_baseline(self, left, right):
        """Baseline-only forward 鈥?no refiner involved."""
        baseline_out = self.baseline(left, right)

        if self.debug:
            print(f"\n[ResDiS] stage=baseline")
            self._pt("d0", baseline_out["disp_pred"])

        return {
            "mode":     "baseline",
            "baseline": baseline_out,
            "disp_pred": baseline_out["disp_pred"],
            "d0":       baseline_out["disp_pred"],
            "d0_low":   baseline_out["disp_low"],
        }

    def _forward_diffusion_frozen(self, left, right, batch):
        """Baseline frozen + no_grad 鈫?refiner trainable."""
        if self.freeze_baseline_in_diffusion:
            with torch.no_grad():
                baseline_out = self.baseline(left, right)
        else:
            baseline_out = self.baseline(left, right)

        refiner_out = self.refiner.forward_train(baseline_out, batch)

        if self.debug:
            print(f"\n[ResDiS] stage=diffusion_frozen")
            self._pt("d0", baseline_out["disp_pred"])
            self._pt("d_final", refiner_out["d_final"])
            print(f"  loss_diff:        {refiner_out['loss_diff'].item():.4f}")

        return {
            "mode":         "diffusion_frozen",
            "baseline":     baseline_out,
            "refiner":      refiner_out,
            "d0":           baseline_out["disp_pred"],
            "d0_low":       baseline_out["disp_low"],
            "disp_pred":    baseline_out["disp_pred"],
            "d_final":      refiner_out["d_final"],
            "d_final_low":  refiner_out["d_final_low"],
            "loss_diff":    refiner_out["loss_diff"],
        }

    def _forward_joint(self, left, right, batch):
        """Both baseline and refiner trainable 鈥?full gradient flow."""
        baseline_out = self.baseline(left, right)
        refiner_out = self.refiner.forward_train(baseline_out, batch)

        if self.debug:
            print(f"\n[ResDiS] stage=joint")
            self._pt("d0", baseline_out["disp_pred"])
            self._pt("d_final", refiner_out["d_final"])
            print(f"  loss_diff:        {refiner_out['loss_diff'].item():.4f}")

        return {
            "mode":         "joint",
            "baseline":     baseline_out,
            "refiner":      refiner_out,
            "d0":           baseline_out["disp_pred"],
            "d0_low":       baseline_out["disp_low"],
            "disp_pred":    baseline_out["disp_pred"],
            "d_final":      refiner_out["d_final"],
            "d_final_low":  refiner_out["d_final_low"],
            "loss_diff":    refiner_out["loss_diff"],
        }

    def _forward_infer(self, left, right, mode="infer"):
        """No-GT inference path.

        The refiner samples a residual from baseline-derived context only.
        Teacher-forced diffusion outputs remain separate from this path.
        """
        with torch.no_grad():
            baseline_out = self.baseline(left, right)
            if self.refiner is None:
                residual_zero = torch.zeros_like(baseline_out["disp_low"])
                refiner_out = {
                    "residual_pred_low": residual_zero,
                    "d_final_low": baseline_out["disp_low"],
                    "d_final": baseline_out["disp_pred"],
                    "sampling_mode": "baseline_no_refiner",
                    "sampling_steps": 0,
                    "used_gt_in_infer": False,
                    "infer_available": True,
                }
            else:
                refiner_out = self.refiner.forward_infer(baseline_out)

        if self.debug:
            print(f"\n[ResDiS] stage={mode}")
            self._pt("d0", baseline_out["disp_pred"])
            self._pt("d_final", refiner_out["d_final"])

        return {
            "mode":              mode,
            "baseline":          baseline_out,
            "refiner":           refiner_out,
            "d0":                baseline_out["disp_pred"],
            "d0_low":            baseline_out["disp_low"],
            "disp_pred":         baseline_out["disp_pred"],
            "d_final":           refiner_out["d_final"],
            "d_final_low":       refiner_out["d_final_low"],
            "disp_final":        refiner_out["d_final"],
            "residual_pred_low": refiner_out["residual_pred_low"],
            "infer_available":   bool(refiner_out.get("infer_available", True)),
            "used_gt_in_infer":  bool(refiner_out.get("used_gt_in_infer", False)),
            "sampling_mode":     refiner_out.get("sampling_mode", "unknown"),
            "sampling_steps":    int(refiner_out.get("sampling_steps", 0)),
        }

    # 鈹€鈹€ Checkpoint loading 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€

    def load_baseline_weights(self, checkpoint_path, strict=True,
                              map_location="cpu"):
        """Load only baseline weights from a checkpoint.

        Uses the existing load_model_weights_only utility under the hood
        so that module. prefix handling and device placement are automatic.

        Args:
            checkpoint_path:  path to a .pt checkpoint.
            strict:           passed to load_state_dict.
            map_location:     torch map_location.

        Returns:
            dict with keys: epoch, global_step, metrics,
                            checkpoint_type, checkpoint_version,
                            (any other metadata from the checkpoint).
        """
        from utils.checkpoint import load_model_weights_only

        ckpt = load_model_weights_only(
            checkpoint_path, self.baseline,
            map_location=map_location, strict=strict,
        )

        ckpt_type = ckpt.get("checkpoint_type", "unknown")
        if ckpt_type not in ("baseline",):
            print(f"[ResDiS] WARNING: loading baseline from "
                  f"checkpoint_type='{ckpt_type}'.  Expected 'baseline'.")

        meta = {
            "epoch":              ckpt.get("epoch"),
            "global_step":        ckpt.get("global_step"),
            "metrics":            ckpt.get("metrics", {}),
            "checkpoint_type":    ckpt_type,
            "checkpoint_version": ckpt.get("checkpoint_version"),
        }

        print(f"[ResDiS] Baseline weights loaded from: {checkpoint_path}")
        if meta["epoch"] is not None:
            print(f"  epoch={meta['epoch']}, "
                  f"epe_filtered={meta['metrics'].get('epe_filtered', 'N/A')}")
        return meta

    def load_refiner_weights(self, checkpoint_path, strict=True,
                             map_location="cpu"):
        """Load only refiner weights from a checkpoint.

        Currently loads the full refiner state dict.
        If the checkpoint is a diffusion_refiner or joint checkpoint
        (v2/v3 schema), extracts the appropriate subset of keys.

        Args:
            checkpoint_path:  path to a .pt checkpoint.
            strict:           passed to load_state_dict.
            map_location:     torch map_location.

        Returns:
            dict with metadata from the checkpoint.

        Raises:
            RuntimeError if the refiner is None.
            NotImplementedError if the checkpoint schema is unhandled.
        """
        if self.refiner is None:
            raise RuntimeError(
                "Cannot load refiner weights: self.refiner is None. "
                "Build the model with a refiner first."
            )

        ckpt = torch.load(checkpoint_path, map_location=map_location,
                          weights_only=False)

        ckpt_type = ckpt.get("checkpoint_type", "unknown")

        if ckpt_type == "baseline":
            raise ValueError(
                f"Checkpoint '{checkpoint_path}' is type 'baseline' and "
                f"contains no refiner weights.  Use load_baseline_weights() "
                f"for baseline-only checkpoints."
            )

        if ckpt_type == "diffusion_refiner":
            # v2 schema: denoiser_state_dict + optional refiner_state_dict
            if "denoiser_state_dict" in ckpt:
                self.refiner.denoiser.load_state_dict(
                    ckpt["denoiser_state_dict"], strict=strict,
                )
                print(f"[ResDiS] Refiner denoiser weights loaded.")
            if "refiner_state_dict" in ckpt:
                self.refiner.load_state_dict(
                    ckpt["refiner_state_dict"], strict=strict,
                )
                print(f"[ResDiS] Full refiner weights loaded.")
            if "denoiser_state_dict" not in ckpt and \
               "refiner_state_dict" not in ckpt:
                raise KeyError(
                    f"diffusion_refiner checkpoint missing both "
                    f"'denoiser_state_dict' and 'refiner_state_dict'."
                )

        elif ckpt_type == "joint":
            raise NotImplementedError(
                "Joint checkpoint loading is not yet implemented. "
                "Use a diffusion_refiner checkpoint for refiner weights."
            )

        else:
            raise ValueError(
                f"Unknown checkpoint_type '{ckpt_type}'. "
                f"Supported: 'diffusion_refiner'."
            )

        meta = {
            "epoch":              ckpt.get("epoch"),
            "global_step":        ckpt.get("global_step"),
            "metrics":            ckpt.get("metrics", {}),
            "checkpoint_type":    ckpt_type,
            "checkpoint_version": ckpt.get("checkpoint_version"),
        }

        print(f"[ResDiS] Refiner weights loaded from: {checkpoint_path}")
        if meta["epoch"] is not None:
            print(f"  epoch={meta['epoch']}, "
                  f"loss_diff={meta['metrics'].get('loss_diff', 'N/A')}")
        return meta

    # 鈹€鈹€ Optimizer parameter grouping 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€

    def get_trainable_parameter_groups(self):
        """Return parameter groups for constructing an optimizer.

        Groups are filtered by current requires_grad state, which is
        managed by set_stage().

        Returns:
            list of dicts, each with keys "params" and "name".
            Example:
                [{"params": [...], "name": "refiner"},
                 {"params": [...], "name": "baseline"}]

            Returns an empty list if no parameters are trainable.
        """
        groups = []

        b_params = [p for p in self.baseline.parameters() if p.requires_grad]
        if b_params:
            groups.append({"params": b_params, "name": "baseline"})
        else:
            print("[ResDiS] WARNING: baseline has 0 trainable parameters.")

        if self.refiner is not None:
            r_params = [p for p in self.refiner.parameters()
                       if p.requires_grad]
            if r_params:
                groups.append({"params": r_params, "name": "refiner"})
            else:
                print("[ResDiS] WARNING: refiner has 0 trainable parameters.")

        n_total = sum(len(g["params"]) for g in groups)
        n_trainable = sum(
            sum(p.numel() for p in g["params"]) for g in groups
        )
        if n_total == 0:
            print("[ResDiS] ERROR: No trainable parameters in any group.")

        if self.debug:
            print(f"\n[ResDiS] get_trainable_parameter_groups  "
                  f"stage={self.stage}")
            for g in groups:
                n = sum(p.numel() for p in g["params"])
                print(f"  {g['name']}: {n:,} params")
            print(f"  TOTAL trainable: {n_trainable:,}")

        return groups

    # 鈹€鈹€ Helpers 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€

    def _print_stage_info(self):
        b_tot, b_tr = count_parameters(self.baseline)
        r_tot, r_tr = 0, 0
        if self.refiner is not None:
            r_tot, r_tr = count_parameters(self.refiner)
        print(f"\n[ResDiS] stage={self.stage}")
        print(f"  baseline:  total={b_tot:,}  trainable={b_tr:,}")
        if self.refiner is not None:
            print(f"  refiner:   total={r_tot:,}  trainable={r_tr:,}")

    @staticmethod
    def _pt(name, t):
        v = t.float()
        print(f"  [{name}]  shape={tuple(t.shape)}  "
              f"min={v.min().item():.4f}  max={v.max().item():.4f}  "
              f"mean={v.mean().item():.4f}  std={v.std().item():.4f}")


# ============================================================
# Config-driven builder
# ============================================================

def build_residual_diffusion_stereo(cfg):
    """Build a ResidualDiffusionStereo from a ConfigDict.

    Reads:
        cfg.model.stage
        cfg.model.freeze_baseline_in_diffusion
        cfg.model.debug

    Internally builds:
        - StereoBaseline    (via build_stereo_baseline)
        - ResidualDiffusionRefiner (via build_residual_diffusion_refiner)

    Args:
        cfg:  ConfigDict.

    Returns:
        ResidualDiffusionStereo (nn.Module).
    """
    from model.build_model import build_stereo_baseline
    from model.diffusion.residual_diffusion_refiner import (
        build_residual_diffusion_refiner,
    )

    mdl = cfg.get("model", {})
    stage = mdl.get("stage", "baseline")
    freeze_bsl = mdl.get("freeze_baseline_in_diffusion", True)
    debug = mdl.get("debug", False)

    print(f"[build_stereo] ResidualDiffusionStereo (ResDiS)")
    print(f"  stage={stage}, freeze_baseline_in_diffusion={freeze_bsl}")

    print(f"\n[build_stereo] Building baseline ...")
    baseline = build_stereo_baseline(cfg)

    print(f"\n[build_stereo] Building refiner ...")
    refiner = build_residual_diffusion_refiner(cfg)

    model = ResidualDiffusionStereo(
        baseline=baseline,
        refiner=refiner,
        stage=stage,
        freeze_baseline_in_diffusion=freeze_bsl,
        debug=debug,
    )

    summarize_trainable_modules(model)
    return model

if __name__ == '__main__':
    import torch

    print("=" * 55)
    print("Freeze / Unfreeze Utilities 鈥?Self Test")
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

    # 鈹€鈹€ Build a simple module 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    class TinyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 16, 3)
            self.bn = nn.BatchNorm2d(16)
            self.fc = nn.Linear(16, 10)

        def forward(self, x):
            return self.fc(self.bn(self.conv(x)).mean(dim=[-2, -1]))

    model = TinyNet()

    # 鈹€鈹€ Test 1: count_parameters 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 1: count_parameters ---")
    total, trainable = count_parameters(model)
    check(total > 0, f"total > 0 ({total:,})")
    check(trainable == total,
          f"trainable == total initially ({trainable:,} == {total:,})")

    # 鈹€鈹€ Test 2: freeze_module -> all requires_grad=False 鈹€鈹€鈹€
    print("\n--- Test 2: freeze_module -> all requires_grad=False ---")
    freeze_module(model)
    all_frozen = all(not p.requires_grad for p in model.parameters())
    check(all_frozen, "all params requires_grad=False after freeze")

    total2, trainable2 = count_parameters(model)
    check(trainable2 == 0,
          f"trainable == 0 after freeze (got {trainable2:,})")
    check(total2 == total,
          f"total unchanged ({total2:,} == {total:,})")

    # 鈹€鈹€ Test 3: unfreeze_module -> all requires_grad=True 鈹€鈹€
    print("\n--- Test 3: unfreeze_module -> all requires_grad=True ---")
    unfreeze_module(model)
    all_unfrozen = all(p.requires_grad for p in model.parameters())
    check(all_unfrozen, "all params requires_grad=True after unfreeze")

    total3, trainable3 = count_parameters(model)
    check(trainable3 == total3,
          f"trainable == total after unfreeze ({trainable3:,} == {total3:,})")

    # 鈹€鈹€ Test 4: partial freeze (only fc) 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 4: freeze only fc layer ---")
    freeze_module(model.fc)
    fc_frozen = all(not p.requires_grad for p in model.fc.parameters())
    check(fc_frozen, "fc params frozen")
    conv_trainable = all(p.requires_grad for p in model.conv.parameters())
    check(conv_trainable, "conv params still trainable")
    bn_trainable = all(p.requires_grad for p in model.bn.parameters())
    check(bn_trainable, "bn params still trainable")

    total4, trainable4 = count_parameters(model)
    check(trainable4 < total4,
          f"trainable ({trainable4:,}) < total ({total4:,})")

    # 鈹€鈹€ Test 5: set_requires_grad individual param 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 5: set_requires_grad on sub-module ---")
    set_requires_grad(model.conv, False)
    conv_frozen = all(not p.requires_grad for p in model.conv.parameters())
    check(conv_frozen, "conv params frozen via set_requires_grad")

    # 鈹€鈹€ Test 6: summarize_trainable_modules 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 6: summarize_trainable_modules ---")
    # Re-freeze fc and conv to show mixed state
    freeze_module(model.fc)
    freeze_module(model.conv)
    unfreeze_module(model.bn)
    summarize_trainable_modules(model)
    # Verify it didn't crash 鈥?already done if we're here
    check(True, "summarize printed without error")

    # 鈹€鈹€ Test 7: freeze/unfreeze idempotent 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 7: freeze / unfreeze idempotent ---")
    freeze_module(model)
    freeze_module(model)  # second time
    still_frozen = all(not p.requires_grad for p in model.parameters())
    check(still_frozen, "double freeze still frozen")

    unfreeze_module(model)
    unfreeze_module(model)  # second time
    still_unfrozen = all(p.requires_grad for p in model.parameters())
    check(still_unfrozen, "double unfreeze still unfrozen")

    # 鈹€鈹€ Test 8: empty module 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 8: empty module ---")
    empty = nn.Sequential()
    total8, trainable8 = count_parameters(empty)
    check(total8 == 0, f"empty total == 0 (got {total8})")
    check(trainable8 == 0, f"empty trainable == 0 (got {trainable8})")
    freeze_module(empty)  # should not crash
    unfreeze_module(empty)  # should not crash
    check(True, "freeze/unfreeze empty module: no crash")

    # 鈹€鈹€ Summary 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    total_checks = passed + failed
    print(f"\n{'=' * 55}")
    print(f"Results: {passed}/{total_checks} passed")
    if failed:
        print(f"         {failed} FAILED")
    else:
        print("Freeze / unfreeze utilities: All tests passed.")
    print("=" * 55)

    # 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
    # ResidualDiffusionStereo tests
    # 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲

    from model.build_model import build_stereo_baseline
    from model.diffusion.cost_context import CostContextBuilder
    from model.diffusion.residual_target import ResidualTargetBuilder
    from model.diffusion.diffusion_encoder import ResidualDiffusionEncoder
    from model.diffusion.residual_denoiser import ResidualUNetDenoiser
    from model.diffusion.residual_diffusion_refiner import (
        ResidualDiffusionRefiner,
    )
    from utils.config import build_config

    print(f"\n{'=' * 55}")
    print("ResidualDiffusionStereo 鈥?Self Test")
    print("=" * 55)

    wsp = 0
    wsf = 0

    def ws_check(cond, msg):
        global wsp, wsf
        if cond:
            wsp += 1
            print(f"  [PASS] {msg}")
        else:
            wsf += 1
            print(f"  [FAIL] {msg}")

    # 鈹€鈹€ Build sub-modules (small config for speed) 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    B, H, W, fs, Hf, Wf, D = 2, 256, 512, 4, 64, 128, 48
    R = 8.0

    # Load config to build baseline
    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)

    baseline = build_stereo_baseline(cfg)

    refiner = ResidualDiffusionRefiner(
        context_builder=CostContextBuilder(
            feature_channels=64, feature_context_channels=16, norm_type="gn",
        ),
        target_builder=ResidualTargetBuilder(
            feature_scale=fs, residual_clip_range=R,
        ),
        diffusion_encoder=ResidualDiffusionEncoder(
            num_timesteps=100, beta_schedule="cosine",
        ),
        denoiser=ResidualUNetDenoiser(
            context_channels=23, base_channels=32,
            channel_mults=(1, 2, 4),
            num_res_blocks=1, attention_levels=(2,),
        ),
        residual_clip_range=R, feature_scale=fs, max_disp=192,
        clamp_x0_pred=True,
    )

    # 鈹€鈹€ Dummy batch 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    def _make_batch():
        return {
            "left_rgb":            torch.rand(B, 3, H, W).clamp(0, 1),
            "right_nir":           torch.rand(B, 1, H, W).clamp(0, 1),
            "disp_filtered":       torch.rand(B, H, W) * 30,
            "valid_filtered":      torch.ones(B, H, W, dtype=torch.bool),
            "disp_single":         torch.rand(B, H, W) * 30,
            "valid_single":        torch.ones(B, H, W, dtype=torch.bool),
            "sample_id":           ["ws_0", "ws_1"],
        }

    # 鈹€鈹€ Test 1: mode="baseline" 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 1: mode='baseline' ---")
    ws = ResidualDiffusionStereo(baseline, refiner, stage="baseline",
                                  debug=False)
    ws.eval()
    with torch.no_grad():
        out1 = ws(_make_batch())
    ws_check(out1["mode"] == "baseline", f"mode = 'baseline' (got '{out1['mode']}')")
    ws_check(out1["d0"].shape == (B, H, W), f"d0: ({B},{H},{W})")
    ws_check(out1["d0_low"].shape == (B, Hf, Wf), f"d0_low: ({B},{Hf},{Wf})")
    ws_check("loss_diff" not in out1, "no loss_diff in baseline mode")
    ws_check("d_final" not in out1, "no d_final in baseline mode")
    ws_check(torch.isfinite(out1["d0"]).all(), "d0 finite")

    # Confirm refiner is frozen
    b_tr = count_parameters(ws.baseline)[1]
    r_tr = count_parameters(ws.refiner)[1]
    ws_check(b_tr > 0, f"baseline trainable ({b_tr:,}) > 0")
    ws_check(r_tr == 0, f"refiner frozen ({r_tr:,} == 0)")

    # 鈹€鈹€ Test 2: mode="diffusion_frozen" 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 2: mode='diffusion_frozen' ---")
    ws.set_stage("diffusion_frozen")
    ws.eval()
    with torch.no_grad():
        out2 = ws(_make_batch())
    ws_check(out2["mode"] == "diffusion_frozen",
             f"mode = 'diffusion_frozen' (got '{out2['mode']}')")
    ws_check(out2["d_final"].shape == (B, H, W),
             f"d_final: ({B},{H},{W}) (got {tuple(out2['d_final'].shape)})")
    ws_check(out2["d_final_low"].shape == (B, Hf, Wf), "d_final_low shape")
    ws_check(out2["loss_diff"].dim() == 0, "loss_diff is scalar")
    ws_check(out2["loss_diff"].item() > 0, "loss_diff > 0")
    ws_check(torch.isfinite(out2["d_final"]).all(), "d_final finite")
    ws_check(torch.isfinite(out2["loss_diff"]).item(), "loss_diff finite")

    # Confirm baseline frozen, refiner trainable
    b_tr2 = count_parameters(ws.baseline)[1]
    r_tr2 = count_parameters(ws.refiner)[1]
    ws_check(b_tr2 == 0, f"baseline frozen ({b_tr2:,} == 0)")
    ws_check(r_tr2 > 0, f"refiner trainable ({r_tr2:,}) > 0")

    # 鈹€鈹€ Test 3: backward in diffusion_frozen 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 3: backward in diffusion_frozen ---")
    ws.train()
    ws.set_stage("diffusion_frozen")
    out3 = ws(_make_batch())
    loss3 = out3["loss_diff"]
    ws.zero_grad()
    loss3.backward()

    bs_grad_any = any(
        p.grad is not None for p in ws.baseline.parameters()
    )
    ws_check(not bs_grad_any,
             f"baseline has NO grad in diffusion_frozen (got grad: {bs_grad_any})")

    ref_grad_all = all(
        p.grad is not None for p in ws.refiner.denoiser.parameters()
    )
    ws_check(ref_grad_all, "refiner denoiser params all have grad")

    # 鈹€鈹€ Test 4: mode="joint" 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 4: mode='joint' ---")
    ws.set_stage("joint")
    out4 = ws(_make_batch())
    ws_check(out4["mode"] == "joint",
             f"mode = 'joint' (got '{out4['mode']}')")
    ws_check(out4["d_final"].shape == (B, H, W), "d_final shape")
    ws_check(out4["loss_diff"].dim() == 0, "loss_diff is scalar")
    ws_check(torch.isfinite(out4["d_final"]).all(), "d_final finite")

    # Confirm both trainable
    b_tr4 = count_parameters(ws.baseline)[1]
    r_tr4 = count_parameters(ws.refiner)[1]
    ws_check(b_tr4 > 0, f"baseline trainable ({b_tr4:,}) > 0")
    ws_check(r_tr4 > 0, f"refiner trainable ({r_tr4:,}) > 0")

    # 鈹€鈹€ Test 5: backward in joint 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 5: backward in joint ---")
    ws.set_stage("joint")
    out5 = ws(_make_batch())
    loss5 = out5["loss_diff"]
    ws.zero_grad()
    loss5.backward()

    bs_grad5 = any(
        p.grad is not None for p in ws.baseline.parameters()
    )
    ref_grad5 = all(
        p.grad is not None for p in ws.refiner.denoiser.parameters()
    )
    ws_check(bs_grad5, "baseline has grad in joint mode")
    ws_check(ref_grad5, "refiner denoiser params all have grad")

    # Test 6: mode="sample" no-GT inference
    print("\n--- Test 6: mode='sample' no-GT inference ---")
    ws_sample = ResidualDiffusionStereo(baseline, refiner, stage="sample")
    out6 = ws_sample(_make_batch())
    ws_check(out6["mode"] == "sample", "constructor: sample stage works")
    ws_check(out6["infer_available"], "sample infer_available=True")
    ws_check(not out6["used_gt_in_infer"], "sample does not use GT")
    ws_check(torch.allclose(out6["d_final"], out6["d0"]),
             "sample identity decode: d_final == d0")

    # 鈹€鈹€ Test 7: forward(mode=...) override 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 7: forward mode override ---")
    ws.set_stage("baseline")
    # Explicit override to diffusion_frozen
    out7 = ws(_make_batch(), mode="diffusion_frozen")
    ws_check(out7["mode"] == "diffusion_frozen",
             "override to diffusion_frozen works")
    ws_check("d_final" in out7, "d_final present after override")
    # Stage should be unchanged after explicit override
    ws_check(ws.stage == "baseline",
             f"self.stage unchanged after override (got '{ws.stage}')")

    # 鈹€鈹€ Test 8: debug mode 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 8: debug mode ---")
    ws_dbg = ResidualDiffusionStereo(baseline, refiner, stage="baseline",
                                      debug=True)
    ws_dbg.eval()
    with torch.no_grad():
        _ = ws_dbg(_make_batch())
    ws_dbg.set_stage("diffusion_frozen")
    with torch.no_grad():
        _ = ws_dbg(_make_batch())
    ws_check(True, "debug mode prints without error")

    # 鈹€鈹€ Test 9: summarize_trainable_modules 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 9: summarize after stage switches ---")
    ws.set_stage("diffusion_frozen")
    summarize_trainable_modules(ws)
    ws_check(True, "summarize prints without error")

    # 鈹€鈹€ Test 10: B=1 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 10: batch size B=1 ---")
    batch1 = {
        "left_rgb":            torch.rand(1, 3, H, W).clamp(0, 1),
        "right_nir":           torch.rand(1, 1, H, W).clamp(0, 1),
        "disp_filtered":       torch.rand(1, H, W) * 30,
        "valid_filtered":      torch.ones(1, H, W, dtype=torch.bool),
        "disp_single":         torch.rand(1, H, W) * 30,
        "valid_single":        torch.ones(1, H, W, dtype=torch.bool),
        "sample_id":           ["ws_1"],
    }
    ws.set_stage("diffusion_frozen")
    ws.eval()
    with torch.no_grad():
        out10 = ws(batch1)
    ws_check(out10["d_final"].shape[0] == 1, "B=1: d_final batch dim = 1")
    ws_check(torch.isfinite(out10["loss_diff"]).item(), "B=1: loss_diff finite")

    # 鈹€鈹€ Summary 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    ws_total = wsp + wsf
    print(f"\n{'=' * 55}")
    print(f"Results: {wsp}/{ws_total} passed")
    if wsf:
        print(f"         {wsf} FAILED")
    else:
        print("ResidualDiffusionStereo: All tests passed.")
    print("=" * 55)

    # 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
    # build_residual_diffusion_stereo from config tests
    # 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲

    from model.build_model import build_residual_diffusion_stereo

    print(f"\n{'=' * 55}")
    print("build_residual_diffusion_stereo (config) -- Self Test")
    print("=" * 55)

    cb_passed = 0
    cb_failed = 0

    def cb_check(cond, msg):
        global cb_passed, cb_failed
        if cond:
            cb_passed += 1
            print(f"  [PASS] {msg}")
        else:
            cb_failed += 1
            print(f"  [FAIL] {msg}")

    # 鈹€鈹€ 1. build from config 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 1: build from config ---")
    cfg2 = build_config(cfg_path)
    # Override stage for testing
    cfg2.residual_diffusion_stereo.stage = "baseline"

    resdis = build_residual_diffusion_stereo(cfg2)
    # Use type-name check to avoid __main__ vs module dual-import issue
    cb_check(type(resdis).__name__ == "ResidualDiffusionStereo",
             f"returns ResidualDiffusionStereo (got {type(resdis).__name__})")

    total_p, trainable_p = count_parameters(resdis)
    cb_check(total_p > 3_000_000,
             f"total params > 3M ({total_p:,})")
    cb_check(trainable_p == count_parameters(resdis.baseline)[0],
             "stage=baseline: only baseline trainable")

    # 鈹€鈹€ 2. config params match (before set_stage changes it) 鈹€
    print("\n--- Test 2: config params match ---")
    rds_cfg = cfg2.residual_diffusion_stereo
    cb_check(resdis.stage == "baseline",
             f"stage: 'baseline' (built from config)")
    cb_check(resdis.freeze_baseline_in_diffusion == rds_cfg.freeze_baseline_in_diffusion,
             f"freeze_baseline_in_diffusion: {resdis.freeze_baseline_in_diffusion}")

    # 鈹€鈹€ 3. mode="baseline" forward 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 3: config-built mode='baseline' forward ---")
    resdis.eval()
    with torch.no_grad():
        out_cb1 = resdis(_make_batch())
    cb_check(out_cb1["mode"] == "baseline", "mode = 'baseline'")
    cb_check(out_cb1["d0"].shape == (B, H, W), f"d0: ({B},{H},{W})")
    cb_check("loss_diff" not in out_cb1, "no loss_diff in baseline mode")

    # 鈹€鈹€ 4. mode="diffusion_frozen" forward 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 4: config-built mode='diffusion_frozen' forward ---")
    resdis.set_stage("diffusion_frozen")
    resdis.eval()
    with torch.no_grad():
        out_cb2 = resdis(_make_batch())
    cb_check(out_cb2["mode"] == "diffusion_frozen",
             "mode = 'diffusion_frozen'")
    cb_check(out_cb2["d_final"].shape == (B, H, W),
             f"d_final: ({B},{H},{W})")
    cb_check(out_cb2["loss_diff"].dim() == 0, "loss_diff is scalar")
    cb_check(torch.isfinite(out_cb2["loss_diff"]).item(),
             "loss_diff finite")

    # 鈹€鈹€ 5. backward 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 5: config-built backward ---")
    resdis.train()
    resdis.set_stage("diffusion_frozen")
    out_cb5 = resdis(_make_batch())
    loss_cb5 = out_cb5["loss_diff"]
    resdis.zero_grad()
    loss_cb5.backward()

    ref_grad = all(
        p.grad is not None
        for p in resdis.refiner.denoiser.parameters()
    )
    cb_check(ref_grad, "refiner denoiser params have grad")

    # 鈹€鈹€ Summary 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    cb_total = cb_passed + cb_failed
    print(f"\n{'=' * 55}")
    print(f"Results: {cb_passed}/{cb_total} passed")
    if cb_failed:
        print(f"         {cb_failed} FAILED")
    else:
        print("build_residual_diffusion_stereo: All tests passed.")
    print("=" * 55)

    # 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲
    # Checkpoint & parameter group tests
    # 鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲鈺愨晲

    import tempfile

    print(f"\n{'=' * 55}")
    print("Checkpoint & Parameter Groups -- Self Test")
    print("=" * 55)

    ck_passed = 0
    ck_failed = 0

    def ck_check(cond, msg):
        global ck_passed, ck_failed
        if cond:
            ck_passed += 1
            print(f"  [PASS] {msg}")
        else:
            ck_failed += 1
            print(f"  [FAIL] {msg}")

    # Build a fresh ResDiS for these tests
    ws2 = ResidualDiffusionStereo(baseline, refiner, stage="baseline",
                                   debug=False)

    # 鈹€鈹€ Test 1: stage="baseline" param groups 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 1: stage='baseline' param groups ---")
    ws2.set_stage("baseline")
    groups1 = ws2.get_trainable_parameter_groups()
    names1 = [g["name"] for g in groups1]
    ck_check("baseline" in names1,
             f"groups contain 'baseline' (got {names1})")
    ck_check("refiner" not in names1,
             f"groups do NOT contain 'refiner' (got {names1})")
    ck_check(len(groups1) == 1,
             f"exactly 1 group (got {len(groups1)})")

    baseline_params_count = sum(p.numel() for p in groups1[0]["params"])
    ck_check(baseline_params_count == count_parameters(ws2.baseline)[0],
             f"baseline group covers all baseline params "
             f"({baseline_params_count:,})")

    # 鈹€鈹€ Test 2: stage="diffusion_frozen" param groups 鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 2: stage='diffusion_frozen' param groups ---")
    ws2.set_stage("diffusion_frozen")
    groups2 = ws2.get_trainable_parameter_groups()
    names2 = [g["name"] for g in groups2]
    ck_check("refiner" in names2,
             f"groups contain 'refiner' (got {names2})")
    ck_check("baseline" not in names2,
             f"groups do NOT contain 'baseline' (got {names2})")
    ck_check(len(groups2) == 1,
             f"exactly 1 group (got {len(groups2)})")

    refiner_params_count = sum(p.numel() for p in groups2[0]["params"])
    ck_check(refiner_params_count == count_parameters(ws2.refiner)[0],
             f"refiner group covers all refiner params "
             f"({refiner_params_count:,})")

    # 鈹€鈹€ Test 3: stage="joint" param groups 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 3: stage='joint' param groups ---")
    ws2.set_stage("joint")
    groups3 = ws2.get_trainable_parameter_groups()
    names3 = [g["name"] for g in groups3]
    ck_check("baseline" in names3 and "refiner" in names3,
             f"groups contain both 'baseline' and 'refiner' (got {names3})")
    ck_check(len(groups3) == 2,
             f"exactly 2 groups (got {len(groups3)})")

    # 鈹€鈹€ Test 4: freeze / param group consistency 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 4: freeze state and param groups match ---")
    ws2.set_stage("diffusion_frozen")
    # Baseline should be frozen
    bs_frozen = all(not p.requires_grad for p in ws2.baseline.parameters())
    ck_check(bs_frozen, "baseline all requires_grad=False")
    # Refiner should be trainable
    rf_trainable = all(p.requires_grad for p in ws2.refiner.parameters())
    ck_check(rf_trainable, "refiner all requires_grad=True")

    groups4 = ws2.get_trainable_parameter_groups()
    ck_check(len(groups4) == 1 and groups4[0]["name"] == "refiner",
             "only refiner in param groups after freeze")

    # 鈹€鈹€ Test 5: load_baseline_weights 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 5: load_baseline_weights ---")
    with tempfile.TemporaryDirectory() as tmpdir:
        from utils.checkpoint import save_checkpoint

        # Save a dummy baseline checkpoint
        ckpt_path = os.path.join(tmpdir, "baseline_test.pt")
        save_checkpoint(
            ckpt_path, ws2.baseline,
            epoch=10, global_step=320,
            metrics={"epe_filtered": 1.85, "epe_single": 3.2},
            checkpoint_type="baseline",
        )

        # Corrupt baseline weights
        for p in ws2.baseline.parameters():
            p.data.add_(torch.randn_like(p) * 100)

        # Snapshot corrupted weights
        w_corrupt = next(iter(ws2.baseline.parameters())).clone()

        # Load
        meta = ws2.load_baseline_weights(ckpt_path)
        ck_check(meta["epoch"] == 10, f"epoch restored: {meta['epoch']}")
        ck_check(meta["metrics"]["epe_filtered"] == 1.85,
                 f"epe_filtered restored: {meta['metrics']['epe_filtered']}")

        # Weights should be restored
        w_restored = next(iter(ws2.baseline.parameters()))
        diff = (w_corrupt - w_restored).abs().max().item()
        ck_check(diff > 10, f"weights restored (max diff from corrupt={diff:.1f})")

    # 鈹€鈹€ Test 6: load_refiner_weights 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 6: load_refiner_weights ---")
    with tempfile.TemporaryDirectory() as tmpdir:
        # Save a diffusion_refiner checkpoint
        ckpt_path2 = os.path.join(tmpdir, "refiner_test.pt")
        denoiser_sd = {
            k: v.clone() for k, v in ws2.refiner.denoiser.state_dict().items()
        }
        torch.save({
            "checkpoint_type": "diffusion_refiner",
            "checkpoint_version": 2,
            "denoiser_state_dict": denoiser_sd,
            "epoch": 5, "global_step": 160,
            "metrics": {"loss_diff": 0.034},
        }, ckpt_path2)

        # Corrupt denoiser weights
        for p in ws2.refiner.denoiser.parameters():
            p.data.add_(torch.randn_like(p) * 100)

        w_corrupt2 = next(iter(ws2.refiner.denoiser.parameters())).clone()

        # Load
        meta2 = ws2.load_refiner_weights(ckpt_path2)
        ck_check(meta2["epoch"] == 5, f"epoch restored: {meta2['epoch']}")
        ck_check(meta2["checkpoint_type"] == "diffusion_refiner",
                 "checkpoint_type = diffusion_refiner")

        # Weights restored
        w_restored2 = next(iter(ws2.refiner.denoiser.parameters()))
        diff2 = (w_corrupt2 - w_restored2).abs().max().item()
        ck_check(diff2 > 10,
                 f"denoiser weights restored (max diff from corrupt={diff2:.1f})")

    # 鈹€鈹€ Test 7: load_refiner with baseline ckpt -> error 鈹€鈹€鈹€
    print("\n--- Test 7: load_refiner with baseline ckpt -> error ---")
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path3 = os.path.join(tmpdir, "baseline_test2.pt")
        torch.save({
            "checkpoint_type": "baseline",
            "model_state_dict": {},
            "epoch": 1, "global_step": 10,
        }, ckpt_path3)

        try:
            ws2.load_refiner_weights(ckpt_path3)
            ck_check(False, "should raise ValueError for baseline ckpt")
        except ValueError as e:
            ck_check("baseline" in str(e).lower(),
                     f"correctly rejects baseline ckpt: {str(e)[:60]}")

    # 鈹€鈹€ Test 8: load_baseline_weights from refiner ckpt
    #          (warns but doesn't crash) 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    print("\n--- Test 8: load_baseline from non-baseline ckpt (warn) ---")
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path4 = os.path.join(tmpdir, "refiner_test2.pt")
        torch.save({
            "checkpoint_type": "diffusion_refiner",
            "model_state_dict": {
                k: v.clone()
                for k, v in ws2.baseline.state_dict().items()
            },
            "epoch": 3, "global_step": 50,
        }, ckpt_path4)

        meta4 = ws2.load_baseline_weights(ckpt_path4)
        ck_check(isinstance(meta4, dict),
                 f"load_baseline from refiner ckpt returns metadata")
        ck_check(meta4["epoch"] == 3, f"epoch = 3 (got {meta4['epoch']})")

    # 鈹€鈹€ Summary 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
    ck_total = ck_passed + ck_failed
    print(f"\n{'=' * 55}")
    print(f"Results: {ck_passed}/{ck_total} passed")
    if ck_failed:
        print(f"         {ck_failed} FAILED")
    else:
        print("Checkpoint & parameter groups: All tests passed.")
    print("=" * 55)
