"""ResDiS unified loss module.

    from loss.resdis_loss import ResDiSLoss, build_resdis_loss, flatten_loss_dict

    loss_module = build_resdis_loss(cfg)
    model_out = resdis(batch)                # ResidualDiffusionStereo.forward
    loss_out  = loss_module(model_out, batch)
    loss_out["total_loss"].backward()

    # For logging:
    flat = flatten_loss_dict(loss_out)
    # -> {"total_loss": 1.23, "base_epe_filtered": 2.5, ...}
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch
import torch.nn as nn

from loss import DisparityLossWrapper, build_disparity_loss
from loss.feature_alignment import feature_alignment_ranking_loss


# ── Prefix map: DispLossWrapper output key -> flattened key ─
_BASE_PREFIX = "base"
_TEACHER_FORCED_FINAL_PREFIX = "teacher_forced_final"

_DISP_METRIC_MAP = [
    ("loss_filtered",       "loss_filtered"),
    ("loss_single",         "loss_single"),
    ("epe_filtered",        "epe_filtered"),
    ("epe_single",          "epe_single"),
    ("bad1_filtered",       "bad1_filtered"),
    ("bad2_filtered",       "bad2_filtered"),
    ("bad3_filtered",       "bad3_filtered"),
    ("bad1_single",         "bad1_single"),
    ("bad2_single",         "bad2_single"),
    ("bad3_single",         "bad3_single"),
    ("valid_filtered_ratio","valid_filtered_ratio"),
    ("valid_single_ratio",  "valid_single_ratio"),
]

_DIFF_METRIC_KEYS = [
    "clip_ratio",
    "abs_residual_mean",
    "valid_low_ratio",
]


class ResDiSLoss(nn.Module):
    """Unified loss for ResidualDiffusionStereo training.

    Computes L_total = w_base * L_base + w_diff * L_diff + w_final * L_final.
    Which terms are active depends on the stage (mode).

    Output is a flat dict with prefixed keys suitable for direct logging:
        total_loss
        loss_base, loss_diff, loss_final
        weighted_loss_base, weighted_loss_diff, weighted_loss_final
        base_epe_filtered, base_bad1_filtered, ...
        teacher_forced_final_epe_filtered,
        teacher_forced_final_bad1_filtered, ...
        diff_clip_ratio, diff_abs_residual_mean, ...
        timestep_min, timestep_max, timestep_mean
        mode, w_base, w_diff, w_final

    Args:
        disparity_loss:               a DisparityLossWrapper (or compatible).
        w_base:                        weight for L_base (default 1.0).
        w_diff:                        weight for L_diff (default 1.0).
        w_final:                       weight for L_final (default 1.0).
        compute_d0_metrics_in_diffusion: if True, also compute d0 EPE / bad-K
                                      in diffusion_frozen mode for logging
                                      (does not affect total_loss).
        debug:                         print per-stage loss breakdown.
    """

    def __init__(self, disparity_loss, w_base=1.0, w_diff=1.0, w_final=1.0,
                 compute_d0_metrics_in_diffusion=True,
                 feature_align_weight=0.0,
                 feature_align_margin=0.2,
                 feature_align_negative_offset=4.0,
                 feature_scale=4,
                 debug=False):
        super().__init__()
        self.disparity_loss = disparity_loss
        self.w_base = float(w_base)
        self.w_diff = float(w_diff)
        self.w_final = float(w_final)
        self.compute_d0_metrics_in_diffusion = compute_d0_metrics_in_diffusion
        self.feature_align_weight = float(feature_align_weight)
        self.feature_align_margin = float(feature_align_margin)
        self.feature_align_negative_offset = float(feature_align_negative_offset)
        self.feature_scale = int(feature_scale)
        self.debug = debug

    def forward(self, model_outputs, batch, mode=None):
        """Compute the weighted total loss and collect all metrics.

        Returns a flat dict — no nested sub-dicts.  All logging-only
        values are python floats (detached where necessary).

        Args:
            model_outputs:  dict from ResidualDiffusionStereo.forward.
            batch:          dict from DataLoader.
            mode:           optional override string.

        Returns:
            flat dict (see class docstring).
        """
        stage = mode if mode is not None else model_outputs.get("mode", None)

        if stage is None:
            raise ValueError(
                "ResDiSLoss.forward: cannot determine mode.  "
                "Pass mode=... explicitly or ensure model_outputs contains "
                "'mode'."
            )

        if stage == "baseline":
            result = self._forward_baseline(model_outputs, batch)

        elif stage == "diffusion_frozen":
            result = self._forward_diffusion_frozen(model_outputs, batch)

        elif stage == "joint":
            result = self._forward_joint(model_outputs, batch)

        else:
            raise ValueError(
                f"ResDiSLoss: unsupported mode '{stage}'.  "
                f"Supported: baseline, diffusion_frozen, joint."
            )

        # ── Common post-processing ──────────────────────────
        result["mode"] = stage
        self._inject_diffusion_metrics(result, model_outputs)
        self._validate(result["total_loss"])

        if self.debug:
            self._print_debug(result, stage)

        return result

    # ── Per-mode implementations ────────────────────────────

    def _forward_baseline(self, model_outputs, batch):
        d0 = self._require(model_outputs, "d0", "baseline mode")
        base_out = self.disparity_loss(d0, batch)

        wb = self.w_base
        result = {
            "total_loss":           base_out["loss"],
            "loss_base":            base_out["loss"],
            "weighted_loss_base":   wb * base_out["loss"],
            "loss_diff":            None,
            "weighted_loss_diff":   None,
            "loss_final":           None,
            "weighted_loss_final":  None,
            "w_base":               wb,
            "w_diff":               0.0,
            "w_final":             0.0,
        }
        self._inject_disp_metrics(result, base_out, _BASE_PREFIX)
        self._inject_feature_alignment_loss(result, model_outputs, batch)
        return result

    def _forward_diffusion_frozen(self, model_outputs, batch):
        loss_diff = self._require_loss_diff(model_outputs)
        d_final = self._require(model_outputs, "d_final", "diffusion_frozen")
        final_out = self.disparity_loss(d_final, batch)

        wd = self.w_diff
        wf = self.w_final
        wb_loss = wd * loss_diff
        wf_loss = wf * final_out["loss"]

        result = {
            "total_loss":           wb_loss + wf_loss,
            "loss_base":            None,
            "weighted_loss_base":   None,
            "loss_diff":            loss_diff,
            "weighted_loss_diff":   wb_loss,
            "loss_final":           final_out["loss"],
            "weighted_loss_final":  wf_loss,
            "w_base":               0.0,
            "w_diff":               wd,
            "w_final":              wf,
        }
        result["infer_available"] = False
        self._inject_disp_metrics(
            result, final_out, _TEACHER_FORCED_FINAL_PREFIX
        )

        if self.compute_d0_metrics_in_diffusion:
            d0 = self._require(model_outputs, "d0", "diffusion_frozen (d0)")
            with torch.no_grad():
                base_out = self.disparity_loss(d0, batch)
                self._inject_disp_metrics(result, base_out, _BASE_PREFIX)

        return result

    def _forward_joint(self, model_outputs, batch):
        d0 = self._require(model_outputs, "d0", "joint mode")
        loss_diff = self._require_loss_diff(model_outputs)
        d_final = self._require(model_outputs, "d_final", "joint mode")

        base_out = self.disparity_loss(d0, batch)
        final_out = self.disparity_loss(d_final, batch)

        wb, wd, wf = self.w_base, self.w_diff, self.w_final
        wb_loss = wb * base_out["loss"]
        wd_loss = wd * loss_diff
        wf_loss = wf * final_out["loss"]

        result = {
            "total_loss":           wb_loss + wd_loss + wf_loss,
            "loss_base":            base_out["loss"],
            "weighted_loss_base":   wb_loss,
            "loss_diff":            loss_diff,
            "weighted_loss_diff":   wd_loss,
            "loss_final":           final_out["loss"],
            "weighted_loss_final":  wf_loss,
            "w_base":               wb,
            "w_diff":               wd,
            "w_final":              wf,
        }
        self._inject_disp_metrics(result, base_out, _BASE_PREFIX)
        result["infer_available"] = False
        self._inject_disp_metrics(
            result, final_out, _TEACHER_FORCED_FINAL_PREFIX
        )
        self._inject_feature_alignment_loss(result, model_outputs, batch)
        return result

    # ── Metric injection helpers ─────────────────────────────

    @staticmethod
    def _inject_disp_metrics(result, disp_out, prefix):
        """Flatten disparity metrics with a prefix into the result dict."""
        for src_key, dst_key in _DISP_METRIC_MAP:
            full_key = f"{prefix}_{dst_key}"
            if src_key in disp_out:
                val = disp_out[src_key]
                value = (
                    val.item() if isinstance(val, torch.Tensor) else val
                )
                result[full_key] = value
                if prefix == _BASE_PREFIX:
                    result[f"baseline_{dst_key}"] = value

    @staticmethod
    def _inject_diffusion_metrics(result, model_outputs):
        """Extract diffusion/residual stats from model_outputs."""
        ref = model_outputs.get("refiner", None)

        # loss_diff as a float for logging
        ld = result.get("loss_diff")
        if ld is not None:
            result["diff_loss"] = (
                ld.item() if isinstance(ld, torch.Tensor) else float(ld)
            )

        # Stats from refiner sub-dict or top-level
        for key in _DIFF_METRIC_KEYS:
            val = None
            if isinstance(ref, dict) and key in ref:
                val = ref[key]
            elif key in model_outputs:
                val = model_outputs[key]
            if val is not None:
                result[f"diff_{key}"] = (
                    val.item() if isinstance(val, torch.Tensor) else float(val)
                )

        # Timestep stats
        ts = None
        if isinstance(ref, dict) and "timesteps" in ref:
            ts = ref["timesteps"]
        elif "timesteps" in model_outputs:
            ts = model_outputs["timesteps"]
        if ts is not None:
            t = ts.float()
            result["timestep_min"] = t.min().item()
            result["timestep_max"] = t.max().item()
            result["timestep_mean"] = t.mean().item()

    # ── Helpers ──────────────────────────────────────────────

    def _inject_feature_alignment_loss(self, result, model_outputs, batch):
        """Optionally add RGB/NIR feature correspondence ranking loss."""
        if self.feature_align_weight <= 0:
            result["loss_feature_align"] = None
            result["weighted_loss_feature_align"] = None
            result["w_feature_align"] = 0.0
            return

        baseline = model_outputs.get("baseline", {})
        feat_meta = baseline.get("feature_alignment", {})
        F_L = feat_meta.get("F_L_projected", baseline.get("F_L"))
        F_R = feat_meta.get("F_R_projected", baseline.get("F_R"))
        if F_L is None or F_R is None:
            result["loss_feature_align"] = None
            result["weighted_loss_feature_align"] = None
            result["w_feature_align"] = 0.0
            return

        loss_align, stats = feature_alignment_ranking_loss(
            F_L, F_R, batch,
            feature_scale=self.feature_scale,
            margin=self.feature_align_margin,
            negative_offset=self.feature_align_negative_offset,
        )
        weighted = self.feature_align_weight * loss_align
        result["loss_feature_align"] = loss_align
        result["weighted_loss_feature_align"] = weighted
        result["w_feature_align"] = self.feature_align_weight
        result["total_loss"] = result["total_loss"] + weighted
        for key, val in stats.items():
            result[key] = val

    @staticmethod
    def _require(d, key, context=""):
        if key not in d:
            raise KeyError(
                f"ResDiSLoss: '{key}' not found in model_outputs "
                f"(context: {context}).  Available: {list(d.keys())}"
            )
        return d[key]

    @staticmethod
    def _require_loss_diff(model_outputs):
        if "loss_diff" in model_outputs:
            return model_outputs["loss_diff"]
        if "refiner" in model_outputs and "loss_diff" in model_outputs["refiner"]:
            return model_outputs["refiner"]["loss_diff"]
        raise KeyError(
            f"ResDiSLoss: 'loss_diff' not found in model_outputs.  "
            f"Available top-level keys: {list(model_outputs.keys())}"
        )

    @staticmethod
    def _validate(total_loss):
        assert total_loss is not None, "total_loss is None"
        assert total_loss.dim() == 0, (
            f"total_loss must be scalar, got dim={total_loss.dim()}"
        )
        assert torch.isfinite(total_loss), "total_loss is not finite"

    @staticmethod
    def _print_debug(result, stage):
        print(f"\n[ResDiSLoss] mode={stage}")
        for key in ("loss_base", "loss_diff", "loss_final"):
            v = result.get(key)
            if v is not None:
                label = "total" if key == "total_loss" else key
                print(f"  {label}:   {v.item() if isinstance(v, torch.Tensor) else v:.4f}")
        print(f"  total_loss: {result['total_loss'].item():.4f}")
        epes = [k for k in result if k.endswith("_epe_filtered")]
        for k in epes:
            v = result.get(k)
            if v is not None:
                print(f"  {k}: {v:.2f} px")


# ════════════════════════════════════════════════════════════
# Flatten utility
# ════════════════════════════════════════════════════════════

def flatten_loss_dict(loss_outputs):
    """Flatten a ResDiSLoss output dict into a logger-friendly plain dict.

    All None values are omitted.  All tensors are converted to float via .item().

    Args:
        loss_outputs:  dict returned by ResDiSLoss.forward.

    Returns:
        flat dict of {str: float|int|str|None}  suitable for
        TensorBoard, wandb, or JSON logging.
    """
    flat = {}
    for key, val in loss_outputs.items():
        if val is None:
            continue
        if isinstance(val, torch.Tensor):
            flat[key] = val.item()
        elif isinstance(val, (int, float, str, bool)):
            flat[key] = val
        # skip nested dicts (they were already flattened by forward)
    return flat


# ════════════════════════════════════════════════════════════
# Config-driven builder
# ════════════════════════════════════════════════════════════

def build_resdis_loss(cfg):
    """Build a ResDiSLoss from a ConfigDict.

    Reads cfg.resdis_loss:
        w_base                         (float, default 1.0)
        w_diff                         (float, default 1.0)
        w_final                        (float, default 1.0)
        compute_d0_metrics_in_diffusion (bool,  default True)
        debug                          (bool,  default False)

    Falls back to cfg.loss for DisparityLoss (lambda_single, beta).

    Args:
        cfg:  ConfigDict.

    Returns:
        ResDiSLoss (nn.Module).
    """
    disp_loss_fn = build_disparity_loss(cfg)
    disp_wrapper = DisparityLossWrapper(
        disp_loss_fn,
        max_disp=cfg.geometry.get("max_disp", None),
    )

    rdl = cfg.get("resdis_loss", {})
    w_base = rdl.get("w_base", 1.0)
    w_diff = rdl.get("w_diff", 1.0)
    w_final = rdl.get("w_final", 1.0)
    compute_d0 = rdl.get("compute_d0_metrics_in_diffusion", True)
    fa = cfg.get("feature_alignment", {})
    feature_align_weight = fa.get("loss_weight", 0.0)
    feature_align_margin = fa.get("margin", 0.2)
    feature_align_negative_offset = fa.get("negative_offset", 4.0)
    feature_scale = cfg.geometry.get("feature_scale", 4)
    debug = rdl.get("debug", False)

    print(f"[build_resdis_loss] ResDiSLoss")
    print(f"  w_base={w_base}, w_diff={w_diff}, w_final={w_final}")
    print(f"  compute_d0_metrics_in_diffusion={compute_d0}")
    if feature_align_weight > 0:
        print(f"  feature_align_weight={feature_align_weight}")

    return ResDiSLoss(
        disparity_loss=disp_wrapper,
        w_base=w_base, w_diff=w_diff, w_final=w_final,
        compute_d0_metrics_in_diffusion=compute_d0,
        feature_align_weight=feature_align_weight,
        feature_align_margin=feature_align_margin,
        feature_align_negative_offset=feature_align_negative_offset,
        feature_scale=feature_scale,
        debug=debug,
    )


# ════════════════════════════════════════════════════════════
# Self-test
# ════════════════════════════════════════════════════════════

if __name__ == '__main__':
    from utils.config import build_config
    from loss import DisparityLoss, DisparityLossWrapper

    print("=" * 55)
    print("ResDiSLoss — Self Test")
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

    B, H, W, Hf, Wf = 2, 256, 512, 64, 128

    disp_loss_fn = DisparityLoss(lambda_single=0.1)
    disp_wrapper = DisparityLossWrapper(disp_loss_fn)
    resdis_loss = ResDiSLoss(disp_wrapper, w_base=1.0, w_diff=1.0, w_final=0.5)

    def _make_batch():
        return {
            "disp_filtered":       torch.rand(B, H, W) * 30,
            "valid_filtered":      torch.ones(B, H, W, dtype=torch.bool),
            "disp_single":         torch.rand(B, H, W) * 30,
            "valid_single":        torch.ones(B, H, W, dtype=torch.bool),
        }

    # ── Test 1: baseline mode — flat dict ────────────────
    print("\n--- Test 1: baseline mode — flat dict ---")
    out_b = {"mode": "baseline", "d0": torch.rand(B, H, W) * 30}
    r1 = resdis_loss(out_b, _make_batch())
    check(torch.isfinite(r1["total_loss"]).item(), "total_loss finite")
    check(r1["mode"] == "baseline", "mode = baseline")
    check(r1["loss_base"] is not None, "loss_base present")
    check(r1["loss_diff"] is None, "loss_diff is None")
    check(r1["loss_final"] is None, "loss_final is None")
    # Flat prefixed keys
    check("base_epe_filtered" in r1, "base_epe_filtered present")
    check("base_bad1_filtered" in r1, "base_bad1_filtered present")
    check(isinstance(r1["base_epe_filtered"], float), "base_epe_filtered is float")
    check("final_epe_filtered" not in r1, "no final_epe_filtered in baseline")
    check(r1["w_base"] == 1.0 and r1["w_diff"] == 0.0 and r1["w_final"] == 0.0,
          "weights correct")

    # ── Test 2: diffusion_frozen mode ─────────────────────
    print("\n--- Test 2: diffusion_frozen mode — flat dict ---")
    out_df = {
        "mode": "diffusion_frozen", "d0": torch.rand(B, H, W) * 30,
        "d_final": torch.rand(B, H, W) * 30,
        "loss_diff": torch.tensor(1.234),
    }
    r2 = resdis_loss(out_df, _make_batch())
    check(torch.isfinite(r2["total_loss"]).item(), "total_loss finite")
    check(r2["loss_base"] is None, "loss_base is None")
    check(r2["loss_diff"] is not None, "loss_diff present")
    check(r2["loss_final"] is not None, "loss_final present")
    check("base_epe_filtered" in r2, "base_epe_filtered (log-only) present")
    check("teacher_forced_final_epe_filtered" in r2,
          "teacher_forced_final_epe_filtered present")
    check("final_epe_filtered" not in r2, "no leaked final_epe_filtered")
    check(r2["w_base"] == 0.0, "w_base = 0.0")

    # ── Test 3: joint mode — flat dict ────────────────────
    print("\n--- Test 3: joint mode — flat dict ---")
    out_j = {
        "mode": "joint", "d0": torch.rand(B, H, W) * 30,
        "d_final": torch.rand(B, H, W) * 30,
        "loss_diff": torch.tensor(0.567),
    }
    r3 = resdis_loss(out_j, _make_batch())
    check(torch.isfinite(r3["total_loss"]).item(), "total_loss finite")
    check(r3["loss_base"] is not None, "loss_base present")
    check(r3["loss_diff"] is not None, "loss_diff present")
    check(r3["loss_final"] is not None, "loss_final present")
    check("base_epe_filtered" in r3, "base_epe_filtered present")
    check("teacher_forced_final_epe_filtered" in r3,
          "teacher_forced_final_epe_filtered present")
    check("base_bad1_filtered" in r3, "base_bad1_filtered present")
    check("teacher_forced_final_bad1_filtered" in r3,
          "teacher_forced_final_bad1_filtered present")
    # Weighted losses
    check("weighted_loss_base" in r3, "weighted_loss_base present")
    check("weighted_loss_diff" in r3, "weighted_loss_diff present")
    check("weighted_loss_final" in r3, "weighted_loss_final present")

    # ── Test 4: total_loss = weighted sum ─────────────────
    print("\n--- Test 4: total_loss = weighted sum ---")
    expected4 = (r3["weighted_loss_base"].item() +
                 r3["weighted_loss_diff"].item() +
                 r3["weighted_loss_final"].item())
    diff4 = abs(r3["total_loss"].item() - expected4)
    check(diff4 < 1e-6, f"total = sum(weighted) (diff={diff4:.2e})")

    # ── Test 5: diffusion metrics ─────────────────────────
    print("\n--- Test 5: diffusion metrics from refiner ---")
    out_dm = {
        "mode": "diffusion_frozen", "d0": torch.rand(B, H, W) * 30,
        "d_final": torch.rand(B, H, W) * 30,
        "loss_diff": torch.tensor(0.789),
        "refiner": {
            "loss_diff": torch.tensor(0.789),
            "clip_ratio": 0.32,
            "abs_residual_mean": 2.5,
            "timesteps": torch.tensor([5, 10, 15], dtype=torch.long),
        },
    }
    r5 = resdis_loss(out_dm, _make_batch())
    check(abs(r5["diff_loss"] - 0.789) < 1e-6, f"diff_loss = 0.789")
    check(abs(r5["diff_clip_ratio"] - 0.32) < 1e-6, "diff_clip_ratio = 0.32")
    check(abs(r5["diff_abs_residual_mean"] - 2.5) < 1e-6,
          "diff_abs_residual_mean = 2.5")
    check(r5["timestep_min"] == 5, "timestep_min = 5")
    check(r5["timestep_max"] == 15, "timestep_max = 15")
    check(abs(r5["timestep_mean"] - 10.0) < 1e-6, "timestep_mean = 10")

    # ── Test 6: backward ──────────────────────────────────
    print("\n--- Test 6: backward ---")
    d0_g = torch.rand(B, H, W).mul_(30).requires_grad_(True)
    d_final_g = torch.rand(B, H, W).mul_(30).requires_grad_(True)
    out_jg = {
        "mode": "joint", "d0": d0_g, "d_final": d_final_g,
        "loss_diff": torch.tensor(0.5),
    }
    r6 = resdis_loss(out_jg, _make_batch())
    r6["total_loss"].backward()
    check(d0_g.grad is not None, "d0 has grad in joint")
    check(d_final_g.grad is not None, "d_final has grad in joint")

    # ── Test 7: missing key error ─────────────────────────
    print("\n--- Test 7: missing key -> error ---")
    try:
        resdis_loss({"mode": "baseline"}, _make_batch())
        check(False, "should raise KeyError")
    except KeyError as e:
        check("d0" in str(e), "clear KeyError")

    # ── Test 8: unsupported mode error ────────────────────
    print("\n--- Test 8: unsupported mode -> error ---")
    try:
        resdis_loss({"mode": "unknown"}, _make_batch())
        check(False, "should raise ValueError")
    except ValueError as e:
        check("unknown" in str(e), "clear ValueError")

    # ── Test 9: flatten_loss_dict ─────────────────────────
    print("\n--- Test 9: flatten_loss_dict ---")
    flat = flatten_loss_dict(r3)
    check(isinstance(flat, dict), "returns dict")
    check("total_loss" in flat, "total_loss present")
    check("base_epe_filtered" in flat, "base_epe_filtered present")
    check("teacher_forced_final_epe_filtered" in flat,
          "teacher_forced_final_epe_filtered present")
    # All values should be plain types
    for k, v in flat.items():
        check(isinstance(v, (int, float, str, bool)),
              f"{k}: plain type (got {type(v).__name__})")
    # None values should be omitted (use baseline result for this check)
    flat1 = flatten_loss_dict(r1)
    check("loss_diff" not in flat1, "None values omitted (loss_diff in baseline)")
    check("weighted_loss_diff" not in flat1,
          "None values omitted (weighted_loss_diff in baseline)")

    # ── Test 10: config-driven build ──────────────────────
    print("\n--- Test 10: config-driven build ---")
    cfg_path = os.path.join(_project_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)
    resdis_cfg = build_resdis_loss(cfg)
    check(isinstance(resdis_cfg, ResDiSLoss),
          f"returns ResDiSLoss (got {type(resdis_cfg).__name__})")
    r10 = resdis_cfg(out_j, _make_batch())
    check(torch.isfinite(r10["total_loss"]).item(),
          "config-built: total_loss finite")
    check("base_epe_filtered" in r10, "config-built: prefix keys present")

    # ── Summary ───────────────────────────────────────────
    total = passed + failed
    print(f"\n{'=' * 55}")
    print(f"Results: {passed}/{total} passed")
    if failed:
        print(f"         {failed} FAILED")
    else:
        print("ResDiSLoss: All tests passed.")
    print("=" * 55)
