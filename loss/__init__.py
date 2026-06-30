"""Disparity dual-supervision loss  (Smooth L1 over filtered + single).

    # Direct use (existing):
    loss_fn = DisparityLoss(lambda_single=0.1)
    outputs = loss_fn(disp_pred, disp_filtered, valid_filtered,
                      disp_single,   valid_single)

    # Config-driven:
    from loss import build_disparity_loss
    loss_fn = build_disparity_loss(cfg)

    # Unified wrapper (for ResDiS / training scripts):
    from loss import DisparityLossWrapper
    wrapper = DisparityLossWrapper(loss_fn)
    out = wrapper(pred_disp, batch)
    # out["loss"], out["epe_filtered"], out["bad1_filtered"], ...

    # ResDiS loss:
    from loss.resdis_loss import ResDiSLoss, build_resdis_loss, flatten_loss_dict
"""

import torch
import torch.nn as nn
from dataclasses import dataclass

from utils.stereo_geometry import build_stereo_valid_mask, stereo_mask_stats


@dataclass
class DisparityLossOutput:
    total_loss:      torch.Tensor
    loss_filtered:   torch.Tensor
    loss_single:     torch.Tensor
    epe_filtered:    float
    epe_single:      float
    valid_ratio_f:   float
    valid_ratio_s:   float


class DisparityLoss(nn.Module):
    """Smooth-L1 disparity loss with dual supervision.

    L = L_filtered + lambda_single * L_single

    Each term is masked and normalised by its own valid-pixel count.
    """
    def __init__(self, lambda_single=0.1, beta=1.0):
        super().__init__()
        self.lambda_single = lambda_single
        self.loss_fn = nn.SmoothL1Loss(beta=beta, reduction='none')

    def forward(self, disp_pred, disp_filtered, valid_filtered,
                disp_single, valid_single):
        """
        Args:
            disp_pred:       [B, H, W]  float32
            disp_filtered:   [B, H, W]  float32
            valid_filtered:  [B, H, W]  bool
            disp_single:     [B, H, W]  float32
            valid_single:    [B, H, W]  bool

        Returns:
            DisparityLossOutput
        """
        B = disp_pred.shape[0]

        # ---- Filtered loss ----
        loss_f, epe_f, ratio_f = self._masked_loss(
            disp_pred, disp_filtered, valid_filtered, tag='filtered'
        )

        # ---- Single loss ----
        loss_s, epe_s, ratio_s = self._masked_loss(
            disp_pred, disp_single, valid_single, tag='single'
        )

        # ---- Combine ----
        if loss_f is None and loss_s is None:
            total_loss = torch.tensor(0.0, device=disp_pred.device)
        elif loss_s is None:
            total_loss = loss_f
        elif loss_f is None:
            total_loss = self.lambda_single * loss_s
        else:
            total_loss = loss_f + self.lambda_single * loss_s

        return DisparityLossOutput(
            total_loss    = total_loss,
            loss_filtered = loss_f if loss_f is not None else torch.tensor(0.0, device=disp_pred.device),
            loss_single   = loss_s if loss_s is not None else torch.tensor(0.0, device=disp_pred.device),
            epe_filtered  = epe_f,
            epe_single    = epe_s,
            valid_ratio_f = ratio_f,
            valid_ratio_s = ratio_s,
        )

    def _masked_loss(self, pred, target, mask, tag=''):
        """Smooth L1 over valid mask, normalised by pixel count."""
        if not mask.any():
            print(f"[WARNING] DisparityLoss: 0 valid pixels for '{tag}' "
                  f"in this batch — returning None")
            return None, 0.0, 0.0

        n_valid = mask.sum().float()
        total   = mask.numel()

        raw = self.loss_fn(pred, target)            # [B, H, W]
        masked = raw[mask]                           # [N]
        loss = masked.mean()                         # scalar

        with torch.no_grad():
            abs_err = (pred - target).abs()
            epe = abs_err[mask].mean().item()

        ratio = n_valid.item() / total

        return loss, epe, ratio


# ═══════════════════════════════════════════════════════════════════════
# Config-driven builder
# ═══════════════════════════════════════════════════════════════════════

def build_disparity_loss(cfg):
    """Build a DisparityLoss from a unified config.

    Reads cfg.loss:
        type              — "smooth_l1" (only option currently).
        lambda_single     — weight for single-scan anchor loss.
        smooth_l1_beta    — beta parameter for SmoothL1.
        min_valid_filtered — (informational, used by caller).
        min_valid_single   — (informational, used by caller).

    Args:
        cfg:  ConfigDict.

    Returns:
        DisparityLoss (nn.Module).
    """
    loss_cfg = cfg.loss
    loss_type = loss_cfg.get("type", "smooth_l1")

    if loss_type != "smooth_l1":
        raise ValueError(
            f"Unknown loss.type: '{loss_type}'. Supported: 'smooth_l1'."
        )

    lambda_single = loss_cfg.get("lambda_single", 0.1)
    beta = loss_cfg.get("smooth_l1_beta", 1.0)

    print(f"[build_loss] DisparityLoss")
    print(f"  type={loss_type}, lambda_single={lambda_single}, beta={beta}")

    return DisparityLoss(lambda_single=lambda_single, beta=beta)


# ═══════════════════════════════════════════════════════════════════════
# Bad-K metrics helper
# ═══════════════════════════════════════════════════════════════════════

def _compute_bad_k(abs_error, mask, thresholds=(1, 2, 3)):
    """Compute bad-K percentages over a boolean mask.

    Args:
        abs_error:   [B, H, W] or [N]  float32, absolute disparity error.
        mask:        [B, H, W]  bool, valid pixels.
        thresholds:  tuple of pixel thresholds.

    Returns:
        dict:  {"bad1": float, "bad2": float, "bad3": float}
               Each is percentage of valid pixels with |error| > K.
               Returns 0.0 for each if mask is empty.
    """
    if not mask.any():
        return {f"bad{t}": 0.0 for t in thresholds}

    valid_abs = abs_error[mask]
    n_valid = valid_abs.numel()
    return {
        f"bad{t}": (valid_abs > t).sum().item() / n_valid * 100.0
        for t in thresholds
    }


# ═══════════════════════════════════════════════════════════════════════
# DisparityLossWrapper
# ═══════════════════════════════════════════════════════════════════════

class DisparityLossWrapper(nn.Module):
    """Batch-dict interface wrapper around DisparityLoss.

    Wraps the existing DisparityLoss (positional-arg API) so it can be
    called with a unified (pred_disp, batch) signature.  Also computes
    bad-K error metrics for logging.

    Args:
        loss_fn:   a DisparityLoss instance.
        compute_bad_k:  if True, compute bad-1/2/3 percentages
                        (default True; set False for speed during
                        training when only loss is needed).

    Input:
        pred_disp:  [B, H, W]  float32, predicted disparity.
        batch:      dict with keys:
                    disp_filtered / disp_filtered_rect,
                    valid_filtered / valid_filtered_mask,
                    disp_single / disp_single_rect,
                    valid_single / valid_single_mask.

    Output dict:
        {
            "loss":                scalar tensor,
            "loss_filtered":       scalar tensor,
            "loss_single":         scalar tensor,
            "epe_filtered":        float (px),
            "epe_single":          float (px),
            "bad1_filtered":       float (%),
            "bad2_filtered":       float (%),
            "bad3_filtered":       float (%),
            "bad1_single":         float (%),
            "bad2_single":         float (%),
            "bad3_single":         float (%),
            "valid_filtered_ratio": float,
            "valid_single_ratio":  float,
        }
    """

    def __init__(self, loss_fn, compute_bad_k=True, max_disp=None,
                 min_disp=0.0, filter_right_oob=True):
        super().__init__()
        self.loss_fn = loss_fn
        self.compute_bad_k = compute_bad_k
        self.max_disp = max_disp
        self.min_disp = min_disp
        self.filter_right_oob = filter_right_oob

    def forward(self, pred_disp, batch):
        assert pred_disp.dim() == 3, (
            f"pred_disp must be 3-D [B,H,W], got {pred_disp.dim()}-D"
        )

        # Resolve GT keys (support both naming conventions)
        disp_f = batch.get("disp_filtered",
                           batch.get("disp_filtered_rect"))
        valid_f = batch.get("valid_filtered",
                            batch.get("valid_filtered_mask"))
        disp_s = batch.get("disp_single",
                           batch.get("disp_single_rect"))
        valid_s = batch.get("valid_single",
                             batch.get("valid_single_mask"))

        if self.filter_right_oob:
            width = pred_disp.shape[-1]
            valid_f_before = valid_f
            valid_s_before = valid_s
            valid_f = build_stereo_valid_mask(
                disp_f, valid_f, max_disp=self.max_disp, width=width,
                scale=1.0, min_disp=self.min_disp,
            )
            valid_s = build_stereo_valid_mask(
                disp_s, valid_s, max_disp=self.max_disp, width=width,
                scale=1.0, min_disp=self.min_disp,
            )
            stats_f = stereo_mask_stats(valid_f_before, valid_f)
            stats_s = stereo_mask_stats(valid_s_before, valid_s)
        else:
            stats_f = stereo_mask_stats(valid_f, valid_f)
            stats_s = stereo_mask_stats(valid_s, valid_s)

        # ── Core loss ──────────────────────────────────────
        loss_out = self.loss_fn(pred_disp, disp_f, valid_f,
                                disp_s, valid_s)

        # ── Assemble output ────────────────────────────────
        result = {
            "loss":               loss_out.total_loss,
            "loss_filtered":      loss_out.loss_filtered,
            "loss_single":        loss_out.loss_single,
            "epe_filtered":       loss_out.epe_filtered,
            "epe_single":         loss_out.epe_single,
            "valid_filtered_ratio": loss_out.valid_ratio_f,
            "valid_single_ratio":  loss_out.valid_ratio_s,
            "valid_filtered_ratio_before_right_bound_filter": stats_f["valid_ratio_before"],
            "valid_filtered_ratio_after_right_bound_filter": stats_f["valid_ratio_after"],
            "valid_filtered_removed_by_right_bound": stats_f["removed"],
            "valid_single_ratio_before_right_bound_filter": stats_s["valid_ratio_before"],
            "valid_single_ratio_after_right_bound_filter": stats_s["valid_ratio_after"],
            "valid_single_removed_by_right_bound": stats_s["removed"],
        }

        # ── Bad-K metrics (detached, logging only) ─────────
        if self.compute_bad_k:
            with torch.no_grad():
                abs_f = (pred_disp - disp_f).abs()
                abs_s = (pred_disp - disp_s).abs()

                bad_f = _compute_bad_k(abs_f, valid_f)
                bad_s = _compute_bad_k(abs_s, valid_s)

            result.update({
                "bad1_filtered": bad_f["bad1"],
                "bad2_filtered": bad_f["bad2"],
                "bad3_filtered": bad_f["bad3"],
                "bad1_single":   bad_s["bad1"],
                "bad2_single":   bad_s["bad2"],
                "bad3_single":   bad_s["bad3"],
            })

        # ── Validation ─────────────────────────────────────
        for key in ("loss", "loss_filtered", "loss_single"):
            assert torch.isfinite(result[key]), (
                f"DisparityLossWrapper: '{key}' is not finite"
            )

        return result


# ═══════════════════════════════════════════════════════════════════════
# Self-test
# ═══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import sys
    import os

    _proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _proj_root not in sys.path:
        sys.path.insert(0, _proj_root)

    from utils.config import build_config

    print("=" * 55)
    print("build_disparity_loss — Self Test")
    print("=" * 55)

    # 1. Build from config
    cfg_path = os.path.join(_proj_root, "config", "baseline_hourglass.yaml")
    cfg = build_config(cfg_path)

    print("\n[1] Building loss from config ...")
    loss_fn = build_disparity_loss(cfg)

    # 2. Dummy forward
    print("\n[2] Dummy forward ...")
    B, H, W = 2, 256, 512
    disp_pred = torch.randn(B, H, W, requires_grad=True).abs() * 20
    disp_f = torch.randn(B, H, W).abs() * 20
    valid_f = torch.ones(B, H, W, dtype=torch.bool)
    disp_s = torch.randn(B, H, W).abs() * 20
    valid_s = torch.ones(B, H, W, dtype=torch.bool)

    out = loss_fn(disp_pred, disp_f, valid_f, disp_s, valid_s)

    print(f"  total_loss:      {out.total_loss.item():.6f}")
    print(f"  loss_filtered:   {out.loss_filtered.item():.6f}")
    print(f"  loss_single:     {out.loss_single.item():.6f}")
    print(f"  epe_filtered:    {out.epe_filtered:.4f} px")
    print(f"  epe_single:      {out.epe_single:.4f} px")
    print(f"  valid_ratio_f:   {out.valid_ratio_f:.4f}")
    print(f"  valid_ratio_s:   {out.valid_ratio_s:.4f}")

    # 3. Finite + backward
    print("\n[3] Finite + backward ...")
    assert torch.isfinite(out.total_loss).item(), "total_loss not finite"
    out.total_loss.backward()
    print("  total_loss finite: True")
    print("  backward: OK")

    # 4. Empty single mask (edge case)
    print("\n[4] Edge case: empty single mask ...")
    out2 = loss_fn(disp_pred, disp_f, valid_f,
                   disp_s, torch.zeros(B, H, W, dtype=torch.bool))
    print(f"  total_loss: {out2.total_loss.item():.6f}  "
          f"(should = loss_filtered)")
    print(f"  loss_single: {out2.loss_single.item():.6f}  (should = 0)")

    print(f"\n{'=' * 55}")
    print("DisparityLoss: Self test passed.")
    print("=" * 55)

    # ══════════════════════════════════════════════════════
    # DisparityLossWrapper tests
    # ══════════════════════════════════════════════════════

    print(f"\n{'=' * 55}")
    print("DisparityLossWrapper — Self Test")
    print("=" * 55)

    w_passed = 0
    w_failed = 0

    def w_check(cond, msg):
        global w_passed, w_failed
        if cond:
            w_passed += 1
            print(f"  [PASS] {msg}")
        else:
            w_failed += 1
            print(f"  [FAIL] {msg}")

    B, H, W = 2, 256, 512
    wrapper = DisparityLossWrapper(loss_fn)

    def _make_wbatch():
        return {
            "disp_filtered":       torch.rand(B, H, W) * 30,
            "valid_filtered":      torch.ones(B, H, W, dtype=torch.bool),
            "disp_single":         torch.rand(B, H, W) * 30,
            "valid_single":        torch.ones(B, H, W, dtype=torch.bool),
        }

    # ── Test 1: basic forward, all fields present ────────
    print("\n--- Test 1: basic forward, all fields ---")
    pred = torch.randn(B, H, W, requires_grad=True).abs() * 20
    out_w = wrapper(pred, _make_wbatch())

    required_keys = [
        "loss", "loss_filtered", "loss_single",
        "epe_filtered", "epe_single",
        "bad1_filtered", "bad2_filtered", "bad3_filtered",
        "bad1_single", "bad2_single", "bad3_single",
        "valid_filtered_ratio", "valid_single_ratio",
    ]
    for k in required_keys:
        w_check(k in out_w, f"key '{k}' present")

    # ── Test 2: loss finite ──────────────────────────────
    print("\n--- Test 2: loss finite ---")
    w_check(torch.isfinite(out_w["loss"]).item(), "loss finite")
    w_check(torch.isfinite(out_w["loss_filtered"]).item(), "loss_filtered finite")
    w_check(torch.isfinite(out_w["loss_single"]).item(), "loss_single finite")

    # ── Test 3: EPE and bad-K are floats ─────────────────
    print("\n--- Test 3: EPE and bad-K are floats ---")
    w_check(isinstance(out_w["epe_filtered"], float), "epe_filtered is float")
    w_check(isinstance(out_w["epe_single"], float), "epe_single is float")
    for k in ["bad1_filtered", "bad2_filtered", "bad3_filtered",
              "bad1_single", "bad2_single", "bad3_single"]:
        w_check(isinstance(out_w[k], float),
                f"{k} is float (got {type(out_w[k]).__name__})")

    # ── Test 4: bad-K ∈ [0, 100] ─────────────────────────
    print("\n--- Test 4: bad-K values in [0, 100] ---")
    for k in ["bad1_filtered", "bad2_filtered", "bad3_filtered",
              "bad1_single", "bad2_single", "bad3_single"]:
        w_check(0.0 <= out_w[k] <= 100.0,
                f"{k}={out_w[k]:.1f} in [0, 100]")

    # ── Test 5: backward ──────────────────────────────────
    print("\n--- Test 5: backward ---")
    pred_g = torch.rand(B, H, W).mul_(20).requires_grad_(True)
    out_g = wrapper(pred_g, _make_wbatch())
    out_g["loss"].backward()
    w_check(pred_g.grad is not None, "pred has grad")
    w_check(torch.isfinite(pred_g.grad).all(), "grad finite")

    # ── Test 6: all-False valid mask -> no crash ──────────
    print("\n--- Test 6: all-False masks -> no crash ---")
    empty_batch = {
        "disp_filtered": torch.rand(B, H, W) * 30,
        "valid_filtered": torch.zeros(B, H, W, dtype=torch.bool),
        "disp_single": torch.rand(B, H, W) * 30,
        "valid_single": torch.zeros(B, H, W, dtype=torch.bool),
    }
    out_e = wrapper(pred, empty_batch)
    w_check(torch.isfinite(out_e["loss"]).item(), "loss finite on empty masks")
    w_check(out_e["loss"].item() == 0.0,
            f"loss=0 on empty masks (got {out_e['loss'].item():.6f})")
    for k in ["bad1_filtered", "bad2_filtered", "bad3_filtered"]:
        w_check(out_e[k] == 0.0,
                f"{k}=0 on empty mask (got {out_e[k]})")

    # ── Test 7: verbose key names work ────────────────────
    print("\n--- Test 7: verbose key names ---")
    verbose_batch = {
        "disp_filtered_rect": torch.rand(B, H, W) * 30,
        "valid_filtered_mask": torch.ones(B, H, W, dtype=torch.bool),
        "disp_single_rect": torch.rand(B, H, W) * 30,
        "valid_single_mask": torch.ones(B, H, W, dtype=torch.bool),
    }
    out_v = wrapper(pred, verbose_batch)
    w_check(torch.isfinite(out_v["loss"]).item(), "verbose keys: loss finite")
    w_check(out_v["loss"].item() > 0, "verbose keys: loss > 0")

    # ── Test 8: loss equals underlying DisparityLoss ──────
    print("\n--- Test 8: loss equals underlying DisparityLoss ---")
    pred8 = torch.randn(B, H, W, requires_grad=True).abs() * 20
    b8 = _make_wbatch()
    out_direct = loss_fn(pred8, b8["disp_filtered"], b8["valid_filtered"],
                         b8["disp_single"], b8["valid_single"])
    out_w8 = wrapper(pred8, b8)

    diff_loss = abs(out_w8["loss"].item() - out_direct.total_loss.item())
    w_check(diff_loss < 1e-6,
            f"wrapper loss == direct loss (diff={diff_loss:.2e})")
    diff_epe = abs(out_w8["epe_filtered"] - out_direct.epe_filtered)
    w_check(diff_epe < 1e-6,
            f"wrapper epe == direct epe (diff={diff_epe:.2e})")

    # ── Test 9: bad-1 ≥ bad-2 ≥ bad-3 ────────────────────
    print("\n--- Test 9: bad-1 >= bad-2 >= bad-3 ordering ---")
    w_check(out_w["bad1_filtered"] >= out_w["bad2_filtered"],
            "bad1_f >= bad2_f")
    w_check(out_w["bad2_filtered"] >= out_w["bad3_filtered"],
            "bad2_f >= bad3_f")

    # ── Test 10: compute_bad_k=False ──────────────────────
    print("\n--- Test 10: compute_bad_k=False ---")
    wrapper_nobad = DisparityLossWrapper(loss_fn, compute_bad_k=False)
    out_nb = wrapper_nobad(pred, _make_wbatch())
    w_check("bad1_filtered" not in out_nb, "bad-K keys absent when disabled")
    w_check(torch.isfinite(out_nb["loss"]).item(), "loss still finite")

    # ── Summary ──────────────────────────────────────────
    w_total = w_passed + w_failed
    print(f"\n{'=' * 55}")
    print(f"Results: {w_passed}/{w_total} passed")
    if w_failed:
        print(f"         {w_failed} FAILED")
    else:
        print("DisparityLossWrapper: All tests passed.")
    print("=" * 55)
    print("=" * 55)
