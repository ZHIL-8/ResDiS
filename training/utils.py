"""Training utilities reused by train_resdis.py and other scripts.

    from training.utils import (
        set_random_seed,
        move_batch_to_device,
        get_device,
        tensor_to_float,
        flatten_metrics_dict,
        check_finite_loss,
        compute_grad_norm,
        clip_gradients,
    )
"""

import random
import numpy as np
import torch
import torch.nn as nn


# ════════════════════════════════════════════════════════════
# Seed
# ════════════════════════════════════════════════════════════

def set_random_seed(seed):
    """Set random seed for reproducibility across all libs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


# ════════════════════════════════════════════════════════════
# Device
# ════════════════════════════════════════════════════════════

def get_device():
    """Return torch.device: cuda if available, else cpu."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def move_batch_to_device(batch, device):
    """Move all tensors in a batch dict to the given device.

    Args:
        batch:  dict (possibly nested).
        device: torch.device.

    Returns:
        dict with tensors on device, non-tensors unchanged.
    """
    out = {}
    for key, val in batch.items():
        if isinstance(val, torch.Tensor):
            out[key] = val.to(device, non_blocking=True)
        elif isinstance(val, dict):
            out[key] = move_batch_to_device(val, device)
        elif isinstance(val, list):
            out[key] = [
                v.to(device, non_blocking=True)
                if isinstance(v, torch.Tensor) else v
                for v in val
            ]
        else:
            out[key] = val
    return out


# ════════════════════════════════════════════════════════════
# Tensor → float
# ════════════════════════════════════════════════════════════

def tensor_to_float(value):
    """Safely convert a scalar tensor or number to a Python float.

    Returns float(value) for non-tensors.
    Returns value (unchanged) for non-numeric types (str, etc.).
    """
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().item()
    if isinstance(value, (int, float, np.floating, np.integer)):
        return float(value)
    if isinstance(value, np.ndarray) and value.size == 1:
        return float(value)
    return value


# ════════════════════════════════════════════════════════════
# Metrics flattening
# ════════════════════════════════════════════════════════════

def flatten_metrics_dict(metrics, prefix=""):
    """Recursively flatten a (possibly nested) metrics dict.

    Nested dicts are flattened with underscore-separated keys.
    All tensor values are converted to Python floats.

    Args:
        metrics:  dict of {str: tensor|float|dict|...}.
        prefix:   internal recursion prefix.

    Returns:
        flat dict of {str: float|int|str}.
    """
    flat = {}
    for key, val in metrics.items():
        full_key = f"{prefix}_{key}" if prefix else key
        if val is None:
            continue
        if isinstance(val, dict):
            flat.update(flatten_metrics_dict(val, prefix=full_key))
        else:
            flat[full_key] = tensor_to_float(val)
    return flat


def reduce_loss_dict(loss_dict):
    """Average loss values across ranks (no-op for single-GPU).

    Placeholder for future DDP support.  Currently returns input unchanged.
    """
    return loss_dict


# ════════════════════════════════════════════════════════════
# Gradient utilities
# ════════════════════════════════════════════════════════════

def check_finite_loss(loss, context=""):
    """Check that loss is finite.  Raises RuntimeError if NaN/Inf.

    Args:
        loss:     scalar tensor.
        context:  optional string for error message (e.g. "step 320").

    Raises:
        RuntimeError if loss is not finite.
    """
    if not torch.isfinite(loss):
        ctx = f" [{context}]" if context else ""
        raise RuntimeError(
            f"Loss is not finite{ctx}: {loss.item()}.  "
            f"Check input data, LR, and model outputs."
        )


def compute_grad_norm(model):
    """Compute total gradient L2 norm across all trainable parameters.

    Returns 0.0 if no parameters have grad.
    """
    total_norm = 0.0
    has_grad = False
    for p in model.parameters():
        if p.grad is not None:
            total_norm += p.grad.data.norm(2).item() ** 2
            has_grad = True
    return total_norm ** 0.5 if has_grad else 0.0


def clip_gradients(model, max_norm):
    """Clip gradients of all trainable parameters to max_norm.

    Thin wrapper around nn.utils.clip_grad_norm_.
    Returns the total norm before clipping (for logging).
    """
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return 0.0
    return nn.utils.clip_grad_norm_(params, max_norm).item()


# ════════════════════════════════════════════════════════════
# Self-test
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    import os

    print("=" * 55)
    print("Training Utilities — Self Test")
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

    # ── Test 1: set_random_seed ──────────────────────────
    print("\n--- Test 1: set_random_seed ---")
    set_random_seed(42)
    a = torch.randn(3).tolist()
    set_random_seed(42)
    b = torch.randn(3).tolist()
    check(a == b, f"seed reproduces (first 3: {a})")

    # ── Test 2: get_device ───────────────────────────────
    print("\n--- Test 2: get_device ---")
    dev = get_device()
    check(isinstance(dev, torch.device), f"device = {dev}")

    # ── Test 3: move_batch_to_device ─────────────────────
    print("\n--- Test 3: move_batch_to_device ---")
    batch = {
        "left_rgb":     torch.rand(2, 3, 256, 512),
        "right_nir":    torch.rand(2, 1, 256, 512),
        "disp_filtered": torch.rand(2, 256, 512),
        "valid_filtered": torch.ones(2, 256, 512, dtype=torch.bool),
        "sample_id":    ["test_0", "test_1"],
    }
    moved = move_batch_to_device(batch, torch.device("cpu"))
    check(moved["left_rgb"].device.type == "cpu", "left_rgb on cpu")
    check(moved["valid_filtered"].device.type == "cpu", "mask on cpu")
    check(moved["sample_id"] == ["test_0", "test_1"],
          "non-tensor unchanged")

    # Nested dict
    nested = {"outer": {"inner_tensor": torch.rand(3)}, "str": "hello"}
    moved_n = move_batch_to_device(nested, torch.device("cpu"))
    check(moved_n["outer"]["inner_tensor"].device.type == "cpu",
          "nested tensor moved")
    check(moved_n["str"] == "hello", "nested non-tensor unchanged")

    # ── Test 4: tensor_to_float ──────────────────────────
    print("\n--- Test 4: tensor_to_float ---")
    t = torch.tensor(3.14)
    check(abs(tensor_to_float(t) - 3.14) < 1e-5, "tensor->float")
    check(tensor_to_float(5) == 5.0, "int->float")
    check(tensor_to_float("abc") == "abc", "str unchanged")
    check(tensor_to_float(None) is None, "None unchanged")

    # ── Test 5: flatten_metrics_dict ─────────────────────
    print("\n--- Test 5: flatten_metrics_dict ---")
    metrics = {
        "base_epe": torch.tensor(1.5),
        "loss_diff": torch.tensor(0.034),
        "nested": {"a": torch.tensor(1.0), "b": 2.0},
    }
    flat = flatten_metrics_dict(metrics)
    check(flat["base_epe"] == 1.5, "base_epe = 1.5")
    check(abs(flat["loss_diff"] - 0.034) < 1e-5, "loss_diff ~= 0.034")
    check(flat["nested_a"] == 1.0, "nested_a = 1.0")
    check(flat["nested_b"] == 2.0, "nested_b = 2.0")

    # None values omitted
    metrics_none = {"a": torch.tensor(1.0), "b": None}
    flat_none = flatten_metrics_dict(metrics_none)
    check("b" not in flat_none, "None omitted")
    check("a" in flat_none, "valid key present")

    # ── Test 6: check_finite_loss ────────────────────────
    print("\n--- Test 6: check_finite_loss ---")
    check_finite_loss(torch.tensor(1.0))
    check(True, "finite loss: no crash")

    try:
        check_finite_loss(torch.tensor(float("nan")))
        check(False, "should raise on NaN")
    except RuntimeError as e:
        check("not finite" in str(e).lower() or "nan" in str(e).lower(),
              f"NaN detected: {str(e)[:60]}")

    try:
        check_finite_loss(torch.tensor(float("inf")))
        check(False, "should raise on Inf")
    except RuntimeError as e:
        check(True, "Inf detected")

    # ── Test 7: compute_grad_norm ────────────────────────
    print("\n--- Test 7: compute_grad_norm ---")
    tiny = nn.Linear(4, 2)
    x = torch.randn(2, 4)
    y = tiny(x).sum()
    y.backward()
    gn = compute_grad_norm(tiny)
    check(gn > 0, f"grad norm > 0 (got {gn:.4f})")
    check(isinstance(gn, float), "returns float")

    # Zero grad case
    tiny.zero_grad()
    gn0 = compute_grad_norm(tiny)
    check(gn0 == 0.0, f"zero grad -> 0.0 (got {gn0})")

    # ── Test 8: clip_gradients ───────────────────────────
    print("\n--- Test 8: clip_gradients ---")
    tiny2 = nn.Linear(4, 2)
    x2 = torch.randn(2, 4)
    y2 = tiny2(x2).sum()
    y2.backward()
    pre_norm = compute_grad_norm(tiny2)
    clipped_norm = clip_gradients(tiny2, max_norm=0.1)
    post_norm = compute_grad_norm(tiny2)
    check(post_norm <= 0.1 + 1e-6,
          f"clipped norm <= max_norm ({post_norm:.6f})")
    check(clipped_norm >= pre_norm,
          f"returns pre-clip norm ({clipped_norm:.4f} >= {pre_norm:.4f})")

    # ── Test 9: reduce_loss_dict (no-op) ─────────────────
    print("\n--- Test 9: reduce_loss_dict ---")
    d = {"a": 1, "b": 2}
    check(reduce_loss_dict(d) == d, "identity for single-GPU")

    # ── Summary ──────────────────────────────────────────
    total = passed + failed
    print(f"\n{'=' * 55}")
    print(f"Results: {passed}/{total} passed")
    if failed:
        print(f"         {failed} FAILED")
    else:
        print("Training utilities: All tests passed.")
    print("=" * 55)
