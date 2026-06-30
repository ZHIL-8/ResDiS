"""Single-epoch validation function for ResDiS.

    from training.val_epoch import validate_one_epoch

    metrics = validate_one_epoch(model, val_loader, loss_fn, device, cfg)
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from collections import defaultdict

import torch
from tqdm import tqdm

from training.utils import (
    move_batch_to_device,
    flatten_metrics_dict,
    tensor_to_float,
)


_INFER_DISP_METRIC_MAP = [
    ("loss_filtered", "loss_filtered"),
    ("loss_single", "loss_single"),
    ("epe_filtered", "epe_filtered"),
    ("epe_single", "epe_single"),
    ("bad1_filtered", "bad1_filtered"),
    ("bad2_filtered", "bad2_filtered"),
    ("bad3_filtered", "bad3_filtered"),
    ("bad1_single", "bad1_single"),
    ("bad2_single", "bad2_single"),
    ("bad3_single", "bad3_single"),
    ("valid_filtered_ratio", "valid_filtered_ratio"),
    ("valid_single_ratio", "valid_single_ratio"),
]


def validate_one_epoch(model, val_loader, loss_fn, device, cfg,
                       max_batches=None):
    """Run one validation epoch (no grad, no optimizer step).

    Args:
        model:        ResidualDiffusionStereo (eval mode).
        val_loader:   DataLoader.
        loss_fn:      ResDiSLoss.
        device:       torch.device.
        cfg:          ConfigDict.
        max_batches:  optional int cap on number of batches.

    Returns:
        dict of averaged validation metrics (flat, all values float).
    """
    model.eval()
    metrics_sums = defaultdict(float)
    n_batches = 0

    pbar = tqdm(val_loader, desc="Validate       ", unit="batch", leave=False)
    with torch.no_grad():
        for step, batch in enumerate(pbar):
            if max_batches is not None and step >= max_batches:
                break

            batch = move_batch_to_device(batch, device)
            outputs = model(batch)
            loss_out = loss_fn(outputs, batch)
            stage = outputs.get("mode", cfg.train.get("stage", "baseline"))

            if stage in ("diffusion_frozen", "joint"):
                infer_outputs = model(batch, mode="infer")
                infer_disp = infer_outputs["d_final"]
                infer_out = loss_fn.disparity_loss(infer_disp, batch)
                _inject_infer_metrics(loss_out, infer_out, infer_outputs)

            flat = flatten_metrics_dict(loss_out)
            for k, v in flat.items():
                if isinstance(v, (int, float)):
                    metrics_sums[k] += v

            n_batches += 1
            pbar.set_postfix(loss=f"{loss_out['total_loss'].item():.4f}")

    if n_batches == 0:
        return {"val_batches": 0}

    avg = {k: tensor_to_float(v) / n_batches
           for k, v in metrics_sums.items()}
    avg["val_batches"] = n_batches
    return avg


def _inject_infer_metrics(loss_out, infer_out, infer_outputs):
    """Attach real no-GT inference metrics to a validation loss dict."""
    for src_key, dst_key in _INFER_DISP_METRIC_MAP:
        if src_key in infer_out:
            loss_out[f"infer_final_{dst_key}"] = tensor_to_float(
                infer_out[src_key]
            )
    loss_out["infer_available"] = bool(
        infer_outputs.get("infer_available", False)
    )
    loss_out["used_gt_in_infer"] = bool(
        infer_outputs.get("used_gt_in_infer", True)
    )
    loss_out["sampling_steps"] = int(infer_outputs.get("sampling_steps", 0))
    loss_out["sampling_mode"] = infer_outputs.get("sampling_mode", "unknown")
