"""Shared inference and visualization helpers for ResDiS stage outputs.

Run the thin stage entrypoints instead of importing this file directly:

    python visual_test/visualize_baseline.py
    python visual_test/visualize_diffusion.py
    python visual_test/visualize_joint.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.build_dataloader import build_dataloaders
from model.build_model import build_residual_diffusion_stereo
from training.utils import move_batch_to_device
from utils.config import build_config


DEFAULT_SPLIT_FILE = "outputs/splits_cross_modal_v2/split.json"
SELECTED_SAMPLE_FILE = "selected_sample.json"


def build_arg_parser(stage: str, default_config: str, default_checkpoint: str):
    parser = argparse.ArgumentParser(
        description=f"Visualize {stage} checkpoint disparity inference."
    )
    parser.add_argument("--config", default=default_config)
    parser.add_argument("--checkpoint", default=default_checkpoint)
    parser.add_argument("--output-dir", default="visual_test/results")
    parser.add_argument("--split-file", default=DEFAULT_SPLIT_FILE)
    parser.add_argument("--sample-id", default=None)
    parser.add_argument("--max-candidates", type=int, default=120)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--disp-vmax", type=float, default=24.0)
    parser.add_argument("--err-vmax", type=float, default=3.0)
    return parser


def run_stage(stage: str, default_config: str, default_checkpoint: str):
    args = build_arg_parser(stage, default_config, default_checkpoint).parse_args()
    device = _resolve_device(args.device)
    cfg = _build_visual_config(args.config, args.split_file, stage)
    _, val_loader = build_dataloaders(cfg)
    if val_loader is None:
        raise RuntimeError("Validation loader is empty; cannot visualize.")

    model = _build_and_load_model(cfg, stage, args.checkpoint, device)
    out_root = PROJECT_ROOT / args.output_dir
    out_root.mkdir(parents=True, exist_ok=True)

    sample_id = args.sample_id or _read_selected_sample(out_root)
    if sample_id is None:
        sample_id, selection = select_visual_sample(
            model, val_loader, stage, device, args.max_candidates
        )
        _write_json(out_root / SELECTED_SAMPLE_FILE, selection)
        print(f"[select] sample_id={sample_id}")
    else:
        print(f"[select] using sample_id={sample_id}")

    batch = _find_sample_batch(val_loader, sample_id)
    if batch is None:
        raise RuntimeError(f"Sample id not found in validation split: {sample_id}")

    result = predict_one(model, batch, stage, device)
    metrics = compute_metrics(result["disp"], batch)
    stage_dir = out_root / stage / _safe_name(sample_id)
    stage_dir.mkdir(parents=True, exist_ok=True)
    save_visuals(stage_dir, stage, sample_id, batch, result, metrics,
                 disp_vmax=args.disp_vmax, err_vmax=args.err_vmax)

    metadata = {
        "stage": stage,
        "sample_id": sample_id,
        "config": args.config,
        "checkpoint": args.checkpoint,
        "metrics": metrics,
        "output_dir": str(stage_dir),
    }
    _write_json(stage_dir / "metadata.json", metadata)
    print(json.dumps(metadata, indent=2))


def _resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        print("[device] CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def _resolve_path(path: str) -> str:
    p = Path(path)
    if p.is_absolute():
        return str(p)
    return str(PROJECT_ROOT / p)


def _build_visual_config(config_path: str, split_file: str, stage: str):
    cfg = build_config(_resolve_path(config_path))
    cfg.dataset.split_file = _resolve_path(split_file)
    cfg.train.stage = "baseline" if stage == "baseline" else (
        "diffusion_frozen" if stage == "diffusion" else "joint"
    )
    cfg.residual_diffusion_stereo.stage = cfg.train.stage
    cfg.dataloader.train_batch_size = 1
    cfg.dataloader.val_batch_size = 1
    cfg.dataloader.num_workers = 0
    cfg.dataloader.pin_memory = False
    cfg.dataloader.persistent_workers = False
    cfg.dataloader.drop_last = False
    if stage in ("diffusion", "joint"):
        cfg.refiner.sampling_steps = int(cfg.refiner.get("sampling_steps", 50))
    return cfg


def _build_and_load_model(cfg, stage: str, checkpoint: str, device: torch.device):
    model = build_residual_diffusion_stereo(cfg)
    checkpoint_path = _resolve_path(checkpoint)
    _load_checkpoint(model, stage, checkpoint_path)
    model.to(device)
    model.eval()
    if stage == "baseline":
        model.set_stage("baseline")
    else:
        model.set_stage("infer")
    return model


def _load_checkpoint(model, stage: str, checkpoint_path: str):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt_type = ckpt.get("checkpoint_type", "unknown")
    print(f"[checkpoint] {stage}: {checkpoint_path}")
    print(f"[checkpoint] type={ckpt_type} epoch={ckpt.get('epoch')}")

    if stage == "baseline":
        state = ckpt.get("model_state_dict")
        if state is None:
            raise KeyError("Baseline checkpoint missing model_state_dict.")
        model.baseline.load_state_dict(state, strict=True)
        return

    if stage == "diffusion":
        if "baseline_model_state_dict" in ckpt:
            model.baseline.load_state_dict(
                ckpt["baseline_model_state_dict"], strict=True
            )
        elif "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
        else:
            raise KeyError("Diffusion checkpoint missing baseline weights.")

        if "refiner_state_dict" in ckpt:
            model.refiner.load_state_dict(ckpt["refiner_state_dict"], strict=True)
        elif "denoiser_state_dict" in ckpt:
            model.refiner.denoiser.load_state_dict(
                ckpt["denoiser_state_dict"], strict=True
            )
        else:
            raise KeyError("Diffusion checkpoint missing refiner weights.")
        return

    if stage == "joint":
        state = ckpt.get("model_state_dict")
        if state is None:
            raise KeyError("Joint checkpoint missing model_state_dict.")
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(f"[checkpoint] joint missing={len(missing)} unexpected={len(unexpected)}")
        return

    raise ValueError(f"Unsupported stage: {stage}")


def _read_selected_sample(out_root: Path) -> Optional[str]:
    path = out_root / SELECTED_SAMPLE_FILE
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("sample_id")


def select_visual_sample(model, val_loader, stage: str, device: torch.device,
                         max_candidates: int) -> Tuple[str, Dict]:
    best = None
    scanned = 0
    for batch in val_loader:
        scanned += 1
        result = predict_one(model, batch, stage, device)
        metrics = compute_metrics(result["disp"], batch)
        sample_id = batch["sample_id"][0]
        score = _visual_score(metrics)
        row = {"sample_id": sample_id, "score": score, "metrics": metrics}
        if best is None or score < best["score"]:
            best = row
        if scanned >= max_candidates:
            break
    if best is None:
        raise RuntimeError("No validation samples available for selection.")
    best["scanned_candidates"] = scanned
    best["selection_rule"] = (
        "minimize epe with bonuses for valid ratio, GT disparity range, and "
        "prediction range; penalize collapsed or sparse samples"
    )
    return best["sample_id"], best


def _visual_score(metrics: Dict[str, float]) -> float:
    epe = metrics["epe_filtered"]
    valid = metrics["valid_ratio"]
    gt_range = metrics["gt_p95"] - metrics["gt_p05"]
    pred_range = metrics["pred_p95"] - metrics["pred_p05"]
    penalty = 0.0
    if valid < 0.08:
        penalty += (0.08 - valid) * 5.0
    if gt_range < 2.0:
        penalty += (2.0 - gt_range) * 0.2
    if pred_range < 1.0:
        penalty += (1.0 - pred_range) * 0.3
    return epe - 0.02 * min(gt_range, 12.0) - 0.5 * valid + penalty


def _find_sample_batch(val_loader, sample_id: str):
    for batch in val_loader:
        if batch["sample_id"][0] == sample_id:
            return batch
    return None


def predict_one(model, batch, stage: str, device: torch.device) -> Dict:
    batch_dev = move_batch_to_device(batch, device)
    with torch.no_grad():
        if stage == "baseline":
            out = model(batch_dev, mode="baseline")
            disp = out["d0"]
        else:
            out = model(batch_dev, mode="infer")
            disp = out["d_final"]
    return {
        "raw": out,
        "disp": disp.detach().cpu()[0],
        "d0": out.get("d0", disp).detach().cpu()[0],
    }


def compute_metrics(disp_pred: torch.Tensor, batch) -> Dict[str, float]:
    gt = batch["disp_filtered"][0].detach().cpu().float()
    valid = batch["valid_filtered"][0].detach().cpu().bool()
    pred = disp_pred.detach().cpu().float()
    err = (pred - gt).abs()
    valid_err = err[valid]
    pred_values = pred[valid]
    gt_values = gt[valid]
    if valid_err.numel() == 0:
        raise RuntimeError("Selected sample has no valid filtered pixels.")
    return {
        "epe_filtered": float(valid_err.mean().item()),
        "bad1_filtered": float((valid_err > 1.0).float().mean().item() * 100.0),
        "bad2_filtered": float((valid_err > 2.0).float().mean().item() * 100.0),
        "bad3_filtered": float((valid_err > 3.0).float().mean().item() * 100.0),
        "valid_ratio": float(valid.float().mean().item()),
        "pred_min": float(pred_values.min().item()),
        "pred_max": float(pred_values.max().item()),
        "pred_p05": _percentile(pred_values, 5),
        "pred_p95": _percentile(pred_values, 95),
        "gt_min": float(gt_values.min().item()),
        "gt_max": float(gt_values.max().item()),
        "gt_p05": _percentile(gt_values, 5),
        "gt_p95": _percentile(gt_values, 95),
    }


def save_visuals(out_dir: Path, stage: str, sample_id: str, batch, result: Dict,
                 metrics: Dict[str, float], disp_vmax: float, err_vmax: float):
    left = _tensor_chw_to_rgb(batch["left_rgb"][0])
    right = _tensor_nir_to_rgb(batch["right_nir"][0])
    gt = batch["disp_filtered"][0].detach().cpu().numpy()
    valid = batch["valid_filtered"][0].detach().cpu().numpy().astype(bool)
    pred = result["disp"].detach().cpu().numpy()
    err = np.abs(pred - gt)
    err_masked = err.copy()
    err_masked[~valid] = 0

    _save_rgb(out_dir / "left_rgb.png", left)
    _save_rgb(out_dir / "right_nir.png", right)
    _save_rgb(out_dir / "valid_mask.png", _mask_to_rgb(valid))
    _save_rgb(out_dir / "disp_gt.png", _heatmap(gt, 0, disp_vmax, valid))
    _save_rgb(out_dir / "disp_pred.png", _heatmap(pred, 0, disp_vmax, None))
    _save_rgb(out_dir / "abs_error_valid.png", _heatmap(err_masked, 0, err_vmax, valid))

    panel = _make_panel(
        [
            ("Left RGB", left),
            ("Right NIR", right),
            ("GT disparity", _heatmap(gt, 0, disp_vmax, valid)),
            (f"{stage} prediction", _heatmap(pred, 0, disp_vmax, None)),
            ("Abs error", _heatmap(err_masked, 0, err_vmax, valid)),
            ("Valid mask", _mask_to_rgb(valid)),
        ],
        title=f"{stage} | {sample_id} | EPE={metrics['epe_filtered']:.3f}px",
    )
    _save_rgb(out_dir / "panel.png", panel)


def _tensor_chw_to_rgb(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().cpu().float().permute(1, 2, 0).numpy()
    return (np.clip(arr, 0, 1) * 255).astype(np.uint8)


def _tensor_nir_to_rgb(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().cpu().float().numpy()
    if arr.ndim == 3:
        arr = arr[0]
    arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    return np.repeat(arr[:, :, None], 3, axis=2)


def _mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    image = np.zeros((*mask.shape, 3), dtype=np.uint8)
    image[mask.astype(bool)] = (60, 220, 80)
    return image


def _heatmap(arr: np.ndarray, vmin: float, vmax: float,
             mask: Optional[np.ndarray]) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    norm = np.clip((arr - vmin) / max(vmax - vmin, 1e-6), 0, 1)
    image = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if mask is not None:
        image = image.copy()
        image[~mask.astype(bool)] = 0
    return image


def _make_panel(items: Iterable[Tuple[str, np.ndarray]], title: str) -> np.ndarray:
    items = list(items)
    h, w = items[0][1].shape[:2]
    label_h = 30
    title_h = 42
    gap = 8
    rows = 2
    cols = 3
    canvas_h = title_h + rows * (h + label_h) + (rows + 1) * gap
    canvas_w = cols * w + (cols + 1) * gap
    canvas = np.full((canvas_h, canvas_w, 3), 245, dtype=np.uint8)
    cv2.putText(canvas, title, (gap, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.75, (20, 20, 20), 2, cv2.LINE_AA)
    for i, (label, image) in enumerate(items):
        r = i // cols
        c = i % cols
        y = title_h + gap + r * (h + label_h + gap)
        x = gap + c * (w + gap)
        canvas[y:y + h, x:x + w] = image
        cv2.putText(canvas, label, (x, y + h + 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (20, 20, 20), 1, cv2.LINE_AA)
    return canvas


def _save_rgb(path: Path, rgb: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), bgr):
        raise RuntimeError(f"Failed to write image: {path}")


def _percentile(values: torch.Tensor, q: float) -> float:
    return float(torch.quantile(values.float(), q / 100.0).item())


def _safe_name(sample_id: str) -> str:
    return sample_id.replace("/", "__").replace("\\", "__").replace(" ", "_")


def _write_json(path: Path, data: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
