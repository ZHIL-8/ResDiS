"""Diagnose whether a trained baseline actually uses the right NIR image.

Runs normal, shuffled, zero, and wrong-scene right-image conditions under
torch.no_grad(), then compares sparse GT metrics and dense prediction changes.
"""

import argparse
import json
import os
import random
import sys
from collections import defaultdict

import cv2
import numpy as np


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
CONDITIONS = ("normal", "shuffled", "zero", "wrong_scene")


def make_derangement(size, seed=42):
    if size < 2:
        return None
    rng = random.Random(seed)
    values = list(range(size))
    for _ in range(1000):
        rng.shuffle(values)
        if all(index != value for index, value in enumerate(values)):
            return list(values)
    return list(range(1, size)) + [0]


class AblationAccumulator:
    def __init__(self):
        self.errors = []
        self.differences = []
        self.samples = 0

    def update(self, prediction, ground_truth, valid_mask, normal_prediction):
        prediction = np.asarray(prediction)
        ground_truth = np.asarray(ground_truth)
        valid_mask = np.asarray(valid_mask).astype(bool)
        normal_prediction = np.asarray(normal_prediction)
        self.errors.append(np.abs(prediction - ground_truth)[valid_mask])
        self.differences.append(np.abs(prediction - normal_prediction).reshape(-1))
        self.samples += int(prediction.shape[0])

    def summary(self):
        errors = np.concatenate(self.errors) if self.errors else np.array([])
        differences = (
            np.concatenate(self.differences) if self.differences else np.array([])
        )
        return {
            "samples": self.samples,
            "valid_pixels": int(errors.size),
            "epe_filtered": float(errors.mean()) if errors.size else None,
            "bad1": float((errors > 1).mean()) if errors.size else None,
            "bad2": float((errors > 2).mean()) if errors.size else None,
            "bad3": float((errors > 3).mean()) if errors.size else None,
            "error_mean": float(errors.mean()) if errors.size else None,
            "error_median": float(np.median(errors)) if errors.size else None,
            "error_p95": float(np.percentile(errors, 95)) if errors.size else None,
            "d0_vs_normal_mean_abs": (
                float(differences.mean()) if differences.size else None
            ),
            "d0_vs_normal_p95": (
                float(np.percentile(differences, 95)) if differences.size else None
            ),
        }


def _to_numpy(tensor):
    return tensor.detach().cpu().numpy()


def _heatmap(array, vmin, vmax):
    clipped = np.clip(array, vmin, vmax)
    scaled = ((clipped - vmin) / max(vmax - vmin, 1e-8) * 255).astype(np.uint8)
    return cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)


def _save_rgb(tensor, path):
    image = np.clip(_to_numpy(tensor).transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


def _save_nir(tensor, path):
    image = np.clip(_to_numpy(tensor).squeeze(0) * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(path, image)


def save_visualization(output_dir, sample_id, condition, left, right_normal,
                       right_ablation, normal_prediction, ablation_prediction,
                       ground_truth, valid_mask, max_disp):
    safe_id = sample_id.replace("/", "__")
    target = os.path.join(output_dir, "visualizations", safe_id, condition)
    os.makedirs(target, exist_ok=True)
    _save_rgb(left, os.path.join(target, "left_rgb.png"))
    _save_nir(right_normal, os.path.join(target, "right_nir_normal.png"))
    _save_nir(right_ablation, os.path.join(target, "right_nir_ablation.png"))

    normal = _to_numpy(normal_prediction)
    ablation = _to_numpy(ablation_prediction)
    gt = _to_numpy(ground_truth)
    valid = _to_numpy(valid_mask).astype(bool)
    difference = np.abs(normal - ablation)
    error_normal = np.abs(normal - gt)
    error_ablation = np.abs(ablation - gt)
    error_normal[~valid] = 0
    error_ablation[~valid] = 0

    cv2.imwrite(os.path.join(target, "d0_normal.png"), _heatmap(normal, 0, max_disp))
    cv2.imwrite(os.path.join(target, "d0_ablation.png"), _heatmap(ablation, 0, max_disp))
    cv2.imwrite(os.path.join(target, "d0_abs_difference.png"),
                _heatmap(difference, 0, 5))
    cv2.imwrite(os.path.join(target, "error_normal.png"), _heatmap(error_normal, 0, 5))
    cv2.imwrite(os.path.join(target, "error_ablation.png"),
                _heatmap(error_ablation, 0, 5))


def _load_selected_samples(config_path, cfg, split_name, num_samples,
                           max_batches, batch_size, seed):
    from data.build_dataloader import _load_manifest_lookup, _load_split_file
    from data.dataset import StereoDataset
    from utils.diagnostic_dataset import build_diagnostic_dataset

    if split_name == "diagnostic_all":
        max_samples = num_samples
        if max_batches > 0:
            cap = max_batches * batch_size
            max_samples = cap if max_samples <= 0 else min(max_samples, cap)
        _, dataset, ids, manifest, _ = build_diagnostic_dataset(
            config_path,
            split="diagnostic_all",
            use_all_available=True,
            max_samples=max_samples,
            crop_mode="center",
        )
        random.seed(seed)
        samples = [dataset[index] for index in range(len(dataset))]
        crop_size = dataset.crop_size
        return samples, ids, manifest, crop_size

    manifest_path = cfg.dataset.manifest_file
    split_path = cfg.dataset.split_file
    manifest = _load_manifest_lookup(manifest_path)
    ids = _load_split_file(split_path, split_name)
    if num_samples > 0:
        ids = ids[:num_samples]
    if max_batches > 0:
        ids = ids[:max_batches * batch_size]
    crop_size = (
        (cfg.dataset.crop_height, cfg.dataset.crop_width)
        if cfg.dataset.get("use_random_crop", True) else None
    )
    dataset = StereoDataset(
        ids=ids,
        manifest_lookup=manifest,
        crop_size=crop_size,
        use_random_crop=split_name == "train",
        use_center_crop=split_name != "train",
    )
    random.seed(seed)
    samples = [dataset[index] for index in range(len(dataset))]
    return samples, ids, manifest, crop_size


def _load_wrong_scene_rights(cfg, selected_ids, manifest, crop_size):
    from data.dataset import StereoDataset

    all_ids = sorted(manifest)
    wrong_ids = []
    for sample_id in selected_ids:
        scene = sample_id.split("/")[0]
        candidate = next(
            (other for other in all_ids if other.split("/")[0] != scene), None
        )
        if candidate is None:
            return None, None
        wrong_ids.append(candidate)
    dataset = StereoDataset(
        ids=wrong_ids,
        manifest_lookup=manifest,
        crop_size=crop_size,
        use_random_crop=False,
        use_center_crop=True,
    )
    return [dataset[index]["right_nir"] for index in range(len(dataset))], wrong_ids


def _condition_rights(samples, condition, shuffled_mapping, wrong_rights):
    rights = [sample["right_nir"] for sample in samples]
    if condition == "normal":
        return rights
    if condition == "zero":
        return [right * 0 for right in rights]
    if condition == "shuffled":
        return None if shuffled_mapping is None else [rights[index] for index in shuffled_mapping]
    if condition == "wrong_scene":
        return wrong_rights
    raise ValueError(condition)


def _judgment(condition_summaries):
    normal = condition_summaries["normal"]["global"]
    available = {
        name: payload["global"]
        for name, payload in condition_summaries.items()
        if name != "normal" and payload["status"] == "available"
    }
    if not available:
        return {
            "classification": "INCONCLUSIVE",
            "reason": "No valid ablation condition was available.",
        }
    epe_degradation = {
        name: (metrics["epe_filtered"] - normal["epe_filtered"])
        / max(normal["epe_filtered"], 1e-8)
        for name, metrics in available.items()
    }
    max_dense_change = max(
        metrics["d0_vs_normal_mean_abs"] for metrics in available.values()
    )
    if all(delta < 0.01 for delta in epe_degradation.values()) and max_dense_change < 0.05:
        classification = "LIKELY_NOT_USING_RIGHT_IMAGE"
        reason = "Available ablations barely change EPE or dense d0."
    elif any(delta > 0.05 for delta in epe_degradation.values()):
        classification = "USES_RIGHT_IMAGE"
        reason = "Normal right image is materially better than at least one ablation."
    elif max_dense_change >= 0.05:
        classification = "RIGHT_SENSITIVE_BUT_MATCHING_STABILITY_UNCLEAR"
        reason = "Dense d0 changes, but normal is not consistently better."
    else:
        classification = "INCONCLUSIVE"
        reason = "Ablation effects are small or inconsistent."
    return {
        "classification": classification,
        "reason": reason,
        "relative_epe_degradation": epe_degradation,
        "max_dense_mean_abs_change": max_dense_change,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Baseline right-image ablation diagnosis.")
    parser.add_argument("--config", default="config/baseline_hourglass.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val",
                        choices=["train", "val", "diagnostic_all"])
    parser.add_argument("--output_dir", default="outputs/right_image_ablation")
    parser.add_argument("--num_samples", type=int, default=0)
    parser.add_argument("--max_batches", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_visualizations", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def main():
    args = parse_args()
    import torch
    from model.build_model import build_stereo_baseline
    from utils.checkpoint import load_model_weights_only
    from utils.config import build_config
    from scripts.diagnose_gt_correspondence import (
        load_config as load_plain_config,
        load_manifest as load_plain_manifest,
    )

    config_path = args.config if os.path.isabs(args.config) else os.path.join(PROJECT_ROOT, args.config)
    checkpoint_path = (
        args.checkpoint if os.path.isabs(args.checkpoint)
        else os.path.join(PROJECT_ROOT, args.checkpoint)
    )
    output_dir = (
        args.output_dir if os.path.isabs(args.output_dir)
        else os.path.join(PROJECT_ROOT, args.output_dir)
    )
    os.makedirs(output_dir, exist_ok=True)
    plain_cfg, _ = load_plain_config(config_path)
    manifest_rows = load_plain_manifest(plain_cfg["dataset"]["manifest_file"])
    manifest_scenes = sorted({sample_id.split("/")[0] for sample_id in manifest_rows})
    cfg = build_config(
        config_path,
        cli_args=["--dataset.scenes", ",".join(manifest_scenes)],
    )
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    samples, selected_ids, manifest, crop_size = _load_selected_samples(
        config_path, cfg, args.split, args.num_samples, args.max_batches,
        args.batch_size, args.seed
    )
    if not samples:
        raise ValueError("No samples selected.")
    shuffled_mapping = make_derangement(len(samples), args.seed)
    wrong_rights, wrong_ids = _load_wrong_scene_rights(
        cfg, selected_ids, manifest, crop_size
    )

    model = build_stereo_baseline(cfg).to(device)
    checkpoint = load_model_weights_only(checkpoint_path, model, map_location="cpu")
    model.eval()

    accumulators = {condition: AblationAccumulator() for condition in CONDITIONS}
    scene_accumulators = {
        condition: defaultdict(AblationAccumulator) for condition in CONDITIONS
    }
    statuses = {
        "normal": "available",
        "zero": "available",
        "shuffled": "available" if shuffled_mapping is not None else "unavailable",
        "wrong_scene": "available" if wrong_rights is not None else "unavailable",
    }
    unavailable_reasons = {
        "shuffled": None if shuffled_mapping is not None else "selected split has fewer than 2 samples",
        "wrong_scene": None if wrong_rights is not None else "manifest has no other scene",
    }
    predictions = {condition: [None] * len(samples) for condition in CONDITIONS}
    condition_rights = {
        condition: _condition_rights(samples, condition, shuffled_mapping, wrong_rights)
        for condition in CONDITIONS
    }

    with torch.no_grad():
        for start in range(0, len(samples), args.batch_size):
            end = min(start + args.batch_size, len(samples))
            left = torch.stack([sample["left_rgb"] for sample in samples[start:end]]).to(device)
            normal_right = torch.stack(condition_rights["normal"][start:end]).to(device)
            normal_prediction = model(left, normal_right)["disp_pred"]
            for offset, prediction in enumerate(normal_prediction):
                predictions["normal"][start + offset] = prediction.detach().cpu()

            gt = torch.stack([sample["disp_filtered"] for sample in samples[start:end]])
            valid = torch.stack([sample["valid_filtered"] for sample in samples[start:end]])
            normal_np = _to_numpy(normal_prediction)
            accumulators["normal"].update(normal_np, _to_numpy(gt), _to_numpy(valid), normal_np)
            for offset in range(end - start):
                scene = selected_ids[start + offset].split("/")[0]
                scene_accumulators["normal"][scene].update(
                    normal_np[offset:offset + 1], _to_numpy(gt[offset:offset + 1]),
                    _to_numpy(valid[offset:offset + 1]), normal_np[offset:offset + 1],
                )

            for condition in ("shuffled", "zero", "wrong_scene"):
                if statuses[condition] != "available":
                    continue
                right = torch.stack(condition_rights[condition][start:end]).to(device)
                prediction = model(left, right)["disp_pred"]
                pred_np = _to_numpy(prediction)
                accumulators[condition].update(
                    pred_np, _to_numpy(gt), _to_numpy(valid), normal_np
                )
                for offset, item in enumerate(prediction):
                    predictions[condition][start + offset] = item.detach().cpu()
                    scene = selected_ids[start + offset].split("/")[0]
                    scene_accumulators[condition][scene].update(
                        pred_np[offset:offset + 1], _to_numpy(gt[offset:offset + 1]),
                        _to_numpy(valid[offset:offset + 1]), normal_np[offset:offset + 1],
                    )

    summaries = {}
    for condition in CONDITIONS:
        if statuses[condition] == "available":
            summaries[condition] = {
                "status": "available",
                "global": accumulators[condition].summary(),
                "per_scene": {
                    scene: accumulator.summary()
                    for scene, accumulator in scene_accumulators[condition].items()
                },
            }
        else:
            summaries[condition] = {
                "status": "unavailable",
                "reason": unavailable_reasons.get(condition),
                "global": None,
                "per_scene": {},
            }

    for index in range(min(args.num_visualizations, len(samples))):
        for condition in ("shuffled", "zero", "wrong_scene"):
            if statuses[condition] != "available":
                continue
            save_visualization(
                output_dir, selected_ids[index], condition,
                samples[index]["left_rgb"], samples[index]["right_nir"],
                condition_rights[condition][index], predictions["normal"][index],
                predictions[condition][index], samples[index]["disp_filtered"],
                samples[index]["valid_filtered"], float(cfg.geometry.max_disp),
            )

    summary = {
        "config": os.path.relpath(config_path, PROJECT_ROOT),
        "checkpoint": os.path.relpath(checkpoint_path, PROJECT_ROOT),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "split": args.split,
        "samples": len(samples),
        "selected_sample_ids": selected_ids,
        "shuffled_mapping": shuffled_mapping,
        "wrong_scene_sample_ids": wrong_ids,
        "conditions": summaries,
        "judgment": _judgment(summaries),
        "notes": [
            "All model forwards run under torch.no_grad() and model.eval().",
            "Metrics are aggregated by valid filtered pixels.",
            "Dense d0-vs-normal differences are computed over all output pixels.",
        ],
    }
    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=" * 72)
    print("Right-image Ablation Diagnosis")
    print("=" * 72)
    for condition in CONDITIONS:
        payload = summaries[condition]
        if payload["status"] != "available":
            print(f"{condition:12s}: unavailable ({payload['reason']})")
            continue
        metrics = payload["global"]
        print(
            f"{condition:12s}: EPE={metrics['epe_filtered']:.4f}  "
            f"bad1={metrics['bad1']:.2%}  "
            f"d0-diff={metrics['d0_vs_normal_mean_abs']:.4f}"
        )
    print(f"Judgment: {summary['judgment']['classification']}")
    print(f"Summary:  {summary_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
