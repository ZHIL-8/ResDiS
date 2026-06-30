"""Run the current closed-loop diagnostics on the diagnostic_all split."""

import argparse
import json
import os
import subprocess
import sys
import time
import yaml
import shutil


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def _run(name, cmd, output_dir):
    start = time.time()
    print("=" * 80)
    print(f"[run_full_diagnostics] {name}")
    print(" ".join(cmd))
    print("=" * 80)
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT)
    record = {
        "name": name,
        "command": cmd,
        "returncode": int(proc.returncode),
        "elapsed_sec": float(time.time() - start),
        "status": "PASS" if proc.returncode == 0 else "FAIL",
    }
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, f"{name}.status.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    if proc.returncode != 0:
        raise RuntimeError(f"{name} failed with return code {proc.returncode}")
    return record


def _config_with_split_file(config_path, split_file, output_dir):
    config_path = _abs(config_path)
    split_file = _abs(split_file)
    with open(split_file, "r", encoding="utf-8") as f:
        split_payload = json.load(f)
    if "train" not in split_payload or "val" not in split_payload:
        fallback_key = "val" if "val" in split_payload else next(iter(split_payload.keys()))
        split_payload.setdefault("train", list(split_payload[fallback_key]))
        split_payload.setdefault("val", list(split_payload[fallback_key]))
        split_file = os.path.join(output_dir, "split_for_diagnostics.json")
        with open(split_file, "w", encoding="utf-8") as f:
            json.dump(split_payload, f, indent=2, ensure_ascii=False)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg.setdefault("dataset", {})
    cfg["dataset"]["split_file"] = split_file
    out = os.path.join(output_dir, "config_with_split.yaml")
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    default_src = os.path.join(PROJECT_ROOT, "config", "default.yaml")
    default_dst = os.path.join(output_dir, "default.yaml")
    if os.path.exists(default_src) and not os.path.exists(default_dst):
        shutil.copy2(default_src, default_dst)
    return out


def parse_args():
    parser = argparse.ArgumentParser(description="Run all ResDiS diagnostics.")
    parser.add_argument("--config", default="config/baseline_hourglass.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", default="diagnostic_all")
    parser.add_argument("--split-file", default=None)
    parser.add_argument("--use-all-available", action="store_true")
    parser.add_argument("--save-visualizations", action="store_true")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-vis-samples", type=int, default=6)
    parser.add_argument("--output-dir", default="outputs/full_diagnostics_all")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = _abs(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    config_for_children = args.config
    if args.split_file:
        config_for_children = _config_with_split_file(
            args.config, args.split_file, output_dir)
        if args.split == "diagnostic_all":
            args.split = "val"
    py = sys.executable
    records = []

    def sample_args():
        return ["--max-samples", str(args.max_samples)] if args.max_samples > 0 else []

    use_all = ["--use-all-available"] if args.use_all_available or args.split == "diagnostic_all" else []

    commands = [
        (
            "dataset_index",
            [
                py, "tools/inspect_dataset_index.py",
                "--config", config_for_children,
                "--split", args.split,
                *use_all,
                *sample_args(),
                "--output-dir", os.path.join(args.output_dir, "dataset_index"),
            ],
        ),
        (
            "gt_correspondence",
            [
                py, "scripts/diagnose_gt_correspondence.py",
                "--config", config_for_children,
                "--split", args.split,
                *use_all,
                *sample_args(),
                "--points_per_sample", "30",
                "--apply_right_bound_filter",
                "--output_dir", os.path.join(args.output_dir, "gt_correspondence"),
            ],
        ),
        (
            "sparse_supervision",
            [
                py, "scripts/diagnose_sparse_supervision.py",
                "--config", config_for_children,
                "--split", args.split,
                "--num_visualizations", str(args.max_vis_samples),
                "--output_dir", os.path.join(args.output_dir, "sparse_supervision"),
            ],
        ),
    ]

    checkpoint = args.checkpoint
    if (not checkpoint) or (not os.path.exists(_abs(checkpoint))):
        try:
            from utils.config import build_config
            from model.build_model import build_stereo_baseline
            from utils.checkpoint import save_checkpoint
            cfg = build_config(config_for_children)
            temp_checkpoint = os.path.join(args.output_dir, "untrained_baseline_for_diagnostics.pt")
            model = build_stereo_baseline(cfg)
            save_checkpoint(
                _abs(temp_checkpoint), model, epoch=0, global_step=0,
                metrics={"note": "untrained diagnostic checkpoint"},
                cfg=cfg, checkpoint_type="baseline",
            )
            checkpoint = temp_checkpoint
            print(f"[run_full_diagnostics] created untrained diagnostic checkpoint: {checkpoint}")
        except Exception as exc:
            print(f"[run_full_diagnostics] checkpoint not available and temporary checkpoint failed: {exc}")

    if checkpoint and os.path.exists(_abs(checkpoint)):
        commands.extend([
            (
                "right_image_ablation",
                [
                    py, "scripts/diagnose_right_image_ablation.py",
                    "--config", config_for_children,
                    "--checkpoint", checkpoint,
                    "--split", args.split,
                    "--num_samples", str(args.max_samples if args.max_samples > 0 else 0),
                    "--batch_size", str(args.batch_size),
                    "--device", args.device,
                    "--output_dir", os.path.join(args.output_dir, "right_image_ablation"),
                ],
            ),
            (
                "feature_statistics",
                [
                    py, "scripts/diagnose_feature_statistics.py",
                    "--config", config_for_children,
                    "--checkpoint", checkpoint,
                    "--split", args.split,
                    "--num_samples", str(args.max_samples if args.max_samples > 0 else 0),
                    "--device", args.device,
                    "--output_dir", os.path.join(args.output_dir, "feature_statistics"),
                ],
            ),
            (
                "feature_similarity",
                [
                    py, "scripts/diagnose_feature_similarity.py",
                    "--config", config_for_children,
                    "--checkpoint", checkpoint,
                    "--split", args.split,
                    "--num_samples", str(args.max_samples if args.max_samples > 0 else 0),
                    "--device", args.device,
                    "--output_dir", os.path.join(args.output_dir, "feature_similarity"),
                ],
            ),
            (
                "cost_volume_peakiness",
                [
                    py, "scripts/diagnose_cost_volume_peakiness.py",
                    "--config", config_for_children,
                    "--checkpoint", checkpoint,
                    "--split", args.split,
                    "--num_samples", str(args.max_samples if args.max_samples > 0 else 0),
                    "--device", args.device,
                    "--output_dir", os.path.join(args.output_dir, "cost_volume_peakiness"),
                ],
            ),
            (
                "baseline_sparse_dense_gap",
                [
                    py, "scripts/diagnose_baseline_sparse_dense_gap.py",
                    "--config", config_for_children,
                    "--checkpoint", checkpoint,
                    "--split", args.split,
                    "--device", args.device,
                    "--output_dir", os.path.join(args.output_dir, "baseline_sparse_dense_gap"),
                ],
            ),
        ])
    else:
        print(f"[run_full_diagnostics] checkpoint not found, skipping model diagnostics: {checkpoint}")

    for name, cmd in commands:
        records.append(_run(name, cmd, output_dir))

    summary = {
        "config": config_for_children,
        "checkpoint": checkpoint,
        "split": args.split,
        "use_all_available": bool(args.use_all_available or args.split == "diagnostic_all"),
        "max_samples": int(args.max_samples),
        "device": args.device,
        "records": records,
        "status": "PASS" if all(r["returncode"] == 0 for r in records) else "FAIL",
    }
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[run_full_diagnostics] Summary: {os.path.join(output_dir, 'summary.json')}")


if __name__ == "__main__":
    main()
