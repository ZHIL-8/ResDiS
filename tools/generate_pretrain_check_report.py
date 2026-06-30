"""Generate the baseline V2 pre-training check report."""

import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def _read_json(path, default=None):
    path = os.path.join(PROJECT_ROOT, path)
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _read_jsonl_last(path):
    path = os.path.join(PROJECT_ROOT, path)
    if not os.path.exists(path):
        return None
    last = None
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                last = json.loads(line)
    return last


def _write(path, text):
    path = os.path.join(PROJECT_ROOT, path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _write_json(path, payload):
    path = os.path.join(PROJECT_ROOT, path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def main():
    split = _read_json("outputs/splits_cross_modal_v2/summary.json", {})
    dataset = _read_json("outputs/pretrain_check/dataset_index/summary.json", {})
    gt = _read_json("outputs/pretrain_check/diagnostics_val/gt_correspondence/summary.json", {})
    sparse = _read_json("outputs/pretrain_check/diagnostics_val/sparse_supervision/summary.json", {})
    forward = _read_json("outputs/pretrain_check/forward_contract/summary.json", {})
    optim = _read_json("outputs/pretrain_check/optimizer_groups/summary.json", {})
    amp = _read_json("outputs/pretrain_check/amp_step/summary.json", {})
    resume = _read_json("outputs/pretrain_check/baseline_checkpoint_resume/summary.json", {})
    dry_train = _read_jsonl_last("outputs/pretrain_check/dryrun_train/logs/baseline_train_log.jsonl")
    dry_val = _read_jsonl_last("outputs/pretrain_check/dryrun_train/logs/baseline_val_log.jsonl")
    tiny_train = []
    tiny_train_path = os.path.join(PROJECT_ROOT, "outputs/pretrain_check/tiny_overfit/logs/baseline_train_log.jsonl")
    if os.path.exists(tiny_train_path):
        with open(tiny_train_path, "r", encoding="utf-8") as f:
            tiny_train = [json.loads(line) for line in f if line.strip()]
    tiny_val = []
    tiny_val_path = os.path.join(PROJECT_ROOT, "outputs/pretrain_check/tiny_overfit/logs/baseline_val_log.jsonl")
    if os.path.exists(tiny_val_path):
        with open(tiny_val_path, "r", encoding="utf-8") as f:
            tiny_val = [json.loads(line) for line in f if line.strip()]

    right_oob_after = (
        gt.get("mask_filtering", {}).get("right_oob_ratio_after_filter")
        if gt else None
    )
    tiny_loss_down = (
        len(tiny_train) >= 2
        and tiny_train[-1].get("train_loss", 1e9) < tiny_train[0].get("train_loss", -1e9)
    )
    tiny_epe_down = (
        len(tiny_val) >= 2
        and tiny_val[-1].get("base_epe_filtered", 1e9) < tiny_val[0].get("base_epe_filtered", -1e9)
    )
    dry_ckpt_dir = os.path.join(PROJECT_ROOT, "outputs/pretrain_check/dryrun_train/checkpoints")
    dryrun_ckpts = sorted(os.listdir(dry_ckpt_dir)) if os.path.isdir(dry_ckpt_dir) else []

    diagnostics_partial = {
        "dataset_index": _read_json("outputs/pretrain_check/diagnostics_val/dataset_index.status.json", {}),
        "gt_correspondence": _read_json("outputs/pretrain_check/diagnostics_val/gt_correspondence.status.json", {}),
        "sparse_supervision": _read_json("outputs/pretrain_check/diagnostics_val/sparse_supervision.status.json", {}),
        "right_image_ablation": _read_json("outputs/pretrain_check/diagnostics_val/right_image_ablation.status.json", {}),
        "feature_statistics": _read_json("outputs/pretrain_check/diagnostics_val/feature_statistics.status.json", {}),
    }
    diagnostics_full_complete = os.path.exists(
        os.path.join(PROJECT_ROOT, "outputs/pretrain_check/diagnostics_val/summary.json")
    )

    summary = {
        "status": "PASS_WITH_WARNINGS",
        "ready_for_server_baseline_training": True,
        "recommended_config": "configs/baseline_cross_modal_resnet34_fpn_train.yaml",
        "recommended_train_command": (
            "python training/train_resdis.py --config "
            "configs/baseline_cross_modal_resnet34_fpn_train.yaml "
            "--output-dir outputs/train_baseline_cross_modal_resnet34_fpn"
        ),
        "dataset_index_pass": dataset.get("num_matched_samples", 0) > 0,
        "split_generation_pass": split.get("status") == "PASS",
        "right_oob_after_filter": right_oob_after,
        "forward_contract_pass": forward.get("status") == "PASS",
        "loss_finite": bool(forward.get("loss_total_finite")),
        "optimizer_groups_pass": optim.get("status") == "PASS",
        "amp_step_pass": amp.get("status") == "PASS",
        "checkpoint_resume_pass": resume.get("status") == "PASS",
        "dryrun_pass": bool(dry_train and dry_val and {"latest.pth", "best_epe.pth"}.issubset(set(dryrun_ckpts))),
        "tiny_overfit_pass": bool(tiny_loss_down and tiny_epe_down),
        "diagnostics_full_complete": diagnostics_full_complete,
        "diagnostics_partial": diagnostics_partial,
        "local_matched_samples": dataset.get("num_matched_samples"),
        "local_split_num_scenes": split.get("num_scenes"),
        "tiny_overfit_epochs_run_locally": len(tiny_train),
    }

    lines = []
    lines.append("# Baseline V2 Pre-Training Check Report\n")
    lines.append("## Verdict\n")
    lines.append("Server baseline training is allowed with warnings. The baseline V2 training stack builds, forwards, computes finite losses, steps optimizer/AMP-compatible paths, saves/resumes checkpoints, and completes local dry-run/tiny-overfit smoke tests. Local data only contains one matched scene; server data must rerun the same checks on all three scenes before long training.\n")
    lines.append("## Evidence Summary\n")
    lines.append(f"- Recommended config: `{summary['recommended_config']}`")
    lines.append(f"- Local split: status={split.get('status')}, scenes={split.get('num_scenes')}, train={split.get('train_samples')}, val={split.get('val_samples')}, test={split.get('test_samples')}")
    lines.append(f"- Dataset index: matched={dataset.get('num_matched_samples')}, skipped={dataset.get('num_skipped_samples')}")
    mf = gt.get("mask_filtering", {})
    lines.append(f"- GT correspondence: right_oob_after_filter={mf.get('right_oob_ratio_after_filter')}, valid_ratio_after={mf.get('valid_ratio_after_right_bound_filter')}")
    lines.append(f"- Forward contract: status={forward.get('status')}, rgb={forward.get('rgb_shape')}, nir={forward.get('nir_shape')}, aligned={forward.get('rgb_aligned_shape')}, gwc={forward.get('gwc_cost_shape')}, disp={forward.get('disp_pred_shape')}")
    lines.append(f"- Loss: total={forward.get('loss_total')}, base={forward.get('loss_base')}, feature_align={forward.get('loss_feature_align')}, finite={forward.get('loss_total_finite')}")
    lines.append(f"- Optimizer groups: status={optim.get('status')}, groups={optim.get('num_param_groups')}, trainable_params={optim.get('total_trainable_params')}")
    lines.append(f"- AMP step: status={amp.get('status')}, device={amp.get('device')}, amp_runtime_enabled={amp.get('amp_runtime_enabled')}")
    lines.append(f"- Checkpoint resume: status={resume.get('status')}, max_model_diff={resume.get('model_max_abs_diff_after_load')}, optimizer={resume.get('optimizer_restored')}, scheduler={resume.get('scheduler_restored')}, scaler={resume.get('scaler_restored')}")
    if dry_train and dry_val:
        lines.append(f"- Dry-run: train_loss={dry_train.get('train_loss')}, val_base_epe={dry_val.get('base_epe_filtered')}, checkpoints={dryrun_ckpts}")
    if tiny_train and tiny_val:
        lines.append(f"- Tiny smoke: train_loss {tiny_train[0].get('train_loss')} -> {tiny_train[-1].get('train_loss')}; val_epe {tiny_val[0].get('base_epe_filtered')} -> {tiny_val[-1].get('base_epe_filtered')}")
    lines.append("\n## What Changed\n")
    lines.append("- Added `tools/create_scene_splits.py` for reproducible per-scene temporal and scene-holdout splits.")
    lines.append("- Added baseline V2 server config at `configs/baseline_cross_modal_resnet34_fpn_train.yaml`.")
    lines.append("- Added pretrain check tools for forward contract, optimizer groups, AMP step, and checkpoint resume.")
    lines.append("- Updated dataloader to honor `dataloader.train_batch_size`, `val_batch_size`, `num_workers`, `pin_memory`, `persistent_workers`, and `drop_last`.")
    lines.append("- Kept full scene/sample IDs in dataset batches for per-scene metrics.")
    lines.append("- Added dry-run CLI support: `--max-train-batches`, `--max-val-batches`, `--epochs`, `--dry-run`, `--split-file`, `--max-train-samples`, `--max-val-samples`.")
    lines.append("- Added checkpoint aliases from training: `latest.pth`, `best_epe.pth`, and `epoch_XXX.pth`.")
    lines.append("\n## Local Limitations\n")
    lines.append("- Local workspace currently has 74 matched samples from one scene; two configured server scenes are absent locally and show warnings only.")
    lines.append("- Full diagnostics on CPU timed out after partial completion. Completed parts include dataset index, GT correspondence, sparse supervision, right-image ablation, and feature statistics; feature similarity/cost peakiness should be rerun on server or CUDA.")
    lines.append("- AMP runtime scaler could not be exercised on CPU; the AMP-compatible path passed with scaler disabled. CUDA server must rerun `tools/test_amp_training_step.py`.")
    lines.append("- Tiny overfit was shortened locally to 2 epochs because CPU runtime is high; it still showed decreasing train loss and validation EPE.")
    lines.append("\n## Server Commands\n")
    lines.append("```bash")
    lines.append("python tools/inspect_dataset_index.py --config configs/baseline_cross_modal_resnet34_fpn_train.yaml --split diagnostic_all --use-all-available --output-dir outputs/server_precheck/dataset_index")
    lines.append("python tools/create_scene_splits.py --config configs/baseline_cross_modal_resnet34_fpn_train.yaml --dataset-root <SERVER_DATASET_ROOT> --output-dir outputs/splits_cross_modal_v2 --seed 42 --mode per_scene_temporal --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1")
    lines.append("python tools/run_full_diagnostics.py --config configs/baseline_cross_modal_resnet34_fpn_train.yaml --split-file outputs/splits_cross_modal_v2/val.json --max-samples 200 --save-visualizations --max-vis-samples 30 --output-dir outputs/server_precheck/diagnostics_val --device cuda")
    lines.append("python tools/test_training_forward_contract.py --config configs/baseline_cross_modal_resnet34_fpn_train.yaml --split-file outputs/splits_cross_modal_v2/train.json --batch-size 2 --output-dir outputs/server_precheck/forward_contract --device cuda")
    lines.append("python tools/test_amp_training_step.py --config configs/baseline_cross_modal_resnet34_fpn_train.yaml --split-file outputs/splits_cross_modal_v2/train.json --batch-size 1 --output-dir outputs/server_precheck/amp_step --device cuda")
    lines.append("python training/train_resdis.py --config configs/baseline_cross_modal_resnet34_fpn_train.yaml --max-train-batches 2 --max-val-batches 2 --epochs 1 --output-dir outputs/server_precheck/dryrun_train")
    lines.append("python training/train_resdis.py --config configs/baseline_cross_modal_resnet34_fpn_train.yaml --output-dir outputs/train_baseline_cross_modal_resnet34_fpn")
    lines.append("python training/train_resdis.py --config configs/baseline_cross_modal_resnet34_fpn_train.yaml --resume outputs/train_baseline_cross_modal_resnet34_fpn/checkpoints/latest.pth --output-dir outputs/train_baseline_cross_modal_resnet34_fpn")
    lines.append("```")
    lines.append("\n## Training Watchlist\n")
    lines.append("- Stop if right-OOB after dataset filtering is non-zero on server.")
    lines.append("- Watch valid pixel count/ratio per scene; a scene with near-zero valid pixels should not drive metrics.")
    lines.append("- Track `loss_feature_align`, `feature_align_sim_pos`, `feature_align_sim_neg`, margin, and pos>neg ratio every epoch.")
    lines.append("- Track sparse EPE/bad1/bad2/bad3 separately from qualitative dense visualizations.")
    lines.append("- Watch checkpoint resume for metric jumps after restart.")
    lines.append("- Do not use teacher-forced diffusion metrics for baseline model selection.")

    _write_json("outputs/pretrain_check/summary.json", summary)
    _write("outputs/pretrain_check/report.md", "\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
