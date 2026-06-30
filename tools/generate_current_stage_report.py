"""Generate the current stage report from diagnostic summary files."""

import argparse
import json
import os
import sys


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def _read_json(path):
    path = _abs(path)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _fmt(value, precision=4):
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.{precision}f}"
    return str(value)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate current stage report.")
    parser.add_argument("--full-diagnostics-dir", default="outputs/full_diagnostics_all")
    parser.add_argument("--frozen-summary", default="outputs/test_frozen_baseline_mode/summary.json")
    parser.add_argument("--checkpoint-summary", default="outputs/test_checkpoint_resume/summary.json")
    parser.add_argument("--feature-smoke-summary", default="outputs/test_feature_alignment_smoke/summary.json")
    parser.add_argument("--output-dir", default="outputs/current_stage_report")
    return parser.parse_args()


def main():
    args = parse_args()
    full_dir = _abs(args.full_diagnostics_dir)
    output_dir = _abs(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    index = _read_json(os.path.join(full_dir, "dataset_index", "summary.json"))
    gt = _read_json(os.path.join(full_dir, "gt_correspondence", "summary.json"))
    sparse = _read_json(os.path.join(full_dir, "sparse_supervision", "summary.json"))
    ablation = _read_json(os.path.join(full_dir, "right_image_ablation", "summary.json"))
    feature_stats = _read_json(os.path.join(full_dir, "feature_statistics", "summary.json"))
    feature_sim = _read_json(os.path.join(full_dir, "feature_similarity", "summary.json"))
    cost = _read_json(os.path.join(full_dir, "cost_volume_peakiness", "summary.json"))
    gap = _read_json(os.path.join(full_dir, "baseline_sparse_dense_gap", "summary.json"))
    full = _read_json(os.path.join(full_dir, "summary.json"))
    frozen = _read_json(args.frozen_summary)
    checkpoint = _read_json(args.checkpoint_summary)
    feature_smoke = _read_json(args.feature_smoke_summary)

    matched = (index or {}).get("num_matched_samples", 0)
    gt_oob = ((gt or {}).get("global", {}).get("filtered", {}) or {}).get("right_oob_points")
    gt_oob_ratio = ((gt or {}).get("global", {}).get("filtered", {}) or {}).get("right_oob_ratio")
    valid_ratio = ((sparse or {}).get("selected_split_summary", {}).get("valid_filtered_ratio", {}) or {}).get("mean")

    blockers = []
    if matched < 70:
        blockers.append(f"diagnostic_all matched only {matched} samples (<70).")
    if gt_oob not in (0, None):
        blockers.append(f"GT right-bound OOB remains {gt_oob} points.")
    for name, summary in (
        ("frozen baseline mode", frozen),
        ("checkpoint resume", checkpoint),
        ("feature alignment smoke", feature_smoke),
    ):
        if not summary or summary.get("status") != "PASS":
            blockers.append(f"{name} status is not PASS.")

    ready_feature_alignment = not blockers

    table_rows = [
        ("dataset_index", f"matched={matched}", "PASS" if matched >= 70 else "FAIL"),
        ("gt_correspondence", f"right_oob={gt_oob}, ratio={_fmt(gt_oob_ratio)}", "PASS" if gt_oob == 0 else "CHECK"),
        ("sparse_supervision", f"valid_filtered_mean={_fmt(valid_ratio)}", "EVIDENCE"),
        ("right_image_ablation", "summary.json generated" if ablation else "missing", "PASS" if ablation else "MISSING"),
        ("feature_statistics", "summary.json generated" if feature_stats else "missing", "PASS" if feature_stats else "MISSING"),
        ("feature_similarity", "summary.json generated" if feature_sim else "missing", "PASS" if feature_sim else "MISSING"),
        ("cost_volume_peakiness", "summary.json generated" if cost else "missing", "PASS" if cost else "MISSING"),
        ("baseline_sparse_dense_gap", "summary.json generated" if gap else "missing", "PASS" if gap else "MISSING"),
        ("frozen_baseline_mode", (frozen or {}).get("status", "missing"), (frozen or {}).get("status", "MISSING")),
        ("checkpoint_resume", (checkpoint or {}).get("status", "missing"), (checkpoint or {}).get("status", "MISSING")),
        ("feature_alignment_smoke", (feature_smoke or {}).get("status", "missing"), (feature_smoke or {}).get("status", "MISSING")),
    ]

    lines = [
        "# ResDiS Current Stage Report",
        "",
        "## Executive Verdict",
        "",
        f"- Diagnostic all matched samples: `{matched}`",
        f"- Ready for small-scale feature-alignment training: `{'YES' if ready_feature_alignment else 'NO'}`",
        "- Joint training: `NO` at this stage.",
        "- Diffusion training continuation: `NO` until no-GT inference evaluation is established.",
        "",
        "## Evidence Summary",
        "",
        "| Item | Evidence | Status |",
        "|---|---:|---|",
    ]
    for item, evidence, status in table_rows:
        lines.append(f"| `{item}` | {evidence} | `{status}` |")

    lines.extend([
        "",
        "## Blockers",
        "",
    ])
    if blockers:
        lines.extend(f"- {item}" for item in blockers)
    else:
        lines.append("- No P0 diagnostic blocker found in the generated summaries.")

    lines.extend([
        "",
        "## Recommended Next Actions",
        "",
        "1. Review saved correspondence panels manually before accepting geometry as fully clean.",
        "2. Use the full-dataset sparse supervision statistics when interpreting sparse EPE.",
        "3. If right-image ablation and feature/cost diagnostics support it, run only a small feature-alignment experiment next.",
        "4. Keep joint and diffusion architecture changes paused until no-GT diffusion inference metrics are real.",
        "",
        "## Source Files",
        "",
        f"- Full diagnostics: `{os.path.relpath(full_dir, PROJECT_ROOT)}`",
        f"- Frozen baseline test: `{os.path.relpath(_abs(args.frozen_summary), PROJECT_ROOT)}`",
        f"- Checkpoint resume test: `{os.path.relpath(_abs(args.checkpoint_summary), PROJECT_ROOT)}`",
        f"- Feature alignment smoke: `{os.path.relpath(_abs(args.feature_smoke_summary), PROJECT_ROOT)}`",
    ])

    report_path = os.path.join(output_dir, "report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    summary = {
        "status": "PASS" if ready_feature_alignment else "FAIL",
        "ready_for_feature_alignment_small_scale_training": ready_feature_alignment,
        "matched_samples": matched,
        "gt_right_oob_points": gt_oob,
        "gt_right_oob_ratio": gt_oob_ratio,
        "valid_filtered_ratio_mean": valid_ratio,
        "blockers": blockers,
        "inputs_found": {
            "index": index is not None,
            "gt": gt is not None,
            "sparse": sparse is not None,
            "ablation": ablation is not None,
            "feature_stats": feature_stats is not None,
            "feature_similarity": feature_sim is not None,
            "cost": cost is not None,
            "gap": gap is not None,
            "frozen": frozen is not None,
            "checkpoint": checkpoint is not None,
            "feature_smoke": feature_smoke is not None,
        },
        "report": report_path,
    }
    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Report:  {report_path}")
    print(f"Summary: {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
