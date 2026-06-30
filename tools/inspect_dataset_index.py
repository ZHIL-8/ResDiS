import argparse
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.diagnostic_dataset import inspect_diagnostic_index


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/baseline_hourglass.yaml")
    parser.add_argument("--split", default="diagnostic_all")
    parser.add_argument("--use-all-available", action="store_true")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--output-dir", default="outputs/dataset_index_check")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    _, _, summary = inspect_diagnostic_index(
        args.config,
        split=args.split,
        use_all_available=args.use_all_available,
        max_samples=args.max_samples,
    )
    out_path = os.path.join(args.output_dir, "summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=" * 70)
    print("Dataset Index Inspection")
    print("=" * 70)
    print(f"mode:                {summary['mode']}")
    print(f"rgb files:           {summary['num_rgb_files']}")
    print(f"nir files:           {summary['num_nir_files']}")
    print(f"label files:         {summary['num_depth_or_disp_files']}")
    print(f"matched samples:     {summary['num_matched_samples']}")
    print(f"skipped samples:     {summary['num_skipped_samples']}")
    print(f"summary:             {out_path}")
    if summary["num_matched_samples"] < 70:
        print("WARNING: matched samples < 70. Check missing_files/per_scene in summary.")


if __name__ == "__main__":
    main()
