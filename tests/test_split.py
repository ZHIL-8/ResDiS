"""Unit tests for split JSON and clean manifest.

Run from project root:
    python tests/test_split.py
"""

import sys
import os
import json
import csv

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

_passed = 0
_failed = 0


def check(cond, msg):
    global _passed, _failed
    if cond:
        _passed += 1
        print(f"  [PASS] {msg}")
    else:
        _failed += 1
        print(f"  [FAIL] {msg}")
    return cond


# ═══════════════════════════════════════════════════════
# Split file tests
# ═══════════════════════════════════════════════════════

def test_split_keys_present():
    print("\n--- Test 1: split keys present ---")
    path = os.path.join(_project_root, "splits",
                        "main_train_val_scene_temporal_gap64.json")
    if not os.path.exists(path):
        check(False, f"split file missing: {path}")
        return

    with open(path, "r") as f:
        data = json.load(f)

    for key in ("train", "val", "ignored", "scenes", "split_name", "gap_frames"):
        check(key in data, f"'{key}' present")


def test_no_overlap():
    print("\n--- Test 2: no overlap between sets ---")
    path = os.path.join(_project_root, "splits",
                        "main_train_val_scene_temporal_gap64.json")
    if not os.path.exists(path):
        check(False, f"split file missing: {path}")
        return

    with open(path, "r") as f:
        data = json.load(f)

    train_ids = {s["sample_id"] for s in data["train"]}
    val_ids = {s["sample_id"] for s in data["val"]}
    ignored_ids = {s["sample_id"] for s in data["ignored"]}

    check(len(train_ids & val_ids) == 0, "train & val: 0 overlap")
    check(len(train_ids & ignored_ids) == 0, "train & ignored: 0 overlap")
    check(len(val_ids & ignored_ids) == 0, "val & ignored: 0 overlap")


def test_each_scene_has_both():
    print("\n--- Test 3: each scene has train and val ---")
    path = os.path.join(_project_root, "splits",
                        "main_train_val_scene_temporal_gap64.json")
    if not os.path.exists(path):
        check(False, f"split file missing: {path}")
        return

    with open(path, "r") as f:
        data = json.load(f)

    train_scenes = {s["scene_id"] for s in data["train"]}
    val_scenes = {s["scene_id"] for s in data["val"]}

    all_scenes = train_scenes | val_scenes
    for sid in sorted(all_scenes):
        has_train = sid in train_scenes
        has_val = sid in val_scenes
        check(has_train and has_val,
              f"scene '{sid}': train={has_train}, val={has_val}")

    check(len(all_scenes) >= 1, f"at least 1 scene (got {len(all_scenes)})")


def test_val_ratio():
    print("\n--- Test 4: val ratio ~10% ---")
    path = os.path.join(_project_root, "splits",
                        "main_train_val_scene_temporal_gap64.json")
    if not os.path.exists(path):
        check(False, f"split file missing: {path}")
        return

    with open(path, "r") as f:
        data = json.load(f)

    n_train = len(data["train"])
    n_val = len(data["val"])
    n_ignored = len(data["ignored"])
    total = n_train + n_val + n_ignored
    ratio = n_val / total * 100 if total else 0

    # Allow wide range due to gap effect on small datasets
    check(0.1 < ratio < 30.0,
          f"val ratio in (0.1%, 30%): {ratio:.1f}% "
          f"({n_val}/{total})")

    # Per-scene
    for sid, info in data["scenes"].items():
        scene_total = info["total"]
        scene_val = info["val"]
        scene_ratio = scene_val / scene_total * 100 if scene_total else 0
        check(0.1 < scene_ratio < 30.0,
              f"[{sid}] val ratio in (0.1%, 30%): {scene_ratio:.1f}% "
              f"({scene_val}/{scene_total})")


def test_sample_id_format():
    print("\n--- Test 5: sample_id format ---")
    path = os.path.join(_project_root, "splits",
                        "main_train_val_scene_temporal_gap64.json")
    if not os.path.exists(path):
        check(False, f"split file missing: {path}")
        return

    with open(path, "r") as f:
        data = json.load(f)

    for label, entries in [("train", data["train"]), ("val", data["val"]),
                            ("ignored", data["ignored"])]:
        for s in entries[:3]:  # spot-check first 3
            check("scene_id" in s, f"[{label}] scene_id in entry")
            check("sample_id" in s, f"[{label}] sample_id in entry")
            check("/" in s["sample_id"],
                  f"[{label}] sample_id contains '/' ({s['sample_id']})")


# ═══════════════════════════════════════════════════════
# Manifest tests
# ═══════════════════════════════════════════════════════

def test_manifest_readable():
    print("\n--- Test 6: manifest readable ---")
    path = os.path.join(_project_root, "metadata", "clean_manifest.csv")
    if not os.path.exists(path):
        check(False, f"manifest missing: {path}")
        return

    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    check(len(rows) > 0, f"{len(rows)} samples in manifest")


def test_manifest_sample_ids_unique():
    print("\n--- Test 7: manifest sample_ids unique ---")
    path = os.path.join(_project_root, "metadata", "clean_manifest.csv")
    if not os.path.exists(path):
        check(False, f"manifest missing: {path}")
        return

    ids = []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ids.append(row["sample_id"])

    check(len(ids) == len(set(ids)),
          f"all {len(ids)} IDs unique (dupes={len(ids)-len(set(ids))})")


def test_manifest_fields():
    print("\n--- Test 8: manifest required fields ---")
    path = os.path.join(_project_root, "metadata", "clean_manifest.csv")
    if not os.path.exists(path):
        check(False, f"manifest missing: {path}")
        return

    required = [
        "sample_id", "scene_id", "frame_id",
        "left_rgb_path", "right_nir_path", "label_path",
        "valid_filtered_ratio", "valid_single_ratio",
        "disp_filtered_min", "disp_filtered_max",
        "disp_filtered_mean", "disp_filtered_p95",
        "image_height", "image_width",
    ]
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames
        for key in required:
            check(key in header, f"column '{key}' present")


def test_manifest_paths_exist():
    print("\n--- Test 9: manifest paths exist (spot-check) ---")
    path = os.path.join(_project_root, "metadata", "clean_manifest.csv")
    if not os.path.exists(path):
        check(False, f"manifest missing: {path}")
        return

    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Spot-check first 3 and last 3
    indices = [0, 1, 2, -3, -2, -1]
    for i in indices:
        row = rows[i]
        lp = row.get("left_rgb_path", "")
        rp = row.get("right_nir_path", "")
        lbp = row.get("label_path", "")
        check(os.path.exists(lp), f"[{row['sample_id']}] left exists")
        check(os.path.exists(rp), f"[{row['sample_id']}] right exists")
        check(os.path.exists(lbp), f"[{row['sample_id']}] label exists")


def test_manifest_valid_ratios():
    print("\n--- Test 10: manifest valid_ratio range ---")
    path = os.path.join(_project_root, "metadata", "clean_manifest.csv")
    if not os.path.exists(path):
        check(False, f"manifest missing: {path}")
        return

    ratios = []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            r = float(row["valid_filtered_ratio"])
            ratios.append(r)

    check(all(0.0 <= r <= 1.0 for r in ratios),
          f"all {len(ratios)} valid_ratios in [0,1]")
    check(min(ratios) > 0.001,
          f"min valid_ratio={min(ratios):.4f} > 0.001")
    check(max(ratios) <= 1.0,
          f"max valid_ratio={max(ratios):.4f} <= 1.0")


# ═══════════════════════════════════════════════════════
# Cross-consistency: split vs manifest
# ═══════════════════════════════════════════════════════

def test_split_in_manifest():
    print("\n--- Test 11: all split IDs in manifest ---")
    manifest_path = os.path.join(_project_root, "metadata", "clean_manifest.csv")
    split_path = os.path.join(_project_root, "splits",
                               "main_train_val_scene_temporal_gap64.json")
    if not os.path.exists(manifest_path) or not os.path.exists(split_path):
        check(False, "missing files")
        return

    with open(manifest_path, "r") as f:
        manifest_ids = {row["sample_id"] for row in csv.DictReader(f)}

    with open(split_path, "r") as f:
        split_data = json.load(f)

    all_split_ids = set()
    for key in ("train", "val", "ignored"):
        for s in split_data[key]:
            all_split_ids.add(s["sample_id"])

    missing = all_split_ids - manifest_ids
    check(len(missing) == 0,
          f"0 split IDs missing from manifest (got {len(missing)})")

    extra = manifest_ids - all_split_ids
    check(len(extra) == 0,
          f"0 manifest IDs missing from split (got {len(extra)})")


# ═══════════════════════════════════════════════════════
# Runner
# ═══════════════════════════════════════════════════════

def main():
    print("=" * 55)
    print("Split & Manifest — Unit Tests")
    print("=" * 55)

    test_split_keys_present()
    test_no_overlap()
    test_each_scene_has_both()
    test_val_ratio()
    test_sample_id_format()
    test_manifest_readable()
    test_manifest_sample_ids_unique()
    test_manifest_fields()
    test_manifest_paths_exist()
    test_manifest_valid_ratios()
    test_split_in_manifest()

    total = _passed + _failed
    print(f"\n{'=' * 55}")
    print(f"Results: {_passed}/{total} passed")
    if _failed:
        print(f"         {_failed} FAILED")
        sys.exit(1)
    else:
        print("All tests passed.")
        sys.exit(0)


if __name__ == "__main__":
    main()
