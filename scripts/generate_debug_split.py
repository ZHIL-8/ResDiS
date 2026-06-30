"""Generate a debug 80/20 train/val split from clean_manifest for small experiments.

    python scripts/generate_debug_split.py
"""
import sys, os, json, random
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _project_root)

MANIFEST = os.path.join(_project_root, "metadata", "clean_manifest.csv")
OUT_DIR  = os.path.join(_project_root, "outputs", "feature_align_small_train", "splits")
SEED = 42

os.makedirs(OUT_DIR, exist_ok=True)

# Load manifest
all_ids = []
with open(MANIFEST) as f:
    header = f.readline().strip()
    for line in f:
        sid = line.split(",")[0].strip()
        if sid:
            all_ids.append(sid)

print(f"Manifest samples: {len(all_ids)}")
if len(all_ids) < 50:
    print("ERROR: fewer than 50 samples — cannot run experiment.")
    sys.exit(1)

# Shuffle with fixed seed
rng = random.Random(SEED)
rng.shuffle(all_ids)

n_val = max(1, int(len(all_ids) * 0.20))
val_ids = sorted(all_ids[:n_val])
train_ids = sorted(all_ids[n_val:])

print(f"Train: {len(train_ids)}, Val: {len(val_ids)}")

# Save in format expected by _load_split_file: {"train": [{"sample_id": ...}], "val": [...]}
split = {
    "split_name": "debug_feature_align_80_20",
    "seed": SEED,
    "train": [{"sample_id": sid} for sid in train_ids],
    "val":   [{"sample_id": sid} for sid in val_ids],
}
split_path = os.path.join(OUT_DIR, "debug_split.json")
with open(split_path, "w") as f:
    json.dump(split, f, indent=2)

print(f"Saved: {split_path}")
# Also dump plain lists for diagnostics
with open(os.path.join(OUT_DIR, "debug_train.txt"), "w") as f:
    f.write("\n".join(train_ids))
with open(os.path.join(OUT_DIR, "debug_val.txt"), "w") as f:
    f.write("\n".join(val_ids))
print("Done.")
