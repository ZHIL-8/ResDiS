import json
val_log = "outputs/resdis_diffusion_refiner/logs/diffusion_val_log.jsonl"
train_log = "outputs/resdis_diffusion_refiner/logs/diffusion_train_log.jsonl"

records = []
with open(val_log) as f:
    for line in f:
        records.append(json.loads(line))

# Find epochs with lowest diff_loss (best noise prediction)
best_diff = sorted(records, key=lambda r: r.get("loss_diff", 999))
teacher_key = "teacher_forced_final_epe_filtered"
# Teacher-forced final EPE is a denoising health metric, not real inference.
best_final = sorted(records, key=lambda r: r.get(teacher_key, 999))
worst_final = sorted(records, key=lambda r: r.get(teacher_key, -1), reverse=True)

print(f"=== BEST epochs (lowest {teacher_key}) ===")
for i, r in enumerate(best_final[:5]):
    print(f"  #{i+1}: Ep {r['epoch']:4d}  teacher_forced_final_epe={r[teacher_key]:.4f}  "
          f"base_epe={r['base_epe_filtered']:.4f}  diff_loss={r['loss_diff']:.4f}")

print("\n=== LOWEST diff_loss epochs ===")
for i, r in enumerate(best_diff[:5]):
    print(f"  #{i+1}: Ep {r['epoch']:4d}  diff_loss={r['loss_diff']:.6f}  "
          f"teacher_forced_final_epe={r[teacher_key]:.4f}  "
          f"base_epe={r['base_epe_filtered']:.4f}")

print("\n=== TREND (every 10 epochs) ===")
for ep in [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]:
    r = records[ep-1]
    print(f"  Ep {ep:4d}: base={r['base_epe_filtered']:.3f}  "
          f"teacher_forced_final={r[teacher_key]:.3f}  "
          f"d_gap={r[teacher_key]-r['base_epe_filtered']:+.3f}  "
          f"diff={r['loss_diff']:.4f}")

# Check diff_loss range
diff_losses = [r["loss_diff"] for r in records]
print(f"\n=== DIFF_LOSS RANGE: {min(diff_losses):.6f} ~ {max(diff_losses):.4f} ===")
print(f"  Improved by: {(max(diff_losses)-min(diff_losses))/max(diff_losses)*100:.1f}%")

# Check clip_ratio
print(f"\n  diff_clip_ratio: always ~{records[-1].get('diff_clip_ratio',0):.1e}")
print(f"  diff_abs_residual_mean: {records[-1].get('diff_abs_residual_mean',0):.4f} fp")
