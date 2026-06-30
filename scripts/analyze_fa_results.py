import json

out = "outputs/feature_align_small_train/feature_align_small/logs"

print("=" * 75)
print(f"{'Ep':<5} {'Val EPE':<10} {'bad1%':<8} {'bad3%':<8} {'sim_pos':<9} {'sim_neg':<9} {'margin':<10} {'pos>neg':<8}")
print("-" * 75)
with open(f"{out}/baseline_val_log.jsonl") as f:
    for line in f:
        r = json.loads(line)
        print(f"{r['epoch']:<5} {r['base_epe_filtered']:<10.3f} "
              f"{r['base_bad1_filtered']:<8.1f} {r['base_bad3_filtered']:<8.1f} "
              f"{r['feature_align_sim_pos']:<9.3f} {r['feature_align_sim_neg']:<9.3f} "
              f"{r['feature_align_margin']:<10.5f} {r['feature_align_pos_gt_neg_ratio']:<8.3f}")

with open(f"{out}/baseline_val_log.jsonl") as f:
    records = [json.loads(l) for l in f]
r1 = records[0]   # epoch 1 (Phase A start)
ra = records[2]   # epoch 3 (Phase A end, after loading baseline weights)
rb = records[-1]  # epoch 10 (Phase B end)

print(f"\n=== SUMMARY ===")
print(f"Phase A:  Ep 1 → 3   EPE {r1['base_epe_filtered']:.2f} → {ra['base_epe_filtered']:.2f}")
print(f"Phase B:  Ep 3 → 10  EPE {ra['base_epe_filtered']:.2f} → {rb['base_epe_filtered']:.2f}")
print(f"Overall:  EPE {r1['base_epe_filtered']:.2f} → {rb['base_epe_filtered']:.2f}  ({r1['base_epe_filtered']-rb['base_epe_filtered']:+.2f} improvement)")

print(f"\nFeature alignment (all 10 epochs):")
print(f"  pos>neg ratio: {r1['feature_align_pos_gt_neg_ratio']:.3f} → {rb['feature_align_pos_gt_neg_ratio']:.3f} (unchanged = random)")
print(f"  sim_margin:    {r1['feature_align_margin']:.6f} → {rb['feature_align_margin']:.6f} (unchanged = zero)")

print(f"\nBest EPE: {min(r['base_epe_filtered'] for r in records):.3f} @ ep {min(records, key=lambda r: r['base_epe_filtered'])['epoch']}")
print(f"Original baseline (no projection): 0.622 px  (val log ep 66)")

# Check the train log too
print(f"\n=== TRAIN EPE (last 3 epochs) ===")
with open(f"{out}/baseline_train_log.jsonl") as f:
    for line in f:
        r = json.loads(line)
        if r['epoch'] >= 8:
            print(f"  Ep{r['epoch']}: train_epe={r['base_epe_filtered']:.3f}  "
                  f"lr={r['lr']:.2e}")
