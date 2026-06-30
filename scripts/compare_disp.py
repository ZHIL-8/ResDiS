import numpy as np
base = np.load("outputs/inference/baseline_original/000071_disp.npy")
fine = np.load("outputs/inference/fa_phaseB_best/000071_disp.npy")
diff = fine - base
print(f"Baseline: min={base.min():.3f} max={base.max():.3f} mean={base.mean():.3f}")
print(f"Finetuned: min={fine.min():.3f} max={fine.max():.3f} mean={fine.mean():.3f}")
print(f"Diff (fine-base): mean={diff.mean():.3f} std={diff.std():.3f}")
print(f"  p5={np.percentile(diff,5):.2f}  p50={np.percentile(diff,50):.2f}  p95={np.percentile(diff,95):.2f}")
print(f"  |diff|>2px: {(np.abs(diff)>2).sum()/diff.size*100:.1f}%")
print(f"  |diff|>5px: {(np.abs(diff)>5).sum()/diff.size*100:.1f}%")
print(f"  fine > base: {(diff>0).sum()/diff.size*100:.1f}%  fine < base: {(diff<0).sum()/diff.size*100:.1f}%")
