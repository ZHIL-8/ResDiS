"""Optional visualization utilities for training (off by default).

Set cfg.experiment.save_visualization=True and configure
cfg.train.visualization_interval to enable.

    from training.visualization import save_epoch_visualization

    save_epoch_visualization(model, batch, metrics, out_dir, epoch, cfg)
"""

import sys
import os

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import cv2
import numpy as np
import torch


# ════════════════════════════════════════════════════════════
# Low-level save helpers
# ════════════════════════════════════════════════════════════

def _to_np(t):
    """Safe tensor -> numpy, always detach + cpu."""
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().numpy()
    return t


def _save_heatmap(arr_2d, path, vmin=None, vmax=None):
    if vmin is None:
        vmin, vmax = arr_2d.min(), arr_2d.max()
    if vmax - vmin < 1e-8:
        norm = np.zeros_like(arr_2d, dtype=np.uint8)
    else:
        norm = ((np.clip(arr_2d, vmin, vmax) - vmin) /
                (vmax - vmin) * 255).astype(np.uint8)
    cv2.imwrite(path, cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO))


def _save_image(arr_3ch_hwc, path):
    if arr_3ch_hwc.dtype != np.uint8:
        arr_3ch_hwc = (np.clip(arr_3ch_hwc, 0, 1) * 255).astype(np.uint8)
    if arr_3ch_hwc.shape[2] == 3:
        arr_3ch_hwc = cv2.cvtColor(arr_3ch_hwc, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, arr_3ch_hwc)


# ════════════════════════════════════════════════════════════
# Epoch visualization
# ════════════════════════════════════════════════════════════

def save_epoch_visualization(model, batch, loss_out, out_dir, epoch, cfg):
    """Save visualizations for up to 2 samples in a batch.

    Only runs if cfg.experiment.save_visualization=True.
    Safe to call in baseline mode (no d_final).

    Args:
        model:    ResidualDiffusionStereo.
        batch:    dict from DataLoader (already on device).
        loss_out: dict from ResDiSLoss.forward.
        out_dir:  base output directory.
        epoch:    current epoch.
        cfg:      ConfigDict.
    """
    save_viz = cfg.get("experiment", {}).get("save_visualization", False)
    viz_interval = cfg.get("train", {}).get("visualization_interval", 0)
    if not save_viz or viz_interval <= 0:
        return
    if epoch % viz_interval != 0:
        return

    epoch_dir = os.path.join(
        out_dir,
        cfg.get("experiment", {}).get("visualization_dir", "visualizations"),
        f"epoch_{epoch:04d}")
    os.makedirs(epoch_dir, exist_ok=True)

    # Forward to get model outputs (no_grad)
    stage = cfg.train.stage
    model.eval()
    with torch.no_grad():
        out = model(batch)

    left = batch.get("left_rgb", batch.get("left_rgb_rect"))
    right = batch.get("right_nir", batch.get("right_nir_rect"))
    disp_gt = batch.get("disp_filtered", batch.get("disp_filtered_rect"))
    valid_gt = batch.get("valid_filtered", batch.get("valid_filtered_mask"))

    d0 = out.get("d0")
    d_final = out.get("d_final")

    n_vis = min(2, len(batch.get("sample_id", [])))
    for si in range(n_vis):
        stem = batch["sample_id"][si] if "sample_id" in batch else f"sample_{si}"
        sub = os.path.join(epoch_dir, stem)
        os.makedirs(sub, exist_ok=True)

        # RGB / NIR
        if left is not None:
            _save_image(_to_np(left[si].permute(1, 2, 0)),
                        os.path.join(sub, "left_rgb.png"))
        if right is not None:
            r3 = right[si].repeat(3, 1, 1) if right[si].shape[0] == 1 else right[si]
            _save_image(_to_np(r3.permute(1, 2, 0)),
                        os.path.join(sub, "right_nir.png"))

        # GT
        if disp_gt is not None:
            _save_heatmap(_to_np(disp_gt[si]),
                          os.path.join(sub, "disp_filtered_gt.png"),
                          vmin=0, vmax=30)

        # d0
        if d0 is not None:
            _save_heatmap(_to_np(d0[si]),
                          os.path.join(sub, "d0.png"),
                          vmin=0, vmax=30)

        # d_final (may not exist in baseline mode)
        if d_final is not None:
            _save_heatmap(_to_np(d_final[si]),
                          os.path.join(sub, "d_final.png"),
                          vmin=0, vmax=30)

        # Error maps
        if d0 is not None and disp_gt is not None:
            err = (_to_np(d0[si]) - _to_np(disp_gt[si]))
            err = np.abs(err)
            if valid_gt is not None:
                err[~_to_np(valid_gt[si])] = 0
            _save_heatmap(err, os.path.join(sub, "error_d0.png"),
                          vmin=0, vmax=5)

        if d_final is not None and disp_gt is not None:
            err = (_to_np(d_final[si]) - _to_np(disp_gt[si]))
            err = np.abs(err)
            if valid_gt is not None:
                err[~_to_np(valid_gt[si])] = 0
            _save_heatmap(err, os.path.join(sub, "error_d_final.png"),
                          vmin=0, vmax=5)

        # Diffusion internals (from refiner sub-dict)
        ref = out.get("refiner", {})
        for key, vrange in [("residual_pred_low", (-8, 8)),
                             ("x0", (-1, 1)),
                             ("eps_pred", None)]:
            t = ref.get(key)
            if t is not None and t.dim() >= 3:
                arr = _to_np(t[si])
                if arr.ndim == 3 and arr.shape[0] == 1:
                    arr = arr[0]
                _save_heatmap(arr, os.path.join(sub, f"{key}.png"),
                              vmin=vrange[0] if vrange else None,
                              vmax=vrange[1] if vrange else None)

    model.train()


# ════════════════════════════════════════════════════════════
# Logging helpers
# ════════════════════════════════════════════════════════════

def log_to_tensorboard(writer, metrics, global_step, prefix="train"):
    """Write scalars to TensorBoard (optional — writer may be None)."""
    if writer is None:
        return
    for k, v in metrics.items():
        if isinstance(v, (int, float)):
            writer.add_scalar(f"{prefix}/{k}", v, global_step)


def log_lr(writer, optimizer, global_step):
    """Log current learning rates."""
    if writer is None:
        return
    for i, pg in enumerate(optimizer.param_groups):
        writer.add_scalar(f"lr/group_{i}", pg["lr"], global_step)


# ════════════════════════════════════════════════════════════
# Loss curve plotting
# ════════════════════════════════════════════════════════════

def plot_loss_curves(log_dir, prefix, out_dir):
    """Plot loss + EPE curves from JSONL log files.

    Reads {log_dir}/{prefix}_train_log.jsonl and
    {log_dir}/{prefix}_val_log.jsonl, saves a PNG to out_dir.

    Args:
        log_dir:  path to logs/ directory.
        prefix:   "baseline" / "diffusion" / "joint".
        out_dir:  path to save the plot PNG.
    """
    import json
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("[plot_loss_curves] matplotlib not available — skipping.")
        return

    def _load(path):
        records = []
        if not os.path.exists(path):
            return records
        with open(path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    train_records = _load(os.path.join(log_dir, f"{prefix}_train_log.jsonl"))
    val_records = _load(os.path.join(log_dir, f"{prefix}_val_log.jsonl"))

    if not train_records:
        return

    train_epochs = [r["epoch"] for r in train_records]
    val_epochs = [r["epoch"] for r in val_records]

    # Determine which metrics to plot
    train_loss_key = "train_loss" if "train_loss" in train_records[0] else "total_loss"
    val_loss_key = "total_loss"

    # 4 subplots: loss, EPE, lr, grad_norm
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Training curves — {prefix}", fontsize=14)

    # --- Loss ---
    ax = axes[0, 0]
    ax.plot(train_epochs, [r.get(train_loss_key, float('nan')) for r in train_records],
            'b-', alpha=0.7, linewidth=1, label='train')
    if val_records:
        ax.plot(val_epochs, [r.get(val_loss_key, float('nan')) for r in val_records],
                'r-o', markersize=3, linewidth=1.5, label='val')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Total Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- EPE ---
    ax = axes[0, 1]
    epe_keys = [k for k in train_records[0].keys()
                if k.endswith('_epe_filtered')]
    colors = ['tab:blue', 'tab:orange', 'tab:green']
    for i, key in enumerate(epe_keys[:3]):
        label = key.replace('_', ' ').replace('epe', 'EPE')
        ax.plot(train_epochs, [r.get(key, float('nan')) for r in train_records],
                color=colors[i % len(colors)], alpha=0.7, linewidth=1,
                label=f'train {label}')
    if val_records:
        for i, key in enumerate(epe_keys[:3]):
            label = key.replace('_', ' ').replace('epe', 'EPE')
            ax.plot(val_epochs, [r.get(key, float('nan')) for r in val_records],
                    'o', color=colors[i % len(colors)], markersize=3,
                    label=f'val {label}')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('EPE (px)')
    ax.set_title('End-Point Error')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # --- LR ---
    ax = axes[1, 0]
    if "lr" in train_records[0]:
        ax.plot(train_epochs, [r["lr"] for r in train_records], 'g-', linewidth=1.5)
        ax.set_yscale('log')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Learning Rate')
        ax.set_title('LR Schedule')
        ax.grid(True, alpha=0.3)

    # --- Grad Norm ---
    ax = axes[1, 1]
    gn_key = "train_grad_norm"
    if gn_key in train_records[0]:
        ax.plot(train_epochs, [r.get(gn_key, float('nan')) for r in train_records],
                'purple', alpha=0.7, linewidth=1)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Grad Norm')
        ax.set_title('Gradient Norm')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(out_dir, f"{prefix}_loss_curves.png")
    plt.savefig(path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"[plot] Loss curves saved: {path}")


def plot_loss_curves_after_epoch(log_dir, prefix, out_dir, epoch):
    """Plot loss curves after each epoch (throttled to not slow training).

    Only plots every 5 epochs + first epoch + last epoch to avoid
    I/O overhead on every single epoch.
    """
    if epoch in (1, 2, 3) or epoch % 5 == 0:
        plot_loss_curves(log_dir, prefix, out_dir)


# ════════════════════════════════════════════════════════════
# Self-test (minimal)
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import tempfile

    print("=" * 55)
    print("Visualization — Self Test")
    print("=" * 55)

    passed = 0
    failed = 0

    def check(cond, msg):
        global passed, failed
        if cond:
            passed += 1
            print(f"  [PASS] {msg}")
        else:
            failed += 1
            print(f"  [FAIL] {msg}")

    # Test the helpers directly
    with tempfile.TemporaryDirectory() as tmp:
        arr = np.random.rand(64, 128).astype(np.float32) * 30
        _save_heatmap(arr, os.path.join(tmp, "test.png"), vmin=0, vmax=30)
        check(os.path.exists(os.path.join(tmp, "test.png")),
              "heatmap saved")

        img = np.random.rand(64, 128, 3).astype(np.float32)
        _save_image(img, os.path.join(tmp, "test_img.png"))
        check(os.path.exists(os.path.join(tmp, "test_img.png")),
              "image saved")

        check(_to_np(torch.tensor([1.0, 2.0])).tolist() == [1.0, 2.0],
              "_to_np works")

        # log_to_tensorboard with None writer -> no crash
        log_to_tensorboard(None, {"loss": 1.0}, 0)
        check(True, "log_to_tensorboard(None) no crash")

    total = passed + failed
    print(f"\n{'=' * 55}")
    print(f"Results: {passed}/{total} passed")
    if failed:
        print(f"         {failed} FAILED")
    else:
        print("Visualization utilities: All tests passed.")
    print("=" * 55)
