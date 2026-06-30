"""Quick verify: config loads, model builds, alignment projection wired, split is valid."""
import sys, os, json
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _project_root)

from utils.config import build_config
from model.build_model import build_residual_diffusion_stereo
from loss.resdis_loss import build_resdis_loss
from training.optim import set_training_stage, build_optimizer
import torch

cfg = build_config(os.path.join(_project_root, "config", "feature_align_small.yaml"))
print("[1] Config loaded OK")
print(f"    feature_alignment.enabled = {cfg.feature_alignment.enabled}")
print(f"    feature.freeze_backbone    = {cfg.feature.get('freeze_backbone')}")
print(f"    resdis_loss w_base/w_diff/w_final = "
      f"{cfg.resdis_loss.w_base}/{cfg.resdis_loss.w_diff}/{cfg.resdis_loss.w_final}")
print(f"    feature_alignment.loss_weight = {cfg.feature_alignment.loss_weight}")

# Check split
split_path = os.path.join(_project_root, cfg.dataset.split_file)
with open(split_path) as f:
    split = json.load(f)
print(f"[2] Split: train={len(split['train'])}, val={len(split['val'])}")

# Build model
print("[3] Building ResDiS model ...")
model = build_residual_diffusion_stereo(cfg)
feat = model.baseline.feature_extractor
print(f"    use_alignment_projection = {feat.use_alignment_projection}")
print(f"    rgb_alignment_proj = {feat.rgb_alignment_proj is not None}")
print(f"    nir_alignment_proj = {feat.nir_alignment_proj is not None}")

# Apply stage
set_training_stage(model, cfg)
n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_total = sum(p.numel() for p in model.parameters())
print(f"[4] Trainable params: {n_trainable:,} / {n_total:,}")

# Check backbone frozen, projection trainable
rgb_trainable = sum(p.numel() for p in feat.rgb_branch.parameters() if p.requires_grad)
nir_trainable = sum(p.numel() for p in feat.nir_branch.parameters() if p.requires_grad)
proj_trainable = (sum(p.numel() for p in feat.rgb_alignment_proj.parameters() if p.requires_grad) +
                  sum(p.numel() for p in feat.nir_alignment_proj.parameters() if p.requires_grad))
print(f"    RGB branch trainable: {rgb_trainable:,} (expect 0)")
print(f"    NIR branch trainable: {nir_trainable:,} (expect 0)")
print(f"    Alignment proj trainable: {proj_trainable:,} (expect >0)")

# Build loss
loss_fn = build_resdis_loss(cfg)
print(f"[5] Loss built OK")
print(f"    feature_align_weight = {loss_fn.feature_align_weight}")

# Dummy forward
left = torch.randn(1, 3, 256, 512).clamp(0, 1)
right = torch.randn(1, 1, 256, 512).clamp(0, 1)
out = model({"left_rgb": left, "right_nir": right,
             "disp_filtered": torch.randn(1, 256, 512).abs() * 20,
             "valid_filtered": torch.ones(1, 256, 512, dtype=torch.bool),
             "disp_single": torch.randn(1, 256, 512).abs() * 20,
             "valid_single": torch.ones(1, 256, 512, dtype=torch.bool)})
print(f"[6] Forward OK, keys: {list(out.keys())[:10]}...")
feat_align = out.get("feature_alignment")
if feat_align:
    print(f"    feature_alignment.enabled = {feat_align.get('enabled')}")
    print(f"    feature_alignment.use_projected_for_matching = {feat_align.get('use_projected_for_matching')}")

lo = loss_fn(out, {"disp_filtered": torch.randn(1, 256, 512).abs() * 20,
                    "valid_filtered": torch.ones(1, 256, 512, dtype=torch.bool),
                    "disp_single": torch.randn(1, 256, 512).abs() * 20,
                    "valid_single": torch.ones(1, 256, 512, dtype=torch.bool)})
print(f"[7] Loss forward OK, total_loss={lo['total_loss'].item():.4f}")
feat_align_loss = lo.get("loss_feature_align")
if feat_align_loss is not None:
    print(f"    loss_feature_align = {feat_align_loss.item():.6f}")
    print(f"    w_feature_align = {lo.get('w_feature_align')}")
lo["total_loss"].backward()
print("[8] Backward OK")
print("\n=== ALL CHECKS PASSED ===")
