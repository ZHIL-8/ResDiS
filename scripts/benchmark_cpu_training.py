import time, torch, sys, os
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _project_root)
from utils.config import build_config
from model.build_model import build_residual_diffusion_stereo
from training.optim import set_training_stage
cfg = build_config(os.path.join(_project_root, "config", "feature_align_small.yaml"))
m = build_residual_diffusion_stereo(cfg)
set_training_stage(m, cfg)
m.train()
n = sum(p.numel() for p in m.parameters() if p.requires_grad)
print(f"Trainable params: {n:,}")
x = {"left_rgb": torch.randn(2,3,256,512).clamp(0,1),
     "right_nir": torch.randn(2,1,256,512).clamp(0,1),
     "disp_filtered": torch.randn(2,256,512).abs()*20,
     "valid_filtered": torch.ones(2,256,512,dtype=torch.bool),
     "disp_single": torch.randn(2,256,512).abs()*20,
     "valid_single": torch.ones(2,256,512,dtype=torch.bool)}
for _ in range(3):
    out = m(x); out["disp_pred"].sum().backward()
t0 = time.time()
for _ in range(5):
    m.zero_grad()
    out = m(x); out["disp_pred"].sum().backward()
dt = (time.time()-t0)/5
print(f"Per batch (bs=2, 256x512) fwd+bwd: {dt:.1f}s")
n_batches = 60 // 2  # train samples / batch_size
print(f"Batches/epoch: {n_batches}, steps/epoch: {n_batches // 4} (grad_accum=4)")
print(f"Time/epoch: ~{n_batches*dt/60:.0f} min")
print(f"3 epochs: ~{3*n_batches*dt/60:.0f} min")
print(f"10 epochs: ~{10*n_batches*dt/60:.0f} min")
