import torch
import torch.nn as nn
import torch.nn.functional as F


class ResNet34FusionBranch(nn.Module):
    """Single ResNet34 fusion branch.

    Pipeline:
        x → conv1 → bn1 → relu → maxpool → layer1 → feat1  [B,  64, H/4, W/4]
                                           → layer2 → feat2  [B, 128, H/8, W/8]
        feat2_up = bilinear upsample to feat1 spatial size
        fused    = concat(feat1, feat2_up)                  [B, 192, H/4, W/4]
        out      = projection(fused)                        [B,  64, H/4, W/4]
        return L2_normalize(out, dim=1)
    """

    def __init__(self, backbone: nn.Module):
        super().__init__()
        # Borrow layers from the backbone (shared references, not clones).
        # backbone is expected to be a torchvision.models.resnet.ResNet
        # (or any module with these named children).
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2

        # Fusion: 64 (layer1) + 128 (layer2_upsampled) = 192 → 64
        self.projection = nn.Conv2d(192, 64, kernel_size=3, padding=1)

    def forward(self, x, return_intermediates=False):
        # --- ResNet34 trunk ---
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        feat1 = self.layer1(x)                        # [B,  64, H/4, W/4]
        feat2 = self.layer2(feat1)                     # [B, 128, H/8, W/8]

        # --- Fusion ---
        feat2_up = F.interpolate(feat2, size=feat1.shape[2:],
                                 mode='bilinear', align_corners=False)

        fused = torch.cat([feat1, feat2_up], dim=1)    # [B, 192, H/4, W/4]
        out = self.projection(fused)                    # [B,  64, H/4, W/4]
        out = F.normalize(out, p=2, dim=1)              # channel-wise L2 norm

        assert out.dim() == 4, f"Expected 4-D output, got {out.dim()}-D"

        if return_intermediates:
            return out, feat1, feat2
        return out