"""Cross-modal ResNet34 FPN feature extractor with shared conv and dual BN."""

import copy
import os
import sys

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from feature.weight_loader import load_resnet34_state_dict


def _norm2d(channels, norm="groupnorm", groups=8):
    if norm == "batchnorm":
        return nn.BatchNorm2d(channels)
    if norm == "groupnorm":
        groups = min(groups, channels)
        while channels % groups != 0 and groups > 1:
            groups -= 1
        return nn.GroupNorm(groups, channels)
    raise ValueError(f"Unsupported norm: {norm}")


class DualBNBasicBlock(nn.Module):
    """ResNet BasicBlock with shared convolutions and modality-specific BN."""

    expansion = 1

    def __init__(self, block):
        super().__init__()
        self.conv1 = block.conv1
        self.bn1_rgb = copy.deepcopy(block.bn1)
        self.bn1_nir = copy.deepcopy(block.bn1)
        self.relu = block.relu
        self.conv2 = block.conv2
        self.bn2_rgb = copy.deepcopy(block.bn2)
        self.bn2_nir = copy.deepcopy(block.bn2)
        self.downsample = None
        if block.downsample is not None:
            modules = list(block.downsample.children())
            self.downsample_conv = modules[0]
            self.downsample_bn_rgb = copy.deepcopy(modules[1])
            self.downsample_bn_nir = copy.deepcopy(modules[1])
            self.downsample = True
        else:
            self.downsample_conv = None
            self.downsample_bn_rgb = None
            self.downsample_bn_nir = None
        self.stride = block.stride

    def _bn(self, name, modality):
        if modality == "rgb":
            return getattr(self, f"{name}_rgb")
        if modality == "nir":
            return getattr(self, f"{name}_nir")
        raise ValueError(f"Unknown modality '{modality}'")

    def forward(self, x, modality):
        identity = x
        out = self.conv1(x)
        out = self._bn("bn1", modality)(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self._bn("bn2", modality)(out)
        if self.downsample is not None:
            identity = self.downsample_conv(x)
            identity = self._bn("downsample_bn", modality)(identity)
        out = out + identity
        out = self.relu(out)
        return out


class DualBNLayer(nn.Module):
    """Sequential wrapper that passes modality into each block."""

    def __init__(self, layer):
        super().__init__()
        self.blocks = nn.ModuleList([DualBNBasicBlock(block) for block in layer])

    def forward(self, x, modality):
        for block in self.blocks:
            x = block(x, modality)
        return x


class StereoFPNFusion(nn.Module):
    """Lightweight FPN fusion from 1/4, 1/8, and 1/16 ResNet features."""

    def __init__(self, c1=64, c2=128, c3=256, out_channels=128,
                 norm="groupnorm", upsample_mode="bilinear"):
        super().__init__()
        self.upsample_mode = upsample_mode
        self.lateral1 = nn.Conv2d(c1, out_channels, kernel_size=1)
        self.lateral2 = nn.Conv2d(c2, out_channels, kernel_size=1)
        self.lateral3 = nn.Conv2d(c3, out_channels, kernel_size=1)
        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels * 3, out_channels, kernel_size=3, padding=1, bias=False),
            _norm2d(out_channels, norm=norm),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            _norm2d(out_channels, norm=norm),
            nn.ReLU(inplace=True),
        )
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, feat_1_4, feat_1_8, feat_1_16):
        p1 = self.lateral1(feat_1_4)
        p2 = F.interpolate(
            self.lateral2(feat_1_8), size=p1.shape[-2:],
            mode=self.upsample_mode, align_corners=False if self.upsample_mode == "bilinear" else None,
        )
        p3 = F.interpolate(
            self.lateral3(feat_1_16), size=p1.shape[-2:],
            mode=self.upsample_mode, align_corners=False if self.upsample_mode == "bilinear" else None,
        )
        return self.fusion(torch.cat([p1, p2, p3], dim=1))


class _Projection(nn.Module):
    def __init__(self, in_channels, out_channels, norm="groupnorm", groups=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            _norm2d(out_channels, norm=norm, groups=groups),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=1),
        )
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.net(x)


class CrossModalAlignmentHead(nn.Module):
    """Projection, L2 normalization, and lightweight cross-modal gating."""

    def __init__(self, in_channels, align_channels, use_l2_norm=True,
                 use_channel_gate=True, use_spatial_gate=True,
                 share_projection=False, groups=8, gate_init=0.0):
        super().__init__()
        self.use_l2_norm = bool(use_l2_norm)
        self.use_channel_gate = bool(use_channel_gate)
        self.use_spatial_gate = bool(use_spatial_gate)
        self.share_projection = bool(share_projection)
        self.rgb_projection = _Projection(in_channels, align_channels, groups=groups)
        self.nir_projection = (
            self.rgb_projection if self.share_projection
            else _Projection(in_channels, align_channels, groups=groups)
        )
        hidden = max(align_channels // 4, 8)
        self.channel_mlp = nn.Sequential(
            nn.Linear(align_channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, align_channels),
        )
        self.spatial_gate = nn.Conv2d(4, 1, kernel_size=3, padding=1)
        self.alpha = nn.Parameter(torch.tensor(float(gate_init)))
        self.beta = nn.Parameter(torch.tensor(float(gate_init)))
        nn.init.zeros_(self.channel_mlp[-1].weight)
        nn.init.zeros_(self.channel_mlp[-1].bias)
        nn.init.zeros_(self.spatial_gate.weight)
        nn.init.zeros_(self.spatial_gate.bias)

    def _safe_norm(self, x):
        if not self.use_l2_norm:
            return x
        return F.normalize(x, p=2, dim=1, eps=1e-6)

    def forward(self, rgb_feature, nir_feature):
        rgb = self._safe_norm(self.rgb_projection(rgb_feature))
        nir = self._safe_norm(self.nir_projection(nir_feature))
        if self.use_channel_gate:
            rgb_gap = F.adaptive_avg_pool2d(rgb, 1).flatten(1)
            nir_gap = F.adaptive_avg_pool2d(nir, 1).flatten(1)
            gate_rgb = torch.sigmoid(self.channel_mlp(nir_gap)).view(nir.shape[0], -1, 1, 1)
            gate_nir = torch.sigmoid(self.channel_mlp(rgb_gap)).view(rgb.shape[0], -1, 1, 1)
            rgb = rgb + self.alpha * rgb * gate_rgb
            nir = nir + self.alpha * nir * gate_nir
        if self.use_spatial_gate:
            spatial_input = torch.cat([
                rgb.mean(dim=1, keepdim=True),
                nir.mean(dim=1, keepdim=True),
                rgb.amax(dim=1, keepdim=True),
                nir.amax(dim=1, keepdim=True),
            ], dim=1)
            gate = torch.sigmoid(self.spatial_gate(spatial_input))
            rgb = rgb * (1.0 + self.beta * gate)
            nir = nir * (1.0 + self.beta * gate)
        rgb = self._safe_norm(rgb)
        nir = self._safe_norm(nir)
        return rgb, nir, {
            "enabled": True,
            "F_L_projected": rgb,
            "F_R_projected": nir,
            "rgb_aligned": rgb,
            "nir_aligned": nir,
            "channel_gate_enabled": self.use_channel_gate,
            "spatial_gate_enabled": self.use_spatial_gate,
            "alpha": float(self.alpha.detach().cpu()),
            "beta": float(self.beta.detach().cpu()),
        }


class RGBNIRCrossModalFeatureExtractorV2(nn.Module):
    """Shared-conv dual-BN ResNet34 + FPN + cross-modal alignment head."""

    def __init__(self, weight_path, fpn_channels=128, align_channels=128,
                 gwc_groups=8, use_layer4=False, share_fpn=True,
                 fpn_norm="groupnorm", fpn_upsample_mode="bilinear",
                 alignment_enabled=True, alignment_use_l2=True,
                 share_projection=False, use_channel_gate=True,
                 use_spatial_gate=True, gate_init=0.0,
                 use_projected_for_matching=True, debug=False):
        super().__init__()
        if align_channels % gwc_groups != 0:
            raise ValueError(
                f"align_channels ({align_channels}) must be divisible by gwc_groups ({gwc_groups})"
            )
        self.debug = debug
        self.use_layer4 = bool(use_layer4)
        self.share_fpn = bool(share_fpn)
        self.alignment_enabled = bool(alignment_enabled)
        self.use_projected_for_matching = bool(use_projected_for_matching)
        self.align_channels = int(align_channels)
        self.fpn_channels = int(fpn_channels)
        self.gwc_groups = int(gwc_groups)
        backbone = torchvision.models.resnet34(weights=None)
        state_dict = load_resnet34_state_dict(weight_path)
        missing, unexpected = backbone.load_state_dict(state_dict, strict=False)
        non_fc_missing = [key for key in missing if not key.startswith("fc.")]
        if non_fc_missing:
            raise RuntimeError(f"Unexpected missing pretrained keys: {non_fc_missing}")
        if unexpected:
            print(f"[CrossModalV2] unexpected pretrained keys: {unexpected[:5]}")

        self.rgb_conv1 = backbone.conv1
        self.rgb_bn1 = copy.deepcopy(backbone.bn1)
        self.nir_conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.nir_conv1.weight.data.copy_(backbone.conv1.weight.data.mean(dim=1, keepdim=True))
        self.nir_bn1 = copy.deepcopy(backbone.bn1)
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = DualBNLayer(backbone.layer1)
        self.layer2 = DualBNLayer(backbone.layer2)
        self.layer3 = DualBNLayer(backbone.layer3)
        self.layer4 = DualBNLayer(backbone.layer4) if self.use_layer4 else None
        self.rgb_fpn = StereoFPNFusion(64, 128, 256, fpn_channels, fpn_norm, fpn_upsample_mode)
        self.nir_fpn = self.rgb_fpn if self.share_fpn else StereoFPNFusion(
            64, 128, 256, fpn_channels, fpn_norm, fpn_upsample_mode
        )
        self.alignment_head = CrossModalAlignmentHead(
            fpn_channels, align_channels, use_l2_norm=alignment_use_l2,
            use_channel_gate=use_channel_gate, use_spatial_gate=use_spatial_gate,
            share_projection=share_projection, groups=gwc_groups,
            gate_init=gate_init,
        ) if self.alignment_enabled else None
        self.last_features = {}
        print("[CrossModalV2] RGB/NIR specific stems + shared conv dual BN + FPN")
        print(f"  fpn_channels={fpn_channels}, align_channels={align_channels}, share_fpn={share_fpn}")
        print(f"  alignment={alignment_enabled}, channel_gate={use_channel_gate}, spatial_gate={use_spatial_gate}")

    def _stem(self, x, modality):
        if modality == "rgb":
            x = self.rgb_conv1(x)
            x = self.rgb_bn1(x)
        elif modality == "nir":
            x = self.nir_conv1(x)
            x = self.nir_bn1(x)
        else:
            raise ValueError(f"Unknown modality '{modality}'")
        x = self.relu(x)
        return self.maxpool(x)

    def _multi(self, x, modality):
        stem = self._stem(x, modality)
        feat_1_4 = self.layer1(stem, modality)
        feat_1_8 = self.layer2(feat_1_4, modality)
        feat_1_16 = self.layer3(feat_1_8, modality)
        return stem, {"1/4": feat_1_4, "1/8": feat_1_8, "1/16": feat_1_16}

    def forward(self, left_rgb, right_nir):
        assert left_rgb.dim() == 4 and left_rgb.shape[1] == 3
        assert right_nir.dim() == 4 and right_nir.shape[1] == 1
        rgb_stem, rgb_multi = self._multi(left_rgb, "rgb")
        nir_stem, nir_multi = self._multi(right_nir, "nir")
        rgb_fpn = self.rgb_fpn(rgb_multi["1/4"], rgb_multi["1/8"], rgb_multi["1/16"])
        nir_fpn = self.nir_fpn(nir_multi["1/4"], nir_multi["1/8"], nir_multi["1/16"])
        self.last_features = {
            "rgb_pre_align": rgb_fpn,
            "nir_pre_align": nir_fpn,
            "rgb_multi": rgb_multi,
            "nir_multi": nir_multi,
            "debug": {
                "rgb_stem": rgb_stem,
                "nir_stem": nir_stem,
                "rgb_fpn": rgb_fpn,
                "nir_fpn": nir_fpn,
            },
        }
        return rgb_fpn, nir_fpn

    def get_alignment_features(self, F_L, F_R):
        if self.alignment_head is None:
            self.last_features["rgb_aligned"] = F_L
            self.last_features["nir_aligned"] = F_R
            return F_L, F_R, {
                "enabled": False,
                "use_projected_for_matching": False,
            }
        rgb_aligned, nir_aligned, meta = self.alignment_head(F_L, F_R)
        self.last_features["rgb_aligned"] = rgb_aligned
        self.last_features["nir_aligned"] = nir_aligned
        self.last_features["debug"]["rgb_aligned"] = rgb_aligned
        self.last_features["debug"]["nir_aligned"] = nir_aligned
        meta.update({
            "use_projected_for_matching": self.use_projected_for_matching,
            "rgb_pre_align": F_L,
            "nir_pre_align": F_R,
            "rgb_multi": self.last_features.get("rgb_multi", {}),
            "nir_multi": self.last_features.get("nir_multi", {}),
        })
        return rgb_aligned, nir_aligned, meta

    def nir_conv1_expected_from_rgb_mean(self):
        return self.rgb_conv1.weight.detach().mean(dim=1, keepdim=True)


CrossModalResNet34FPNDualBN = RGBNIRCrossModalFeatureExtractorV2
