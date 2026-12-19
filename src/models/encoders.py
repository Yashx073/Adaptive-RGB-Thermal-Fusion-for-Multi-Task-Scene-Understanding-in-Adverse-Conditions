"""Dual-stream feature encoders with a shared FPN ({P3, P4, P5}).

Both encoders expose the exact same backbone capacity and FPN so E1-E6 run a
fair controlled comparison. RGBEncoder: 3-channel pretrained backbone.
ThermalEncoder: 1-channel input natively (conv1 initialized from the mean of
the pretrained RGB conv1 weights) or 3-channel replication (configurable).
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    resnet18,
    resnet34,
    resnet50,
    ResNet50_Weights,
    ResNet18_Weights,
    ResNet34_Weights,
)

_BACKBONES = {"resnet18": resnet18, "resnet34": resnet34, "resnet50": resnet50}
_WEIGHTS = {"resnet18": ResNet18_Weights.IMAGENET1K_V1,
            "resnet34": ResNet34_Weights.IMAGENET1K_V1,
            "resnet50": ResNet50_Weights.IMAGENET1K_V2}

# stage -> output stride: layer2=1/8 (P3), layer3=1/16 (P4), layer4=1/32 (P5)
_STAGE_TO_FPN = {"layer2": "P3", "layer3": "P4", "layer4": "P5"}


class _ResNetBackbone(nn.Module):
    def __init__(self, name: str, pretrained: bool, in_channels: int = 3):
        super().__init__()
        if name not in _BACKBONES:
            raise ValueError(f"unsupported backbone {name}")
        fn = _BACKBONES[name]
        weights = _WEIGHTS[name] if pretrained else None
        net = fn(weights=weights)
        self.conv1 = net.conv1
        self.bn1 = net.bn1
        self.relu = net.relu
        self.maxpool = net.maxpool
        self.layer1 = net.layer1  # 1/4
        self.layer2 = net.layer2  # 1/8  -> P3
        self.layer3 = net.layer3  # 1/16 -> P4
        self.layer4 = net.layer4  # 1/32 -> P5
        if in_channels == 1:
            # Initialize single-channel conv1 from the mean of the pretrained
            # RGB conv1 filters so the thermal branch starts from a meaningful
            # filter bank rather than random noise.
            with torch.no_grad():
                w = self.conv1.weight.detach().clone()  # [64, 3, 7, 7]
                new = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3,
                                bias=False)
                new.weight.copy_(w.mean(dim=1, keepdim=True))
            self.conv1 = new
        self.in_channels = in_channels
        # feature channels per FPN level
        self.out_channels = {
            f"P{i}": layer[-1].conv2.out_channels * layer[-1].expansion
            for i, layer in enumerate((self.layer1, self.layer2, self.layer3, self.layer4), 2)
        }

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        l1 = self.layer1(x)   # 1/4  P2
        l2 = self.layer2(l1)  # 1/8  P3
        l3 = self.layer3(l2)  # 1/16 P4
        l4 = self.layer4(l3)  # 1/32 P5
        return {"P2": l1, "P3": l2, "P4": l3, "P5": l4}


class _FPN(nn.Module):
    """Top-down FPN producing P3, P4, P5 at a common channel width."""

    def __init__(self, in_channels: Dict[str, int], out_channels: int = 128, p2=False):
        super().__init__()
        if p2:
            self.lateral_p2 = nn.Conv2d(in_channels["P2"], out_channels, kernel_size=1)
            self.smooth_p2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.lateral_p5 = nn.Conv2d(in_channels["P5"], out_channels, kernel_size=1)
        self.lateral_p4 = nn.Conv2d(in_channels["P4"], out_channels, kernel_size=1)
        self.lateral_p3 = nn.Conv2d(in_channels["P3"], out_channels, kernel_size=1)
        self.smooth_p5 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.smooth_p4 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.smooth_p3 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, feats: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        p5 = self.lateral_p5(feats["P5"])
        p4 = self.lateral_p4(feats["P4"]) + F.interpolate(p5, size=feats["P4"].shape[-2:],
                                                          mode="nearest")
        p3 = self.lateral_p3(feats["P3"]) + F.interpolate(p4, size=feats["P3"].shape[-2:],
                                                          mode="nearest")
        levels = {
            "P3": self.smooth_p3(p3),
            "P4": self.smooth_p4(p4),
            "P5": self.smooth_p5(p5),
        }
        if hasattr(self, "lateral_p2"):
            lateral = self.lateral_p2(feats["P2"])
            levels["P2"] = self.smooth_p2(lateral + F.interpolate(p3, size=lateral.shape[-2:], mode="nearest"))
        return levels


class RGBEncoder(nn.Module):
    def __init__(self, backbone: str = "resnet18", pretrained: bool = True,
                 fpn_channels: int = 128, p2=False):
        super().__init__()
        self.backbone = _ResNetBackbone(backbone, pretrained, in_channels=3)
        self.fpn = _FPN(self.backbone.out_channels, fpn_channels, p2)
        self.out_channels = {k: fpn_channels for k in self.backbone.out_channels if p2 or k != "P2"}

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.fpn(self.backbone(x))


class ThermalEncoder(nn.Module):
    def __init__(self, backbone: str = "resnet18", pretrained: bool = True,
                 fpn_channels: int = 128, in_channels: int = 1, p2=False):
        super().__init__()
        self.backbone = _ResNetBackbone(backbone, pretrained, in_channels=in_channels)
        self.fpn = _FPN(self.backbone.out_channels, fpn_channels, p2)
        self.out_channels = {k: fpn_channels for k in self.backbone.out_channels if p2 or k != "P2"}
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.fpn(self.backbone(x))
