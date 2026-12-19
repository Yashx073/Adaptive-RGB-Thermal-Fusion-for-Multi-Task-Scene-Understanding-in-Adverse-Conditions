"""Unified E1-E6 multi-task RGB-Thermal model.

Shares the exact same backbone capacity, FPN and detection head across E1-E6
for a fair controlled comparison. Only the fusion strategy differs.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.swin_transformer import SwinTransformerBlock

from .encoders import RGBEncoder, ThermalEncoder
from .quality_estimator import QualityEstimator
from .weather_gate import WeatherGatePrior
from .fusion import FusionFactory, _MODE_FOR_EXP
from .heads import DetectionHead, SceneConditionHead, SegmentationHead


class AdaptiveRGBTModel(nn.Module):
    def __init__(self, num_classes: int = 15, fpn_channels: int = 128,
                 backbone: str = "resnet18", experiment: str = "E6",
                 pretrained: bool = True, use_cross_attention: bool = True,
                 use_residual: bool = True, fixed_ratio: float = 0.5,
                 enable_condition_head: bool = True,
                 enable_seg_head: bool = False, shared_transformer: bool = True,
                 seg_classes=None, num_conditions=5, weather_aware=True, audited_weather=False,
                 dense_detection=False, p2=False):
        super().__init__()
        self.experiment = experiment
        self.num_classes = int(num_classes)
        self.enable_condition_head = enable_condition_head
        self.enable_seg_head = enable_seg_head

        self.rgb_encoder = RGBEncoder(backbone, pretrained, fpn_channels, p2=p2)
        self.thermal_encoder = ThermalEncoder(backbone, pretrained, fpn_channels,
                                              in_channels=1, p2=p2)
        self.quality = QualityEstimator(fpn_channels, fpn_channels, absolute_exposure=shared_transformer)
        self.weather_gate = (WeatherGatePrior(num_conditions if audited_weather and enable_condition_head else 0)
                             if weather_aware and experiment == "E6" else None)
        if weather_aware and shared_transformer and experiment == "E5":
            # Matched feature-only control: same gate and residual, no weather evidence.
            self.register_buffer("feature_only_log_prior", torch.zeros(()))
        strides = (4, 8, 16, 32) if p2 else (8, 16, 32)
        # Initialize common weights before variant-specific layers. Register in
        # historical order so optimizer parameter IDs remain valid on resume.
        detection = DetectionHead(fpn_channels, num_classes, strides=strides, dense_detection=dense_detection)
        if shared_transformer:
            heads = math.gcd(4, fpn_channels)
            context = nn.Sequential(*[
                SwinTransformerBlock(fpn_channels, heads, [4, 4], [shift, shift], mlp_ratio=2)
                for shift in (0, 2)
            ])
        self.fusion = FusionFactory(
            experiment, fpn_channels=fpn_channels,
            use_cross_attention=use_cross_attention,
            use_residual=use_residual,
            fixed_ratio=fixed_ratio, contextual=shared_transformer, levels=detection.levels)
        if shared_transformer:
            self.context = context
        self.detection = detection

        if enable_condition_head:
            self.condition = SceneConditionHead(fpn_channels, num_conditions=num_conditions)
        if enable_seg_head:
            self.seg = SegmentationHead(fpn_channels, num_classes=seg_classes or (num_classes + 1))

    def _missing_modality_zeros(self, other: torch.Tensor, channels: int):
        return torch.zeros(other.shape[0], channels, other.shape[2],
                           other.shape[3], device=other.device,
                           dtype=other.dtype)

    def forward(self, rgb: Optional[torch.Tensor],
                thermal: Optional[torch.Tensor],
                quality_override: Optional[Dict] = None, thermal_for_gate=None) -> Dict:
        # single-modality modes: fabricate zeros for the missing modality
        if rgb is None and thermal is not None:
            rgb = self._missing_modality_zeros(thermal, 3)
        if thermal is None and rgb is not None:
            thermal = self._missing_modality_zeros(rgb, 1)
        if rgb is None and thermal is None:
            raise ValueError("at least one of rgb/thermal must be provided")

        feats_r = self.rgb_encoder(rgb)
        feats_t = self.thermal_encoder(thermal)
        if quality_override is not None:
            quality = quality_override
        else:
            quality = self.quality(rgb, thermal, feats_r, feats_t)

        scene = None
        prior = getattr(self, "feature_only_log_prior", None)
        if self.weather_gate is not None:
            if self.weather_gate.weather_offset is not None:
                # Predict weather from both encoders before assigning modality weights.
                scene = self.condition({"P5": (feats_r["P5"] + feats_t["P5"]) * .5})
            prior = self.weather_gate(rgb, thermal if thermal_for_gate is None else thermal_for_gate, scene)
        fused, alphas, ratio_r, ratio_t, gate_reg = self.fusion(feats_r, feats_t, quality, prior)

        if hasattr(self, "context"):
            context = self.context(fused["P5"].permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            fused = {level: feature + F.interpolate(context, size=feature.shape[-2:], mode="nearest")
                     for level, feature in fused.items()}

        cls_list, box_list, cent_list = self.detection(fused)

        out: Dict = {
            "cls": cls_list, "box": box_list, "cent": cent_list,
            "alphas": alphas, "ratio_r": ratio_r, "ratio_t": ratio_t,
            "gate_reg": gate_reg, "quality": quality, "fused": fused,
        }
        out["sample_ratio_r"] = 100 * torch.stack([a[0].float().mean((1, 2, 3)) for a in alphas.values()]).mean(0)
        out["sample_ratio_t"] = 100 * torch.stack([a[1].float().mean((1, 2, 3)) for a in alphas.values()]).mean(0)
        if self.enable_condition_head:
            cond_logits, visibility = scene if scene is not None else self.condition(fused)
            out["cond_logits"] = cond_logits
            out["visibility"] = visibility
        if self.enable_seg_head:
            out["seg"] = self.seg(fused, rgb.shape[-2:])
        return out


def build_model(experiment: str = "E6", **kwargs) -> AdaptiveRGBTModel:
    """Convenience constructor keyed by experiment id."""
    return AdaptiveRGBTModel(experiment=experiment, **kwargs)
