"""Cross-modal attention & dynamic-ratio adaptive fusion modules.

All six experiments share the same backbone/FPN/head; only the fusion strategy
differs, controlled by :class:`FusionFactory`.

Modes
-----
rgb_only        -> F_r only                              (E1)
thermal_only    -> F_t only                              (E2)
concat          -> conv1x1([F_r, F_t]) per scale         (E3)
fixed_weight    -> 0.5*F_r + 0.5*F_t                     (E4)
adaptive_feature_only -> G([F_r, F_t]) -> softmax        (E5)
quality_guided  -> G(F_r, F_t, q_r, q_t) + cross-attn    (E6, core novelty)

E6 produces per-scale spatial/channel weights alpha_r, alpha_t (alpha_r +
alpha_t == 1) and a global RGB:Thermal dynamic ratio summing to 100%.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

LEVELS = ("P3", "P4", "P5")

_MODE_FOR_EXP = {
    "E1": "rgb_only",
    "E2": "thermal_only",
    "E3": "concat",
    "E4": "fixed_weight",
    "E5": "adaptive_feature_only",
    "E6": "quality_guided",
}


class _CrossModalAttn(nn.Module):
    """Lightweight channel + spatial cross-modal attention (E6 toggleable)."""

    def __init__(self, ch: int, cbam=False):
        super().__init__()
        self.cbam = cbam
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(2 * ch, ch, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, 2 * ch, kernel_size=1),
            nn.Sigmoid(),
        )
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(2 if cbam else 2 * ch, 1, kernel_size=7, padding=3),
            nn.Sigmoid(),
        )

    def forward(self, F_r: torch.Tensor, F_t: torch.Tensor):
        cat = torch.cat([F_r, F_t], dim=1)          # (B, 2C, H, W)
        if self.cbam:
            # CBAM channel attention shares the MLP across average and max pools.
            def channel_logits(pooled):
                return self.channel_attn[3](self.channel_attn[2](self.channel_attn[1](pooled)))
            weights = torch.sigmoid(channel_logits(cat.mean((2, 3), keepdim=True)) +
                                    channel_logits(cat.amax((2, 3), keepdim=True)))
            gated = cat * weights
            spatial = torch.cat((gated.mean(1, keepdim=True), gated.amax(1, keepdim=True)), dim=1)
            return (gated * self.spatial_attn(spatial)).chunk(2, dim=1)
        ca = self.channel_attn(cat)                 # (B, 2C, 1, 1)
        sa = self.spatial_attn(cat)                 # (B, 1, H, W)
        mod = ca * sa                               # (B, 2C, H, W)
        mr, mt = mod.chunk(2, dim=1)                # (B, C, H, W) each
        return F_r * mr, F_t * mt


class CrossAttention(nn.Module):
    """Each modality queries the other at the coarsest pyramid level."""
    def __init__(self, channels):
        super().__init__()
        self.query = nn.Conv2d(channels, channels, 1)
        self.key = nn.Conv2d(channels, channels, 1)
        self.value = nn.Conv2d(channels, channels, 1)
        self.scale = channels ** -0.5

    def forward(self, target, source):
        q = self.query(target).flatten(2).transpose(1, 2)
        k = self.key(source).flatten(2)
        weights = ((q @ k) * self.scale).softmax(dim=-1)
        v = self.value(source).flatten(2)
        return target + (v @ weights.transpose(1, 2)).reshape_as(target)


class _ScaleGate(nn.Module):
    """Per-scale gate producing alpha_r, alpha_t with alpha_r + alpha_t == 1."""

    def __init__(self, in_ch: int, use_quality: bool, embed_dim: int = 32):
        super().__init__()
        self.use_quality = use_quality
        self.embed_dim = embed_dim
        ch = 2 * in_ch
        if use_quality:
            ch += 2 * embed_dim
        self.conv = nn.Sequential(
            nn.Conv2d(ch, in_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, 2, kernel_size=1),     # logits for [alpha_r, alpha_t]
        )
        self.tau = nn.Parameter(torch.tensor(1.0))   # learnable temperature

    def forward(self, F_r, F_t, q_r=None, q_t=None, reliability_prior=None):
        x = torch.cat([F_r, F_t], dim=1)
        if self.use_quality:
            if q_r is None:
                q_r = torch.zeros(F_r.shape[0], self.embed_dim,
                                  device=F_r.device, dtype=F_r.dtype)
            if q_t is None:
                q_t = torch.zeros(F_t.shape[0], self.embed_dim,
                                  device=F_t.device, dtype=F_t.dtype)
            q_r_b = q_r.view(q_r.shape[0], q_r.shape[1], 1, 1).expand(
                -1, -1, F_r.shape[2], F_r.shape[3])
            q_t_b = q_t.view(q_t.shape[0], q_t.shape[1], 1, 1).expand(
                -1, -1, F_t.shape[2], F_t.shape[3])
            x = torch.cat([x, q_r_b, q_t_b], dim=1)
        logits = self.conv(x)                       # (B, 2, H, W)
        logits = logits / self.tau.clamp(min=0.1)
        if reliability_prior is not None:
            # Keep a saturated feature gate from overwhelming a failed sensor.
            local_odds = logits[:, :1].float() - logits[:, 1:].float()
            rgb_weight = torch.sigmoid(reliability_prior + 2 * torch.tanh(local_odds / 2))
            return rgb_weight, 1 - rgb_weight
        alpha = F.softmax(logits, dim=1)
        return alpha[:, 0:1], alpha[:, 1:2]         # alpha_r, alpha_t


class AdaptiveFusion(nn.Module):
    def __init__(self, mode: str = "quality_guided", fpn_channels: int = 128,
                 embed_dim: int = 32, use_cross_attention: bool = True,
                 use_residual: bool = True, fixed_ratio: float = 0.5, contextual: bool = False, levels=LEVELS):
        super().__init__()
        assert mode in ("rgb_only", "thermal_only", "concat", "fixed_weight",
                        "adaptive_feature_only", "quality_guided"), mode
        self.levels = levels
        self.mode = mode
        self.contextual = contextual and mode in ("adaptive_feature_only", "quality_guided")
        self.use_cross_attention = use_cross_attention and (mode == "quality_guided" or self.contextual)
        if self.contextual and self.use_cross_attention:
            self.attend = CrossAttention(fpn_channels)
        self.use_residual = use_residual
        self.fixed_ratio = float(fixed_ratio)
        self._last_ratio = None

        if mode == "concat":
            self.proj = nn.ModuleDict({
                lvl: nn.Conv2d(2 * fpn_channels, fpn_channels, kernel_size=1)
                for lvl in self.levels})
        if mode in ("adaptive_feature_only", "quality_guided"):
            self.gates = nn.ModuleDict({
                lvl: _ScaleGate(fpn_channels, use_quality=(mode == "quality_guided" or self.contextual),
                                embed_dim=embed_dim)
                for lvl in self.levels})
        if mode == "quality_guided" or self.contextual:
            self.cross_attn = nn.ModuleDict({
                lvl: _CrossModalAttn(fpn_channels, cbam=self.contextual) for lvl in self.levels})
            if use_residual:
                self.residual_proj = nn.ModuleDict({
                    lvl: nn.Conv2d(2 * fpn_channels, fpn_channels, kernel_size=1)
                    for lvl in self.levels})

    # ---------------------------------------------------------------- forward
    def forward(self, feats_r: Dict[str, torch.Tensor],
                feats_t: Dict[str, torch.Tensor],
                quality: Optional[Dict[str, torch.Tensor]] = None, reliability_prior=None):
        """Return (fused, alphas, ratio_r, ratio_t, gate_reg).

        alphas[level] = (alpha_r, alpha_t), each (B,1,H,W), sum to 1.
        ratio_r + ratio_t == 100.0.
        """
        quality = quality or {}
        emb_r = quality.get("emb_r")
        emb_t = quality.get("emb_t")
        fused: Dict[str, torch.Tensor] = {}
        alphas: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

        for lvl in self.levels:
            F_r = feats_r[lvl]
            F_t = feats_t[lvl]
            if self.mode == "rgb_only":
                fused[lvl] = F_r
                alphas[lvl] = (torch.ones_like(F_t[:, :1]), torch.zeros_like(F_t[:, :1]))
            elif self.mode == "thermal_only":
                fused[lvl] = F_t
                alphas[lvl] = (torch.zeros_like(F_r[:, :1]), torch.ones_like(F_r[:, :1]))
            elif self.mode == "concat":
                fused[lvl] = self.proj[lvl](torch.cat([F_r, F_t], dim=1))
                alphas[lvl] = (torch.full_like(F_r[:, :1], 0.5),
                               torch.full_like(F_r[:, :1], 0.5))
            elif self.mode == "fixed_weight":
                wr, wt = self.fixed_ratio, 1.0 - self.fixed_ratio
                fused[lvl] = wr * F_r + wt * F_t
                alphas[lvl] = (torch.full_like(F_r[:, :1], wr),
                               torch.full_like(F_r[:, :1], wt))
            elif self.mode == "adaptive_feature_only" and not self.contextual:
                ar, at = self.gates[lvl](F_r, F_t)
                fused[lvl] = ar * F_r + at * F_t
                alphas[lvl] = (ar, at)
            else:  # quality_guided (E6)
                Fr, Ft = F_r, F_t
                if self.use_cross_attention:
                    if self.contextual and lvl == "P5":
                        Fr, Ft = self.attend(F_r, F_t), self.attend(F_t, F_r)
                    Fr, Ft = self.cross_attn[lvl](Fr, Ft)
                if self.mode == "adaptive_feature_only":
                    emb_r = emb_t = None
                ar, at = self.gates[lvl](Fr, Ft, q_r=emb_r, q_t=emb_t,
                                         reliability_prior=reliability_prior)
                base = ar * Fr + at * Ft
                if self.use_residual:
                    if reliability_prior is not None:
                        # At equal reliability the projection sees its original input.
                        F_r, F_t = 2 * ar * F_r, 2 * at * F_t
                    base = base + self.residual_proj[lvl](torch.cat([F_r, F_t], dim=1))
                fused[lvl] = base
                alphas[lvl] = (ar, at)

        # global RGB:Thermal dynamic ratio (sums to 100)
        ratio_r = 0.0; ratio_t = 0.0; n = 0
        for lvl in self.levels:
            ar, at = alphas[lvl]
            ratio_r = ratio_r + ar.mean()
            ratio_t = ratio_t + at.mean()
            n += 1
        ratio_r = 100.0 * (ratio_r / n)
        ratio_t = 100.0 * (ratio_t / n)  # == 100 - ratio_r since ar+at=1
        self._last_ratio = (ratio_r.detach(), ratio_t.detach())

        gate_reg = self.gate_reg_loss(alphas)
        return fused, alphas, ratio_r, ratio_t, gate_reg

    # ---------------------------------------------------------------- reg
    def gate_reg_loss(self, alphas,
                      rgb_degraded: bool = False,
                      thermal_degraded: bool = False) -> torch.Tensor:
        """Anti-collapse + calibration regularizer for the dynamic gate."""
        eps = 1e-8
        balance = 0.0
        entropy = 0.0
        n = 0
        mean_r = 0.0; mean_t = 0.0
        for lvl in self.levels:
            ar, at = alphas[lvl]
            ar, at = ar.float(), at.float()
            balance = balance + (ar.mean() - 0.5) ** 2 + (at.mean() - 0.5) ** 2
            entropy = entropy - (ar * torch.log(ar + eps) +
                                 at * torch.log(at + eps)).mean()
            mean_r = mean_r + ar.mean()
            mean_t = mean_t + at.mean()
            n += 1
        balance = balance / n
        entropy = entropy / n
        mean_r = mean_r / n
        mean_t = mean_t / n
        loss = 0.1 * balance - 0.02 * entropy
        # corruption consistency: degraded modality should receive lower weight
        if rgb_degraded and not thermal_degraded:
            loss = loss + 0.1 * F.relu(mean_r - mean_t + 0.05)
        if thermal_degraded and not rgb_degraded:
            loss = loss + 0.1 * F.relu(mean_t - mean_r + 0.05)
        return loss

    def dynamic_ratio(self) -> Tuple[float, float]:
        """Batch-average RGB and thermal percentages from the latest forward pass."""
        if self._last_ratio is None:
            raise RuntimeError("Run fusion on an image pair before reading the ratio")
        return tuple(value.item() for value in self._last_ratio)


def FusionFactory(experiment: str, **kwargs) -> AdaptiveFusion:
    """Build the fusion module for experiment E1..E6."""
    if experiment not in _MODE_FOR_EXP:
        raise ValueError(f"unknown experiment {experiment}")
    return AdaptiveFusion(mode=_MODE_FOR_EXP[experiment], **kwargs)
