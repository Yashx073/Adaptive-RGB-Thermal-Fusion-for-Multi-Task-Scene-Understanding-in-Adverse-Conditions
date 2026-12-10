"""Context & Modality Quality Estimator.

Computes explicit, differentiable per-modality quality descriptors q_r (RGB) and
q_t (thermal) from both raw inputs and multi-scale features, then maps them to
learned reliability embeddings and human-readable scalar reliability scores
rel_r, rel_t in [0, 1].

All descriptor computation is pure torch so gradients flow back to the inputs
and the encoders (AGENTS.md: explicit, differentiable quality descriptors).
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_grayscale(x: torch.Tensor) -> torch.Tensor:
    # x: (B, C, H, W) in [0,1]-ish; returns (B, 1, H, W)
    if x.shape[1] == 1:
        return x
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


class _FixedKernels(nn.Module):
    """Laplacian + Sobel filters as fixed conv2d kernels (differentiable w.r.t. input)."""

    def __init__(self):
        super().__init__()
        lap = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32)
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = sobel_x.t()
        self.register_buffer("lap", lap.view(1, 1, 3, 3))
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

    def laplacian(self, gray: torch.Tensor) -> torch.Tensor:
        return F.conv2d(gray, self.lap, padding=1)

    def sobel(self, gray: torch.Tensor) -> torch.Tensor:
        gx = F.conv2d(gray, self.sobel_x, padding=1)
        gy = F.conv2d(gray, self.sobel_y, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-8)


class QualityEstimator(nn.Module):
    def __init__(self, rgb_feat_ch: int = 128, thermal_feat_ch: int = 128,
                 embed_dim: int = 32, absolute_exposure=False):
        super().__init__()
        self.absolute_exposure = absolute_exposure
        self.kernels = _FixedKernels()
        self.raw_dim = 7  # descriptors per modality (see _raw_quality)
        feat_dim = 6      # mean/std over P3,P4,P5

        self.mlp_r = nn.Sequential(
            nn.Linear(self.raw_dim + feat_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(inplace=True),
        )
        self.mlp_t = nn.Sequential(
            nn.Linear(self.raw_dim + feat_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(inplace=True),
        )
        self.rel_r = nn.Linear(embed_dim, 1)
        self.rel_t = nn.Linear(embed_dim, 1)

    # ---------------------------------------------------------------- raw
    def _raw_quality(self, x: torch.Tensor, modality: str) -> torch.Tensor:
        """Return (B, raw_dim) differentiable quality descriptors from raw input."""
        b = x.shape[0]
        gray = _to_grayscale(x)  # (B,1,H,W)
        # normalize to [0,1] proxy for exposure ratios
        mn = gray.amin(dim=(1, 2, 3), keepdim=True)
        mx = gray.amax(dim=(1, 2, 3), keepdim=True)
        rng = mx - mn + 1e-6
        gray_n = (gray - mn) / rng

        if modality == "rgb" and self.absolute_exposure:
            # Undo input normalization so global darkening remains observable.
            mean = x.new_tensor([.485, .456, .406]).view(1, 3, 1, 1)
            std = x.new_tensor([.229, .224, .225]).view(1, 3, 1, 1)
            gray_n = _to_grayscale(x * std + mean).clamp(0, 1)

        lum_mean = gray_n.mean(dim=(1, 2, 3))          # (B,)
        lum_std = gray_n.std(dim=(1, 2, 3))
        under_ratio = (gray_n < 0.05).float().mean(dim=(1, 2, 3))
        over_ratio = (gray_n > 0.95).float().mean(dim=(1, 2, 3))
        lap = self.kernels.laplacian(gray_n)
        lap_sharp = lap.std(dim=(1, 2, 3))
        sobel = self.kernels.sobel(gray_n)
        sobel_mag = sobel.mean(dim=(1, 2, 3))
        # local contrast proxy: std of grayscale
        contrast = gray_n.std(dim=(1, 2, 3))
        return torch.stack([lum_mean, lum_std, under_ratio, over_ratio,
                            lap_sharp, sobel_mag, contrast], dim=1)  # (B,7)

    def _feat_quality(self, feats: Dict[str, torch.Tensor]) -> torch.Tensor:
        parts = []
        for level in ("P3", "P4", "P5"):
            f = feats[level]
            parts.append(f.mean(dim=(1, 2, 3)))
            parts.append(f.std(dim=(1, 2, 3)))
        return torch.stack(parts, dim=1)  # (B,6)

    # ---------------------------------------------------------------- forward
    def forward(self, rgb: torch.Tensor, thermal: torch.Tensor,
                feats_r: Dict[str, torch.Tensor],
                feats_t: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        q_r_raw = self._raw_quality(rgb, "rgb")
        q_t_raw = self._raw_quality(thermal, "thermal")
        q_r = torch.cat([q_r_raw, self._feat_quality(feats_r)], dim=1)  # (B,13)
        q_t = torch.cat([q_t_raw, self._feat_quality(feats_t)], dim=1)

        emb_r = self.mlp_r(q_r)   # (B, embed)
        emb_t = self.mlp_t(q_t)
        rel_r = torch.sigmoid(self.rel_r(emb_r)).squeeze(-1)  # (B,) in [0,1]
        rel_t = torch.sigmoid(self.rel_t(emb_t)).squeeze(-1)

        return {
            "q_r": q_r, "q_t": q_t,
            "emb_r": emb_r, "emb_t": emb_t,
            "rel_r": rel_r, "rel_t": rel_t,
        }
