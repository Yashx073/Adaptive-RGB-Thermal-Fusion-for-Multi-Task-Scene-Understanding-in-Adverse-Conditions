"""Per-frame reliability prior for quality-guided RGB/thermal fusion."""
import torch
from torch import nn
from torch.nn import functional as F


class WeatherGatePrior(nn.Module):
    def __init__(self, num_weather_classes=0):
        super().__init__()
        self.register_buffer("rgb_mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.weather_offset = None
        if num_weather_classes:
            self.weather_offset = nn.Linear(num_weather_classes + 1, 1, bias=False)
            nn.init.zeros_(self.weather_offset.weight)

    @staticmethod
    def _edge_bands(flat, dim):
        # Keep flat lines only in the contiguous bands at either outer edge.
        interior = (~flat).int().cumsum(dim=dim)
        return flat & ((interior == 0) | (interior == interior.select(dim, -1).unsqueeze(dim)))

    @classmethod
    def _detail(cls, image, weight_exposure=False):
        # Flat padding rows/columns match the corner. Exclude tiles touching them
        # so a black frame with a gray letterbox has zero usable scene detail.
        same = image == image[:, :, :1, :1]
        border = (cls._edge_bands(same.all(dim=2, keepdim=True), 3)
                  | cls._edge_bands(same.all(dim=3, keepdim=True), 2))
        valid = F.avg_pool2d(border.float(), 8) == 0
        # Pool first to reduce the influence of isolated noise, flakes and rain streaks.
        coarse = F.avg_pool2d(image, 2)
        mean = F.avg_pool2d(coarse, 4)
        variance = F.avg_pool2d(coarse.square(), 4) - mean.square()
        contrast = (variance.clamp_min(0) + 1e-8).sqrt() - 1e-4
        if weight_exposure:
            contrast = contrast * (4 * mean * (1 - mean)).clamp(0, 1)
        detail = (contrast * valid).sum(dim=(-2, -1), keepdim=True)
        count = valid.sum(dim=(-2, -1), keepdim=True)
        return detail / count.clamp_min(1)

    def forward(self, rgb, thermal, scene=None):
        # RGB is ImageNet-normalized. IR is standardized by its input format.
        rgb = (rgb.float() * self.rgb_std + self.rgb_mean).clamp(0, 1)
        luminance = .299 * rgb[:, :1] + .587 * rgb[:, 1:2] + .114 * rgb[:, 2:3]
        rgb_detail = self._detail(luminance, weight_exposure=True)
        ir_detail = self._detail(thermal.float() * .25)
        # A small floor keeps log odds finite even when both sensors are blank.
        prior = (rgb_detail + 1e-5).log() - (ir_detail + 1e-5).log()
        if self.weather_offset is not None:
            logits, visibility = scene
            context = torch.cat((logits.float().softmax(dim=1), visibility), dim=1)
            prior = prior + self.weather_offset(context).view(-1, 1, 1, 1)
        return prior
