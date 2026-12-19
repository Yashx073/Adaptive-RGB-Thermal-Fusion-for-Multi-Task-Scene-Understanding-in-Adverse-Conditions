"""Synchronized geometric + modality-specific photometric transforms.

All geometric operations (letterbox resize, horizontal flip) are applied
identically to RGB, thermal and bounding boxes so alignment is preserved.
Photometric augmentations are modality-specific: RGB jitter/blur/noise never
touches thermal and vice versa.

Thermal photometric runs in the float domain so 16-bit TIFF source precision
is preserved.

Normalization
-------------
- RGB: /255 then ImageNet mean/std.
- Thermal TIFF scales by 65535 and uses the FLIR training statistics.
  Display-range 8-bit images scale by 255 and use mean 0.5 and std 0.25.
  Legacy checkpoint evaluation uses FLIR training statistics for both formats.
"""
from __future__ import annotations

import random
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps

from .registration import estimate_registration

RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)


def _resize(image: Image.Image, size: Tuple[int, int], resample: Image.Resampling):
    if image.size == size:
        return image
    if image.mode.startswith("I;16") and resample == Image.Resampling.BILINEAR:
        # Pillow 10 cannot interpolate I;16 directly. Mode I holds every
        # sensor count in a signed 32-bit pixel until interpolation finishes.
        wide = Image.fromarray(np.asarray(image, dtype=np.int32))
        resized = wide.resize(size, resample)
        return Image.fromarray(np.asarray(resized, dtype=np.uint16))
    return image.resize(size, resample)


def letterbox(image: Image.Image, size: int,
              fill: Tuple[int, int, int] = (114, 114, 114), resample=Image.Resampling.BILINEAR):
    """Resize preserving aspect ratio with padding. Returns (img, scale, pad_x, pad_y)."""
    w, h = image.size
    scale = min(size / w, size / h)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = _resize(image, (new_w, new_h), resample)
    canvas = Image.new(resized.mode, (size, size), fill)
    pad_x = (size - new_w) // 2
    pad_y = (size - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))
    return canvas, scale, pad_x, pad_y


def _scale_boxes(boxes, scale, pad_x, pad_y, out_w, out_h):
    if not boxes:
        return boxes
    out = []
    for b in boxes:
        x1, y1, x2, y2 = b
        nx1 = x1 * scale + pad_x
        ny1 = y1 * scale + pad_y
        nx2 = x2 * scale + pad_x
        ny2 = y2 * scale + pad_y
        out.append([max(0, min(out_w, nx1)), max(0, min(out_h, ny1)),
                    max(0, min(out_w, nx2)), max(0, min(out_h, ny2))])
    return out


def _flip_boxes(boxes, width):
    out = []
    for b in boxes:
        x1, y1, x2, y2 = b
        out.append([max(0, width - x2), y1, max(0, width - x1), y2])
    return out


def _pil_to_float_hw(im: Image.Image) -> np.ndarray:
    """PIL image -> float [0,1] (H,W). Preserves 16-bit via /65535 for I;16."""
    mode = im.mode
    if mode.startswith("I;16"):
        arr = np.asarray(im, dtype=np.float64) / 65535.0
    else:
        arr = np.asarray(im, dtype=np.float64) / 255.0
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr


class TransformPipeline:
    def __init__(self, input_size: int = 512, split: str = "train",
                 thermal_mean: float = 0.5, thermal_std: float = 0.2,
                 hflip_prob: float = 0.5, seed: Optional[int] = None,
                 thermal_normalization: str = "by_bit_depth", include_gate_thermal: bool = False,
                 align_flir=False, geometric=False):
        self.align_flir = align_flir
        self.geometric = geometric and split == "train"
        self.thermal_normalization = thermal_normalization
        self.include_gate_thermal = include_gate_thermal
        self.input_size = int(input_size)
        self.split = split
        self.thermal_mean = float(thermal_mean)
        self.thermal_std = float(thermal_std)
        self.hflip_prob = float(hflip_prob) if split == "train" else 0.0
        self._rng = random.Random(seed) if seed is not None else random

    def _to_tensor_rgb(self, im: Image.Image) -> torch.Tensor:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        arr = (arr - np.array(RGB_MEAN, dtype=np.float32)) / np.array(RGB_STD, dtype=np.float32)
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    def _to_tensor_thermal(self, im, display_range=False) -> torch.Tensor:
        """im may be a PIL image or a float [0,1] (H,W) numpy array."""
        if isinstance(im, np.ndarray):
            arr = np.asarray(im, dtype=np.float32)
        else:
            arr = _pil_to_float_hw(im).astype(np.float32)
        if arr.ndim == 3:
            arr = arr[..., 0]
        mean, std = (0.5, 0.25) if display_range else (self.thermal_mean, self.thermal_std)
        arr = (arr - mean) / std
        arr = np.clip(arr, -5.0, 5.0)
        return torch.from_numpy(arr).unsqueeze(0).contiguous()

    def __call__(self, sample: Dict) -> Dict:
        rng = self._rng
        worker = torch.utils.data.get_worker_info()
        if worker is not None and not hasattr(self, "_worker_initialized"):
            self._rng = rng = random.Random(self._rng.getrandbits(64) + worker.id)
            self._worker_initialized = True
        rgb = sample.get("rgb")
        thermal = sample.get("thermal")
        boxes = [list(b) for b in sample.get("boxes_xyxy", [])]

        registration = None
        if self.align_flir and sample.get("dataset") == "flir" and rgb is not None and thermal is not None:
            registration = estimate_registration(rgb, thermal, self.input_size)
            sample["registration"] = registration
        # Both streams end in RGB coordinates. Registration never reads annotations.
        if rgb is not None:
            rgb, scale, pad_x, pad_y = letterbox(rgb, self.input_size,
                                                 fill=(114, 114, 114))
        is_display_image = thermal is not None and not thermal.mode.startswith("I;16")
        display_range = is_display_image and self.thermal_normalization == "by_bit_depth"
        if thermal is not None:
            fill = 128 if display_range else 114
            if registration is not None and not is_display_image:
                fill = round(65535 * self.thermal_mean)
            thermal, th_scale, th_x, th_y = letterbox(thermal, self.input_size, fill=fill)
            if registration is not None:
                thermal = registration.warp(thermal, fill)
            if rgb is None:
                scale, pad_x, pad_y = th_scale, th_x, th_y
        mask = sample.get("mask")
        if mask is not None:
            mask, *_ = letterbox(mask, self.input_size, fill=255, resample=Image.Resampling.NEAREST)
        if boxes:
            boxes = _scale_boxes(boxes, scale, pad_x, pad_y, self.input_size, self.input_size)

        if self.geometric:
            # Sample one zoom/crop or zoom/pad for the entire pair and mask.
            side = self.input_size
            new_side = round(side * rng.uniform(.85, 1.25))
            offset = side - new_side
            dx, dy = (rng.randint(min(0, offset), max(0, offset)) for _ in range(2))

            def zoom(image, background, interpolation=Image.Resampling.BILINEAR):
                resized = _resize(image, (new_side, new_side), interpolation)
                canvas = Image.new(resized.mode, (side, side), background)
                canvas.paste(resized, (dx, dy))
                return canvas

            if rgb is not None:
                rgb = zoom(rgb, (114, 114, 114))
            if thermal is not None:
                thermal = zoom(thermal, fill)
            if mask is not None:
                mask = zoom(mask, 255, Image.Resampling.NEAREST)
            scaled = _scale_boxes(boxes, new_side / side, dx, dy, side, side)
            keep = [i for i, (x1, y1, x2, y2) in enumerate(scaled) if x2 > x1 and y2 > y1]
            sample["labels"] = [sample["labels"][i] for i in keep]
            boxes = [scaled[i] for i in keep]
            sample["has_boxes"] = bool(boxes)

        # ---- random horizontal flip (train only, synchronized) ----
        do_flip = (self.split == "train") and (self._rng.random() < self.hflip_prob)
        if do_flip:
            if rgb is not None:
                rgb = ImageOps.mirror(rgb)
            if thermal is not None and isinstance(thermal, Image.Image):
                thermal = ImageOps.mirror(thermal)
            boxes = _flip_boxes(boxes, self.input_size)

        if mask is not None:
            mask = ImageOps.mirror(mask) if do_flip else mask
            sample["mask"] = torch.from_numpy(np.array(mask, dtype=np.int64))

        # ---- photometric: modality-specific (train only) ----
        if self.split == "train" and sample.get("weather") is None and not sample.get("simulated_weather"):
            rgb = _rgb_photometric(rng, rgb)
            thermal = _thermal_photometric(rng, thermal)

        # ---- to tensors ----
        if rgb is not None:
            sample["rgb"] = self._to_tensor_rgb(rgb)
        if thermal is not None:
            sample["thermal"] = self._to_tensor_thermal(thermal, display_range)
            if self.include_gate_thermal:
                # Legacy encoders can clip 8-bit IR using narrow 16-bit training stats.
                sample["thermal_for_gate"] = (self._to_tensor_thermal(thermal, is_display_image)
                                              if display_range != is_display_image else sample["thermal"])
        sample["boxes"] = torch.tensor(boxes, dtype=torch.float32) if boxes \
            else torch.zeros((0, 4), dtype=torch.float32)
        sample["labels"] = torch.tensor(sample.get("labels", []), dtype=torch.int64)
        return sample


def _rgb_photometric(rng: random.Random, im: Optional[Image.Image]):
    if im is None:
        return None
    if rng.random() < 0.5:
        im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 1.5)))
    if rng.random() < 0.5:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32)
        arr = np.clip(arr * rng.uniform(0.7, 1.3), 0, 255).astype(np.uint8)
        im = Image.fromarray(arr, "RGB")
    if rng.random() < 0.3:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32)
        noise = np.random.default_rng(rng.getrandbits(64)).normal(0, 8, arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        im = Image.fromarray(arr, "RGB")
    return im


def _thermal_photometric(rng: random.Random, im):
    """im: PIL image (any mode) or None. Returns float [0,1] (H,W) numpy or None."""
    if im is None:
        return None
    if not isinstance(im, Image.Image):
        return im  # already float array (e.g. from a previous call)
    arr = _pil_to_float_hw(im)  # float [0,1] (H,W), 16-bit preserved
    if rng.random() < 0.5:
        from scipy.ndimage import gaussian_filter
        arr = gaussian_filter(arr, sigma=rng.uniform(0.5, 1.5))
    if rng.random() < 0.5:
        mean = float(arr.mean())
        arr = np.clip(mean + (arr - mean) * rng.uniform(0.6, 1.4), 0.0, 1.0)
    return arr.astype(np.float32)
