"""Reproducible controlled adverse-condition / degradation transform suite.

Deterministic given (corruption, severity). Produces verifiable synthetic
scene-condition labels used to supervise/validate the Context/Condition Head:
    clear_day, low_light_night, rgb_adverse_fog_blur, thermal_degraded, both_degraded

Severity levels: low / medium / high.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter, ImageDraw

SEVERITY_LEVELS = ("low", "medium", "high")
CONDITIONS = ("clear_day", "low_light_night", "rgb_adverse_fog_blur",
              "thermal_degraded", "both_degraded")

RGB_WEATHER_EFFECTS = ("darkness", "fog", "rain", "snow", "smoke", "dust")
RGB_CORRUPTIONS = (*RGB_WEATHER_EFFECTS, "blur", "noise", "contrast_drop", "blackout")
_THERMAL_CORRUPTIONS = ("contrast_compress", "blur", "sensor_noise", "saturate_invert", "dropout")


def _severity_index(severity: str) -> int:
    if severity not in SEVERITY_LEVELS:
        raise ValueError(f"severity must be one of {SEVERITY_LEVELS}, got {severity}")
    return SEVERITY_LEVELS.index(severity)


def _to_float(im: Image.Image):
    """Convert PIL image to float [0,1] numpy array (H,W,C) or (H,W)."""
    mode = im.mode
    if mode.startswith("I;16"):
        arr = np.asarray(im, dtype=np.float64) / 65535.0
    else:
        arr = np.asarray(im, dtype=np.float64) / 255.0
    if arr.ndim == 2:
        arr = arr[..., None]
    return arr, mode


def _from_float(arr: np.ndarray, mode: str) -> Image.Image:
    arr = np.clip(arr, 0.0, 1.0)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]  # (H,W) grayscale
    if mode.startswith("I;16"):
        return Image.fromarray((arr * 65535.0).round().astype(np.uint16))
    if arr.ndim == 2:
        return Image.fromarray((arr * 255.0).round().astype(np.uint8))
    out = (arr * 255.0).round().astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def _darkness(arr, sev_idx):
    factors = (0.70, 0.40, 0.15)
    return arr * factors[sev_idx]


def _fog(arr, sev_idx):
    trans = (0.80, 0.50, 0.20)
    white = np.ones_like(arr)
    return arr * trans[sev_idx] + white * (1.0 - trans[sev_idx])


def _rain(arr, sev_idx, rng):
    n_streaks = (15, 35, 60)[sev_idx]
    h, w = arr.shape[:2]
    # A rain veil reduces scene contrast underneath the bright streaks.
    transmission = (.9, .7, .45)[sev_idx]
    out = arr * transmission + .7 * (1 - transmission)
    for _ in range(n_streaks):
        x = rng.integers(0, w)
        y = rng.integers(0, h)
        length = rng.integers(10, 40)
        for k in range(length):
            yy = min(h - 1, y + k)
            xx = min(w - 1, x + k // 3)
            out[yy, xx] = 1.0  # bright streak
    return out


def _snow(arr, sev_idx, rng):
    height, width = arr.shape[:2]
    transmission = (.85, .65, .4)[sev_idx]
    veiled = arr * transmission + (1 - transmission)
    flakes = Image.new("L", (width, height))
    draw = ImageDraw.Draw(flakes)
    radius = max(1, round(min(height, width) / 400))
    count = max(1, int(height * width * (.002, .005, .01)[sev_idx] / radius**2))
    for x, y in zip(rng.integers(width, size=count), rng.integers(height, size=count)):
        draw.ellipse((x, y, x + radius, y + radius), fill=255)
    return np.where(np.asarray(flakes)[..., None] > 0, 1., veiled)


def _gaussian_blur_pil(im, sev_idx):
    radius = (1.0, 2.0, 3.5)[sev_idx]
    return im.filter(ImageFilter.GaussianBlur(radius=radius))


def _gaussian_noise(arr, sev_idx, rng):
    std = (0.02, 0.05, 0.10)[sev_idx]
    noise = rng.normal(0.0, std, size=arr.shape).astype(np.float64)
    return arr + noise


def _contrast_drop(arr, sev_idx):
    factor = (0.80, 0.50, 0.20)[sev_idx]
    mean = arr.mean(axis=(0, 1), keepdims=True)
    return mean + (arr - mean) * factor


def _thermal_contrast_compress(arr, sev_idx):
    factor = (0.85, 0.60, 0.35)[sev_idx]
    mean = arr.mean(axis=(0, 1), keepdims=True)
    return mean + (arr - mean) * factor


def _thermal_sensor_noise(arr, sev_idx, rng):
    std = (0.01, 0.03, 0.07)[sev_idx]
    return arr + rng.normal(0.0, std, size=arr.shape).astype(np.float64)


def _thermal_saturate_invert(arr, sev_idx, rng):
    # Clip a fraction of dynamic range and optionally invert.
    out = arr.copy()
    if sev_idx >= 1:
        lo = np.percentile(out, 5)
        hi = np.percentile(out, 95)
        out = np.clip(out, lo, hi)
        out = (out - lo) / max(hi - lo, 1e-6)
    if sev_idx == 2 and rng.random() < 0.5:
        out = 1.0 - out
    return out


def _condition_label(rgb_corr, th_corr):
    if rgb_corr is None and th_corr is None:
        return "clear_day"
    rgb_only = rgb_corr is not None and th_corr is None
    th_only = th_corr is not None and rgb_corr is None
    if th_only:
        return "thermal_degraded"
    if rgb_only:
        if rgb_corr == "darkness":
            return "low_light_night"
        return "rgb_adverse_fog_blur"
    # both degraded
    return "both_degraded"


def corrupt_rgb(im: Image.Image, corruption: Optional[str], severity: str,
                seed: int = 0) -> Tuple[Image.Image, str]:
    """Apply a deterministic RGB corruption. Returns (corrupted_image, condition_hint)."""
    if corruption is None or corruption == "none":
        return im, "clear_day"
    if corruption not in RGB_CORRUPTIONS:
        raise ValueError(f"unknown RGB corruption {corruption}")
    sev_idx = _severity_index(severity)
    rng = np.random.default_rng(seed)
    mode = im.mode
    arr, _ = _to_float(im)
    if corruption == "darkness":
        arr = _darkness(arr, sev_idx)
    elif corruption == "fog":
        arr = _fog(arr, sev_idx)
    elif corruption == "rain":
        arr = _rain(arr, sev_idx, rng)
    elif corruption == "snow":
        arr = _snow(arr, sev_idx, rng)
    elif corruption in ("smoke", "dust"):
        transmission = (.8, .55, .3)[sev_idx]
        tint = (.70, .53, .32) if corruption == "dust" and arr.shape[-1] == 3 else .50
        arr = arr * transmission + np.asarray(tint) * (1 - transmission)
    elif corruption == "blur":
        im2 = _gaussian_blur_pil(im, sev_idx)
        arr, _ = _to_float(im2)
    elif corruption == "noise":
        arr = _gaussian_noise(arr, sev_idx, rng)
    elif corruption == "contrast_drop":
        arr = _contrast_drop(arr, sev_idx)
    elif corruption == "blackout":
        arr = np.zeros_like(arr)
    cond = "low_light_night" if corruption == "darkness" else "rgb_adverse_fog_blur"
    return _from_float(arr, mode), cond


def corrupt_thermal(im: Image.Image, corruption: Optional[str], severity: str,
                    seed: int = 0) -> Tuple[Image.Image, str]:
    if corruption is None or corruption == "none":
        return im, "clear_day"
    if corruption not in _THERMAL_CORRUPTIONS:
        raise ValueError(f"unknown thermal corruption {corruption}")
    sev_idx = _severity_index(severity)
    rng = np.random.default_rng(seed + 1)
    mode = im.mode
    arr, _ = _to_float(im)
    if corruption == "contrast_compress":
        arr = _thermal_contrast_compress(arr, sev_idx)
    elif corruption == "blur":
        from scipy.ndimage import gaussian_filter
        arr = gaussian_filter(arr, sigma=((1.0, 2.0, 3.5)[sev_idx],) * 2 + (0,))
    elif corruption == "sensor_noise":
        arr = _thermal_sensor_noise(arr, sev_idx, rng)
    elif corruption == "saturate_invert":
        arr = _thermal_saturate_invert(arr, sev_idx, rng)
    elif corruption == "dropout":
        arr = np.zeros_like(arr)
    return _from_float(arr, mode), "thermal_degraded"


def corrupt_sample(sample: Dict, rgb_corruption: Optional[str] = None,
                   th_corruption: Optional[str] = None, severity: str = "medium",
                   seed: int = 0) -> Dict:
    """Return a copy of sample with corrupted images and synthetic scene_condition."""
    import copy
    out = copy.deepcopy(sample)
    rgb = out.get("rgb")
    thermal = out.get("thermal")
    cond_rgb = "clear_day"
    cond_th = "clear_day"
    if rgb is not None and rgb_corruption not in (None, "none"):
        rgb, cond_rgb = corrupt_rgb(rgb, rgb_corruption, severity, seed)
        out["rgb"] = rgb
    if thermal is not None and th_corruption not in (None, "none"):
        thermal, cond_th = corrupt_thermal(thermal, th_corruption, severity, seed)
        out["thermal"] = thermal
    out["scene_condition"] = _condition_label(
        None if rgb_corruption in (None, "none") else rgb_corruption,
        None if th_corruption in (None, "none") else th_corruption)
    out["corruption_rgb"] = rgb_corruption or "none"
    out["corruption_thermal"] = th_corruption or "none"
    out["corruption_severity"] = severity
    return out


def severity_params(severity: str) -> Dict[str, float]:
    sev_idx = _severity_index(severity)
    return {"level": sev_idx, "name": severity}
