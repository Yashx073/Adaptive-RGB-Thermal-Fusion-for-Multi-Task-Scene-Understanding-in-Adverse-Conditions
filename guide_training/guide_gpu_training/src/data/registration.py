"""Estimate FLIR thermal-to-RGB alignment from the image pair alone."""
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage, signal


@dataclass(frozen=True)
class Registration:
    """Scale about the letterbox center followed by translation, in input pixels."""
    scale: float = 1.
    dx: float = 0.
    dy: float = 0.

    def warp(self, image, fill):
        if self == Registration():
            return image
        x, y = (n / 2 for n in image.size)
        inv = 1 / self.scale
        inverse = (inv, 0, x - (x + self.dx) * inv, 0, inv, y - (y + self.dy) * inv)
        # Pillow's I;16 interpolation operates on bytes on older builds.
        warped = image.convert("F").transform(image.size, Image.Transform.AFFINE, inverse,
                                               Image.Resampling.BILINEAR, fillcolor=fill)
        if image.mode.startswith("I;16"):
            return Image.fromarray(np.rint(np.asarray(warped)).astype(np.uint16))
        return warped.convert(image.mode)


def _edges(image, side, scale=1.):
    # Resize the original content only. Letterbox borders create spurious matches.
    size = np.array(image.size)
    resized = np.maximum(1, np.rint(size * (scale * side / max(size))).astype(int))
    gray = image.convert("L") if image.mode == "RGB" else image.convert("F")
    pixels = np.asarray(gray.resize(tuple(resized), Image.Resampling.BILINEAR), dtype=np.float32)
    magnitude = np.hypot(ndimage.sobel(pixels, axis=0), ndimage.sobel(pixels, axis=1))
    # Limit the influence of high-contrast edges visible in only one camera.
    magnitude = np.minimum(magnitude, np.percentile(magnitude, 99.5))
    magnitude -= ndimage.gaussian_filter(magnitude, 3)
    canvas = Image.new("F", (side, side))
    canvas.paste(Image.fromarray(magnitude), tuple((side - resized) // 2))
    edges = np.asarray(canvas)
    return edges / max(float(np.sqrt((edges ** 2).sum())), 1e-8)


def estimate_registration(rgb, thermal, input_size):
    """Search for common edges under a bounded translation and field-of-view change."""
    side = 160
    reference = _edges(rgb, side)
    center = side - 1
    limit = side // 8
    window = slice(center - limit, center + limit + 1)
    best_score = 0.
    transform = Registration()
    for scale in (1., .95, .9, .85, .8, .75, 1.05, 1.1):
        moving = _edges(thermal, side, scale)
        correlation = signal.fftconvolve(reference, moving[::-1, ::-1], mode="full")[window, window]
        y, x = np.unravel_index(correlation.argmax(), correlation.shape)
        score = float(correlation[y, x])
        if score > best_score:
            best_score = score
            transform = Registration(scale, float(x - limit) * input_size / side,
                                     float(y - limit) * input_size / side)
    # Avoid an arbitrary displacement in textureless or unrelated frames.
    return transform if best_score >= .08 else Registration()
