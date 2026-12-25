"""Color-space, resize and device helpers for Pixel Art Studio."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

NUM_COLORS_OPTIONS = ("256", "128", "64", "48")


def srgb_u8_to_linear(rgb_u8: np.ndarray) -> np.ndarray:
    rgb01 = rgb_u8.astype(np.float64) / 255.0
    return np.where(
        rgb01 <= 0.04045,
        rgb01 / 12.92,
        ((rgb01 + 0.055) / 1.055) ** 2.4,
    )


def srgb_u8_to_oklab(rgb_u8: np.ndarray) -> np.ndarray:
    # Oklab (not CIELAB) because its a/b axes stay closer to perceptually
    # uniform hue/chroma across the whole lightness range, which matters
    # both for matching (a linear-RGB or even a naive Lab distance can rate
    # a hue-shifted chip "closer" than an actual near-hue one) and for
    # k-means, where a centroid is literally an average position in this
    # space -- a space where equal steps look like equal steps gives
    # centroids that better represent "the color halfway between".
    lin = srgb_u8_to_linear(rgb_u8)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]

    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_, m_, s_ = np.cbrt(l), np.cbrt(m), np.cbrt(s)

    lightness = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack([lightness, a, b_], axis=-1)


def resolve_target_size(source_size: tuple[int, int], width: int, height: int) -> tuple[int, int]:
    sw, sh = source_size
    if width <= 0 and height <= 0:
        return sw, sh
    if width > 0 and height > 0:
        return width, height
    if width > 0:
        return width, max(1, round(sh * width / sw))
    return max(1, round(sw * height / sh)), height


def resize_pixel_art(img: Image.Image, target: tuple[int, int], resample_down) -> Image.Image:
    """Resize a low-res pixel grid to an arbitrary size without wrecking it.

    Raw NEAREST is only faithful at integer multiples of the pixel grid;
    at fractional factors some pixels come out one screen-pixel wider
    than their neighbors, which reads as a warped, uneven grid. Instead:
    NEAREST up to the ceiling integer multiple (pixels stay square and
    uniform), then a single box-filter pass down to the exact target.
    """
    tw, th = target
    w, h = img.size
    if (tw, th) == (w, h):
        return img
    k = max(1, -(-tw // w), -(-th // h))  # ceil of the larger axis ratio
    up = img.resize((w * k, h * k), Image.NEAREST)
    if up.size == (tw, th):
        return up
    return up.resize((tw, th), resample_down)

def _pixelate_batch(
    self,
    images: list[Image.Image],
    alpha_images: list[Image.Image],
    min_size: int,
    num_colors: int,
    init_mode: str,
    dither: bool,
    dither_mode: str,
    random_state: int = 42,
    target_width: int = 0,
    target_height: int = 0,
) -> tuple[list[Image.Image], list[Image.Image]]:
    original_sizes = [image.size for image in images]
    target_sizes = [
        self._resolve_target_size(size, target_width, target_height)
        for size in original_sizes
    ]

    downscaled = []
    downscaled_alpha = []
    for image, alpha_image, (width, height) in zip(images, alpha_images, original_sizes):
        if max(width, height) > min_size:
            if width > height:
                new_width, new_height = min_size, int(height * (min_size / width))
            else:
                new_width, new_height = int(width * (min_size / height)), min_size
            downscaled.append(image.resize((new_width, new_height), Image.NEAREST))
            downscaled_alpha.append(alpha_image.resize((new_width, new_height), Image.NEAREST))
        else:
            downscaled.append(image)
            downscaled_alpha.append(alpha_image)

    if init_mode != "none":
        downscaled = [
            self._quantize_colors(image, num_colors, init_mode, random_state, alpha)
            for image, alpha in zip(downscaled, downscaled_alpha)
        ]
    if dither:
        downscaled = [self._dither_image(image, dither_mode, num_colors) for image in downscaled]

    pixelated = [
        self.resize_pixel_art(image, size, Image.BOX)
        for image, size in zip(downscaled, target_sizes)
    ]
    pixelated_alpha = [
        self.resize_pixel_art(alpha, size, Image.BOX)
        for alpha, size in zip(downscaled_alpha, target_sizes)
    ]
    return pixelated, pixelated_alpha


def pick_processing_device(frames: torch.Tensor) -> torch.device:
    # Prefer the incoming tensor device. If inputs are on CPU, opportunistically
    # use a hardware accelerator for the heavy convolution work.
    device = frames.device
    if device.type == "cpu":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
    return device
