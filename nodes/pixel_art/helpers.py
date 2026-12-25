"""Color-space, resize and device helpers for Pixel Art Studio."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Convert 0..255 sRGB to Oklab, where equal distances look like equal differences.

    Distances in RGB, or even CIELAB, can rate a color of the wrong hue as the closest match.
    """
    rgb = rgb.astype(np.float64) / 255.0
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    r, g, b = linear[..., 0], linear[..., 1], linear[..., 2]

    long = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    medium = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    short = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return np.stack(
        [
            0.2104542553 * long + 0.7936177850 * medium - 0.0040720468 * short,
            1.9779984951 * long - 2.4285922050 * medium + 0.4505937099 * short,
            0.0259040371 * long + 0.7827717662 * medium - 0.8086757660 * short,
        ],
        axis=-1,
    )


def resolve_target_size(source_size: tuple[int, int], width: int, height: int) -> tuple[int, int]:
    """Fill in a width or height of 0 from the source, keeping its aspect ratio."""
    source_width, source_height = source_size
    if width <= 0 and height <= 0:
        return source_size
    if height <= 0:
        return width, max(1, round(source_height * width / source_width))
    if width <= 0:
        return max(1, round(source_width * height / source_height)), height
    return width, height


def enlarge_pixel_art(pixels: np.ndarray, target: tuple[int, int]) -> np.ndarray:
    """Resize 8-bit pixel art to any (width, height) with evenly sized pixels.

    Nearest-neighbor scaling by a fraction makes some pixels wider than others. Scaling
    up to the next whole multiple and averaging back down avoids that.
    """
    image = Image.fromarray(pixels)
    if image.size == target:
        return pixels
    factor = max(1, *(-(-new // old) for new, old in zip(target, image.size, strict=True)))
    image = image.resize((image.width * factor, image.height * factor), Image.NEAREST)
    return np.asarray(image if image.size == target else image.resize(target, Image.BOX))


def pick_processing_device(frames: torch.Tensor) -> torch.device:
    """Use a GPU for the convolutions even when the frames are on the CPU."""
    if frames.device.type == "cpu":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
    return frames.device
