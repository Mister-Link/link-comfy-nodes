"""Pixel art by picking single pixels, the way Raw Pixel on coding.tools does it.

Nothing is averaged, so thin outlines and highlights keep their full contrast. Where a
block's one pixel misses an outline the outline breaks up, which is part of the look.
"""
from __future__ import annotations

import numpy as np


def _positions(length: int, count: int) -> np.ndarray:
    """The middle pixel of each of count equal parts."""
    return ((np.arange(count) + 0.5) * length / count).astype(int).clip(0, length - 1)


def sample_pixels(
    images: np.ndarray, pixel_size: int, target: tuple[int, int] | None
) -> np.ndarray:
    """Pick one pixel per block of (N, H, W, C) images.

    target is the number of blocks as (width, height). Without one, the blocks are pixel_size
    wide and give their top left pixel, like the site's.
    """
    height, width = images.shape[1:3]
    if target is None:
        rows, columns = np.arange(0, height, pixel_size), np.arange(0, width, pixel_size)
    else:
        rows, columns = _positions(height, target[1]), _positions(width, target[0])
    return images[:, rows][:, :, columns].copy()


def repeat_pixels(pixels: np.ndarray, pixel_size: int, size: tuple[int, int]) -> np.ndarray:
    """Enlarge blocks back to pixel_size and cut off what goes past (width, height)."""
    large = pixels.repeat(pixel_size, axis=1).repeat(pixel_size, axis=2)
    return large[:, : size[1], : size[0]].copy()
