"""Paint over thin dark lines with the color next to them.

Drawn outlines are thinner than one art pixel, so in pixel art they turn into scattered dark
dots. Only what is dark on both sides gets replaced: an eye, a shadow or a dark area is
thicker than a line and stays, and so does every light or colorful detail.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

# How much lighter (CIE L, 0 to 100) the surroundings must be before a line is replaced, and
# over how many steps the replacement fades in.
LINE_CONTRAST = 14.0
FADE = 6.0


def lightness(color: torch.Tensor) -> torch.Tensor:
    """CIE L (0 to 100) of (..., 3) sRGB colors in 0 to 1."""
    weights = torch.tensor([0.2126, 0.7152, 0.0722], device=color.device, dtype=color.dtype)
    luminance = (color.clamp(0.0, 1.0) ** 2.2 * weights).sum(-1)
    return 116.0 * luminance.clamp(min=0.008856) ** (1.0 / 3.0) - 16.0


def _strongest_neighbor(
    color: torch.Tensor, value: torch.Tensor, size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Give every pixel the color and value of the highest value in a size x size window."""
    best, where = F.max_pool2d(value[None, None], size, 1, size // 2, return_indices=True)
    return color.reshape(-1, 3)[where.flatten()].reshape(color.shape), best[0, 0]


def remove_dark_lines(image: torch.Tensor, thickness: int) -> torch.Tensor:
    """Replace dark lines up to about thickness pixels wide in an (H, W, 3 or 4) image."""
    size = thickness | 1  # windows need a middle pixel
    if size < 3:
        return image
    color = image[..., :3]
    inside = image[..., 3] > 0.5 if image.shape[-1] == 4 else torch.ones_like(color[..., 0]) > 0
    light = lightness(color)
    # Transparent pixels never lend their color, so outlines along the edge go as well.
    outside = torch.full_like(light, -1000.0)
    grown, grown_light = _strongest_neighbor(color, torch.where(inside, light, outside), size)
    closed, closed_light = _strongest_neighbor(
        grown, torch.where(inside, -grown_light, outside), size
    )
    lighter = torch.where(inside, -closed_light - light, torch.zeros_like(light))
    amount = ((lighter - LINE_CONTRAST) / FADE + 0.5).clamp(0.0, 1.0)[..., None]
    return torch.cat([color + (closed - color) * amount, image[..., 3:]], dim=-1)


def remove_outer_outline(image: torch.Tensor, thickness: int, reach: int) -> torch.Tensor:
    """Remove an outline up to thickness wide, but only within reach pixels of transparency.

    An outline has color on its inner side only, so finding it takes twice the window.
    """
    if image.shape[-1] != 4:
        return image
    outside = (image[..., 3] <= 0.5).to(image.dtype)[None, None]
    near = F.max_pool2d(outside, 2 * reach + 1, 1, reach)[0, 0, ..., None] > 0
    return torch.where(near, remove_dark_lines(image, 2 * thickness), image)
