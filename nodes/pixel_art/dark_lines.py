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


def _near(mask: torch.Tensor, reach: int) -> torch.Tensor:
    """Every pixel of an (H, W) mask that has a set pixel at most reach pixels away."""
    return F.max_pool2d(mask.float()[None, None], 2 * reach + 1, 1, reach)[0, 0] > 0


def _fill_with_typical_color(
    image: torch.Tensor, fill: torch.Tensor, usable: torch.Tensor, reach: int
) -> torch.Tensor:
    """Give the fill pixels the color of medium lightness among the usable pixels around them.

    It is always a color from the picture. An average would mix, say, hair and skin.
    """
    height, width = fill.shape
    # Between equally light colors a GPU picks a different one each run, which shifts the whole
    # palette. This makes them differ just enough to always pick the same one.
    order = image[..., 0] * 0.001 + image[..., 1] * 0.002 + image[..., 2] * 0.003
    light = (lightness(image[..., :3]) + order).masked_fill(~usable, float("nan"))
    steps = torch.arange(-reach, reach + 1, device=image.device)
    down, right = (step.flatten() for step in torch.meshgrid(steps, steps, indexing="ij"))
    result = image.clone()
    # In parts, because every pixel looks at its whole surroundings.
    for rows, columns in zip(*(part.split(20000) for part in torch.nonzero(fill, as_tuple=True))):
        y, x = rows[:, None] + down, columns[:, None] + right
        in_image = (y >= 0) & (y < height) & (x >= 0) & (x < width)
        y, x = y.clamp(0, height - 1), x.clamp(0, width - 1)
        middle, where = light[y, x].masked_fill(~in_image, float("nan")).nanmedian(dim=1)
        found, where = ~middle.isnan(), where[:, None]
        colors = image[y.gather(1, where)[:, 0], x.gather(1, where)[:, 0], :3]
        result[rows[found], columns[found], :3] = colors[found]
    return result


def remove_outer_outline(
    image: torch.Tensor, thickness: int, reach: int, rim: int
) -> torch.Tensor:
    """Replace an outline up to thickness wide with the typical color next to it.

    Only pixels within reach of transparency count as outline. Drawings often have a thin
    line of reflected light just inside the outline, which would become a light edge once the
    outline is gone, so the rim pixels nearest to transparency are replaced along with it.
    """
    if image.shape[-1] != 4:
        return image
    inside = image[..., 3] > 0.5
    # An outline has color on its inner side only, so finding it takes twice the window.
    without = remove_dark_lines(image, 2 * thickness)
    changed = (without[..., :3] - image[..., :3]).abs().amax(-1) > 0.02
    outline = inside & _near(~inside, reach) & changed
    fill = outline | (inside & _near(~inside, rim) & _near(outline, rim))
    return _fill_with_typical_color(image, fill, inside & ~fill, thickness)
