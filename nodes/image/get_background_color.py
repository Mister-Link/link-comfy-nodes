"""Get Background Color: the background color Match Background would detect.

Each image's background color is the median of its outer border pixels, the same
_border_color() Match Background uses. With several images, the colors are grouped
(within ~10/255 of each other) and the median of the largest group is returned, so a
few frames with a different border don't change the answer.
"""

from __future__ import annotations

import numpy as np

from .match_background import _border_color

_SAME_COLOR = 10 / 255  # per-channel distance for two images to count as the same background


def _primary_color(colors: np.ndarray) -> np.ndarray:
    """Median of the largest group of near-identical colors. colors: [N, 3] float 0..1."""
    close = np.abs(colors[:, None, :] - colors[None, :, :]).max(axis=-1) <= _SAME_COLOR
    group = close[int(np.argmax(close.sum(axis=1)))]
    return np.median(colors[group], axis=0)


class GetBackgroundColorNode:
    """Output the primary background color of one or more images: hex, 24-bit int, and r/g/b."""

    CATEGORY = "image/color"
    RETURN_TYPES = ("STRING", "INT", "INT", "INT", "INT")
    RETURN_NAMES = ("hex", "rgb_int", "r", "g", "b")
    FUNCTION = "get_color"
    DESCRIPTION = (
        "Background color as Match Background detects it (median of the image border). "
        "For a batch, the color most images share. hex = #RRGGBB, rgb_int = 0xRRGGBB, r/g/b = 0-255 channels."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE", {"tooltip": "One or more images."})}}

    def get_color(self, images):
        colors = np.stack([_border_color(img[..., :3].cpu().numpy()) for img in images])
        r, g, b = (int(round(v)) for v in np.clip(_primary_color(colors), 0, 1) * 255)
        return (f"#{r:02x}{g:02x}{b:02x}", (r << 16) | (g << 8) | b, r, g, b)
