"""Get Background Color: read the flat background color of an image from its border."""
from __future__ import annotations

import torch

from ...utils import image_batch, parse_color_value

BORDER = 4
# How far (0-255, per channel) a border pixel may be from the most common color and still
# count as background. Covers video noise without reaching the subject.
TOLERANCE = 8


def background_color(frames: torch.Tensor) -> tuple[int, int, int]:
    """Return the most common border color as RGB (0-255).

    The most common color, unlike the average or median, stays right when the subject
    touches the border. Close shades are then evened out, so noise doesn't decide the result.
    """
    edges = (
        frames[:, :BORDER],
        frames[:, -BORDER:],
        frames[:, BORDER:-BORDER, :BORDER],
        frames[:, BORDER:-BORDER, -BORDER:],
    )
    pixels = torch.cat([edge[..., :3].reshape(-1, 3) for edge in edges])
    pixels = (pixels.float().clamp(0, 1) * 255).round().long()
    colors, counts = pixels.unique(dim=0, return_counts=True)
    common = colors[counts.argmax()]
    background = pixels[((pixels - common).abs() <= TOLERANCE).all(dim=1)]
    return tuple(background.median(dim=0).values.tolist())


class GetBackgroundColorNode:
    CATEGORY = "image/color"
    RETURN_TYPES = ("INT", "STRING", "STRING")
    RETURN_NAMES = ("24-bit", "hex", "rgb")
    OUTPUT_TOOLTIPS = (
        "The color as a single number, e.g. 5471398.",
        'The color as hex, e.g. "#537CA6".',
        'The color as red, green, blue, e.g. "83, 124, 166".',
    )
    FUNCTION = "get_color"
    DESCRIPTION = "Reads the background color of an image from its border."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "Image with a flat background. A batch gives one color for all its frames.",
                }),
            }
        }

    def get_color(self, image: torch.Tensor):
        red, green, blue = background_color(image_batch(image, "image"))
        return parse_color_value(f"#{red:02X}{green:02X}{blue:02X}")
