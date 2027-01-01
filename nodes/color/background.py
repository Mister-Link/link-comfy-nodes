"""Read the flat background color of an image, or put one behind a transparent image."""
from __future__ import annotations

import torch

from ...utils import image_batch, parse_any_color, parse_color_value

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


class AddBackgroundColorNode:
    CATEGORY = "image/color"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("The image on a solid background, without transparency.",)
    FUNCTION = "add_background"
    DESCRIPTION = "Puts a solid color behind a transparent image or animation."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Image or frames with transparency."}),
                # Text box that also takes a number link, such as a 24-bit output.
                "color": ("STRING,INT", {
                    "widgetType": "STRING",
                    "default": "#537CA6",
                    "tooltip": (
                        "Hex (#537CA6), rgb (83, 124, 166) or 24-bit (5471398), detected "
                        "automatically. Typed digits count as hex up to six of them."
                    ),
                }),
            },
            "optional": {
                "mask": ("MASK", {
                    "tooltip": (
                        "White = transparent, like the mask from Load Image and Load Folder. "
                        "Needed when the image itself has lost its transparency."
                    ),
                }),
            },
        }

    def add_background(self, image: torch.Tensor, color: str | int, mask: torch.Tensor | None = None):
        frames = image_batch(image, "image")
        background = frames.new_tensor(parse_any_color(color)) / 255
        if frames.shape[-1] == 4:
            opacity = frames[..., 3:].clamp(0, 1)
        elif mask is None:
            raise ValueError("This image has no transparency. Connect its mask as well.")
        else:
            opacity = torch.ones_like(frames[..., :1])

        if mask is not None:
            mask = mask.reshape(-1, *mask.shape[-2:]).to(frames)
            if mask.shape[1:] == frames.shape[1:3] and len(mask) in (1, len(frames)):
                # Not multiplied: image and mask usually hold the same transparency.
                opacity = torch.minimum(opacity, 1 - mask.clamp(0, 1).unsqueeze(-1))
            elif mask.any():  # Load Image gives an empty 64x64 mask for opaque images.
                raise ValueError(
                    f"The mask ({len(mask)} frames, {tuple(mask.shape[1:])}) does not match "
                    f"the image ({len(frames)} frames, {tuple(frames.shape[1:3])})."
                )
        return (frames[..., :3] * opacity + background * (1 - opacity),)
