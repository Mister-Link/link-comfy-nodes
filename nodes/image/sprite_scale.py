from __future__ import annotations

# Sizes are entered in world units, two pixels each. web/spriteScaleCalculator.js uses
# the same factor, plus Spirie's height (80 units = 5'0") for its feet/inches label.
PIXELS_PER_UNIT = 2
SPIRIE_WIDTH = 35
SPIRIE_HEIGHT = 80
UPSCALED_SIZE = (512, 1152)


def _to_pixels(units: int) -> int:
    return max(0, units) * PIXELS_PER_UNIT


class SpriteScaleCalculatorNode:
    RETURN_TYPES = ("INT", "INT", "INT", "INT")
    RETURN_NAMES = ("pixel_width", "pixel_height", "upscaled_width", "upscaled_height")
    FUNCTION = "calculate_pixels"
    CATEGORY = "image/transform"

    @classmethod
    def INPUT_TYPES(cls):
        size = {"min": 0, "max": 10000, "step": 1}
        return {
            "required": {
                "preset": (["Spirie", "Custom"], {"default": "Spirie"}),
                "width": ("INT", {"default": SPIRIE_WIDTH, **size}),
                "height": ("INT", {"default": SPIRIE_HEIGHT, **size}),
            },
        }

    def calculate_pixels(self, preset: str, width: int, height: int):
        # The browser fills in the preset's size, so only width and height matter here.
        return (_to_pixels(width), _to_pixels(height), *UPSCALED_SIZE)
