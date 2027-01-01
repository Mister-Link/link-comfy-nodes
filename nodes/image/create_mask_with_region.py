from __future__ import annotations

import torch

MAX_SIZE = 16384  # same as ComfyUI's own image nodes


def _find_problem(
    width: int, height: int, x: int, y: int, region_width: int, region_height: int
) -> str | None:
    """Say why the region doesn't fit in the mask, or return None if it does."""
    if min(width, height, region_width, region_height) < 1:
        return "The mask and the region must be at least 1 pixel wide and high."
    if x < 0 or y < 0:
        return f"The region can't start outside the mask (x={x}, y={y})."
    problems = []
    if x + region_width > width:
        problems.append(f"x {x} + region_width {region_width} = {x + region_width}, but the mask is {width} wide")
    if y + region_height > height:
        problems.append(f"y {y} + region_height {region_height} = {y + region_height}, but the mask is {height} high")
    return f"The region doesn't fit in the mask: {'; '.join(problems)}." if problems else None


class CreateMaskWithRegionNode:
    """Make a black mask with one white rectangle."""

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "create"
    CATEGORY = "mask"
    DESCRIPTION = "Makes a black mask with a white rectangle. Stops with an error if the rectangle doesn't fit."

    @classmethod
    def INPUT_TYPES(cls):
        size = {"default": 1024, "min": 1, "max": MAX_SIZE}
        position = {"default": 0, "min": 0, "max": MAX_SIZE}
        region_size = {"default": 512, "min": 1, "max": MAX_SIZE}
        return {
            "required": {
                "width": ("INT", {**size, "tooltip": "Width of the whole mask."}),
                "height": ("INT", {**size, "tooltip": "Height of the whole mask."}),
                "x": ("INT", {**position, "tooltip": "Left edge of the white area."}),
                "y": ("INT", {**position, "tooltip": "Top edge of the white area."}),
                "region_width": ("INT", {**region_size, "tooltip": "Width of the white area."}),
                "region_height": ("INT", {**region_size, "tooltip": "Height of the white area."}),
            }
        }

    @classmethod
    def VALIDATE_INPUTS(cls, width, height, x, y, region_width, region_height):
        values = (width, height, x, y, region_width, region_height)
        if None in values:  # comes from another node, so create() has to check it
            return True
        return _find_problem(*values) or True

    def create(self, width: int, height: int, x: int, y: int, region_width: int, region_height: int):
        problem = _find_problem(width, height, x, y, region_width, region_height)
        if problem:
            raise ValueError(problem)
        mask = torch.zeros(1, height, width)
        mask[:, y : y + region_height, x : x + region_width] = 1.0
        return (mask,)
