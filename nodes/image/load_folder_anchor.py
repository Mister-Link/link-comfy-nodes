from __future__ import annotations

import json

from .load_folder import BIGMAX, LoadFolderNode


def _anchor_coordinate(value: int, size: int) -> int:
    """Clamp a coordinate to the canvas; -1 (nothing picked yet) means the center."""
    return size // 2 if value < 0 else min(size - 1, value)


class LoadFolderAnchorNode(LoadFolderNode):
    """Load a frame folder and attach one anchor point, shared by all of its frames."""

    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "INT")
    RETURN_NAMES = ("IMAGE", "MASK", "anchor", "frame_count")

    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        for name in ("anchor_x", "anchor_y"):
            inputs["optional"][name] = (
                "INT",
                {"default": -1, "min": -1, "max": BIGMAX, "step": 1},
            )
        return inputs

    def load_images(self, directory: str, anchor_x: int = -1, anchor_y: int = -1, **paging: int):
        loaded = super().load_images(directory, **paging)
        images, masks, frame_count = loaded["result"]
        height, width = images.shape[1:3]
        anchor = {
            "format": "link-comfy-nodes/anchor-v1",
            "sourceSize": {"w": width, "h": height},
            "anchor": {
                "x": _anchor_coordinate(anchor_x, width),
                "y": _anchor_coordinate(anchor_y, height),
            },
        }
        loaded["result"] = (images, masks, json.dumps(anchor), frame_count)
        return loaded

    @classmethod
    def IS_CHANGED(cls, directory: str, anchor_x: int = -1, anchor_y: int = -1, **inputs):
        return f"{super().IS_CHANGED(directory, **inputs)}:{anchor_x}:{anchor_y}"
