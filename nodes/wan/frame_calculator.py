from __future__ import annotations

import math


class WANFrameCalculatorNode:
    RETURN_TYPES = ("INT",)
    RETURN_NAMES = ("wan_frames",)
    FUNCTION = "calculate_wan_frames"
    CATEGORY = "animation/utils"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frame_count": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 10000,
                        "step": 1,
                        "display": "number",
                    },
                ),
                "rounding_mode": (
                    ["nearest", "max", "min"],
                    {
                        "default": "nearest",
                    },
                ),
            }
        }

    def calculate_wan_frames(self, frame_count: int, rounding_mode: str):
        rounding = {"max": math.ceil, "min": math.floor}.get(rounding_mode, round)
        groups = rounding(max(0, frame_count - 1) / 4)
        return (1 + groups * 4,)
