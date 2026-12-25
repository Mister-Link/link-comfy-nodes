from __future__ import annotations

import torch


from .sequence import is_wan_length

# Looped batches repeat this many frames from the other side of the seam at each end.
OVERLAP = 2


class ShiftPoseFramesNode:
    RETURN_TYPES = ("IMAGE", "INT", "INT", "INT", "BOOLEAN")
    RETURN_NAMES = (
        "frames",
        "total_frames",
        "shift",
        "blank_frames",
        "is_loop",
    )
    OUTPUT_TOOLTIPS = (
        "Frame sequence shifted so the original seam sits near the middle, with loop blanks and overlap added, when blank_frames is greater than 0. Passed through unchanged when blank_frames is 0.",
        "Actual total frame count of the shifted output sequence.",
        "Shift metadata for compatibility with Unshift Pose Frames. 0 when blank_frames is 0.",
        "Number of blank frames inserted into the shifted loop, for reference.",
        "Whether loop blanks and overlap were added. Feed this into Unshift Pose Frames.",
    )
    FUNCTION = "calculate"
    CATEGORY = "animation/utils"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("IMAGE",),
                "blank_frames": (
                    "INT",
                    {
                        "default": 5,
                        "min": 0,
                        "max": 9999,
                        "step": 1,
                        "tooltip": "Number of black inpaint frames placed in the middle of the shifted loop. When this is greater than 0, the node also adds 2 overlap frames at each end and only validates the final total frame count. Set to 0 to pass the frames through untouched, with no shift and no blanks.",
                    },
                ),
            }
        }

    def calculate(self, frames: torch.Tensor, blank_frames: int):
        is_loop = blank_frames > 0
        shifted, shift = frames, 0
        if is_loop:
            split = len(frames) // 2
            start, end = frames[:split], frames[split:]
            if len(start) < OVERLAP:
                raise ValueError(
                    "Shift Pose Frames with blank_frames > 0 requires at least 2 frames on both sides of the split."
                )
            blanks = frames.new_zeros((blank_frames, *frames.shape[1:]))
            shifted = torch.cat([start[-OVERLAP:], end, blanks, start, end[:OVERLAP]])
            shift = len(end) + blank_frames

        if not is_wan_length(len(shifted)):
            raise ValueError(
                f"Shift Pose Frames received {len(frames)} input frames and "
                f"{blank_frames} blank frames, producing {len(shifted)} total frames "
                "(including 4 overlap frames when looping). WAN requires a frame "
                "count of 1 + (4*n): 1, 5, 9, 13, ... Adjust the input or blank "
                "frame count."
            )
        return (shifted, len(shifted), shift, blank_frames, is_loop)


class UnshiftPoseFramesNode:
    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("frames", "total_frames")
    OUTPUT_TOOLTIPS = (
        "Original sampled frame order preserved, with the four overlap frames removed from a looped Shift Pose Frames batch.",
        "Actual total frame count after unshifting.",
    )
    FUNCTION = "calculate"
    CATEGORY = "animation/utils"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("IMAGE",),
                "shift": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 9999,
                        "step": 1,
                        "tooltip": "Connect the shift output from Shift Pose Frames. In loop mode, a small manual value is also accepted as the blank-frame count.",
                    },
                ),
                "is_loop": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Loop flag emitted by Shift Pose Frames. A positive shift also enables loop-layout recovery if this flag was not carried through.",
                    },
                ),
            }
        }

    def calculate(self, frames: torch.Tensor, shift: int, is_loop: bool):
        # A positive shift also means a loop, in case is_loop was not connected.
        if is_loop or shift > 0:
            if len(frames) <= 2 * OVERLAP:
                raise ValueError(
                    "Looped Shift Pose Frames input must include the 4 overlap frames "
                    "and at least one more."
                )
            # The sampled frames are already in playback order, so only drop the overlap.
            frames = frames[: -2 * OVERLAP]
        return (frames, len(frames))
