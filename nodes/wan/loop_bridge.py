"""Build and restore an explicit WAN loop-seam replacement window."""

from __future__ import annotations

import torch

from ...utils import image_batch
from .sequence import (
    check_restore_inputs,
    dump_metadata,
    frame_mask,
    gray_frames,
    load_metadata,
)

METADATA_FORMAT = "link-comfy-nodes/wan-loop-bridge-v2"


def _fit_context(insert_frames: int, context_frames: int, available: int) -> tuple[int, int]:
    """Return (before, after) context counts that make the segment 1 + 4n long.

    WAN's VAE packs frames as [1] + groups of 4, and a generated frame that
    shares a group with context frames tends to come out as a copy of them. So
    prefer before % 4 == 1, which starts the generated frames on a new group
    (they also end on one when insert_frames is a multiple of 4). Context grows
    when enough source frames are left, and otherwise takes the closest fit.
    """
    wanted = min(context_frames, available)
    want_before, want_after = (wanted + 1) // 2, wanted // 2

    before = want_before + (1 - want_before) % 4
    after = want_after + (1 - before - insert_frames - want_after) % 4
    if before + after <= available:
        return before, after

    choices = [
        (b, a)
        for b in range(max(1, want_before - 6), want_before + 7)
        for a in range(max(1, want_after - 6), want_after + 7)
        if b + a <= available and (b + insert_frames + a) % 4 == 1
    ]
    if not choices:
        raise ValueError(
            f"Only {available} source frames are left after skipping, which cannot give "
            f"insert_frames={insert_frames} a WAN-valid length (1 + 4n) with context on both "
            "sides. Skip fewer frames (5 left is always enough) or change insert_frames."
        )
    return min(
        choices,
        key=lambda c: (
            c[0] % 4 != 1,
            abs(c[0] - want_before) + abs(c[1] - want_after),
            -(c[0] + c[1]),
        ),
    )


class WANLoopBridge:
    """Replace a circular seam with an explicit generated frame window."""

    CATEGORY = "conditioning/video_models"
    # Saved workflows refer to outputs by position, so don't remove or reorder these.
    RETURN_TYPES = ("IMAGE", "MASK", "INT", "STRING", "INT", "IMAGE")
    RETURN_NAMES = (
        "frames",
        "mask",
        "frame_count",
        "metadata",
        "context_frames",
        "raw_frames",
    )
    OUTPUT_TOOLTIPS = (
        "Context before the seam, gray placeholder frames to replace, and context after the seam.",
        "White only for frames that will be inserted into the final animation; context frames are black.",
        "Number of frames in the final animation, after WAN Unloop Bridge.",
        "Metadata for WAN Unloop Bridge to remove the seam window and insert only generated frames.",
        "Number of frames in the frames output. Use it as the length of WanVaceToVideo.",
        "Untouched original animation batch for WAN Unloop Bridge.",
    )
    FUNCTION = "create"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": (
                    "IMAGE",
                    {
                        "tooltip": "Full source animation containing the seam to replace.",
                    },
                ),
                "skip_end_frames": (
                    "INT",
                    {
                        "default": 4,
                        "min": 0,
                        "max": 9998,
                        "step": 1,
                        "tooltip": (
                            "Raw frames skipped at the end of the animation before the generated "
                            "bridge; context is taken immediately before these frames."
                        ),
                    },
                ),
                "skip_begin_frames": (
                    "INT",
                    {
                        "default": 4,
                        "min": 0,
                        "max": 9998,
                        "step": 1,
                        "tooltip": (
                            "Raw frames skipped at the beginning of the animation after the generated "
                            "bridge; context is taken immediately after these frames."
                        ),
                    },
                ),
                "insert_frames": (
                    "INT",
                    {
                        "default": 4,
                        "min": 1,
                        "max": 9996,
                        "step": 1,
                        "tooltip": (
                            "Number of generated frames inserted into the skipped seam (any value above 0). "
                            "This count is always exact; context frames are adjusted to reach a WAN length. "
                            "Multiples of 4 work best: with other values the last few generated frames "
                            "share a WAN frame group with context and may come out close to it."
                        ),
                    },
                ),
                "context_frames": (
                    "INT",
                    {
                        "default": 4,
                        "min": 2,
                        "max": 9998,
                        "step": 1,
                        "tooltip": (
                            "Approximate number of source guide frames around the replacement window. "
                            "Up to 6 more are added so the frames output is a WAN length (1 + 4n), or "
                            "fewer are used if the source runs out."
                        ),
                    },
                ),
            }
        }

    def create(
        self,
        frames: torch.Tensor,
        skip_end_frames: int = 4,
        skip_begin_frames: int = 4,
        insert_frames: int = 4,
        context_frames: int = 4,
    ):
        frames = image_batch(frames, "frames")
        if skip_end_frames < 0:
            raise ValueError("skip_end_frames must be non-negative.")
        if skip_begin_frames < 0:
            raise ValueError("skip_begin_frames must be non-negative.")
        if insert_frames < 1:
            raise ValueError(f"insert_frames must be above 0; received {insert_frames}.")
        if context_frames < 2:
            raise ValueError(
                "context_frames must be at least 2 so the bridge has source context "
                "on both sides of the seam."
            )

        keep_begin = skip_begin_frames
        keep_end = len(frames) - skip_end_frames
        if keep_begin >= keep_end:
            raise ValueError(
                "skip_end_frames + skip_begin_frames must leave at least one source frame; "
                f"received {skip_end_frames + skip_begin_frames} for {len(frames)} input frames."
            )

        before, after = _fit_context(insert_frames, context_frames, keep_end - keep_begin)
        segment = torch.cat(
            (
                frames[keep_end - before : keep_end],
                gray_frames(insert_frames, frames),
                frames[keep_begin : keep_begin + after],
            )
        )
        mask = frame_mask([False] * before + [True] * insert_frames + [False] * after, frames)
        metadata = dump_metadata(
            METADATA_FORMAT,
            input_frame_count=len(frames),
            segment_frame_count=len(segment),
            keep_begin=keep_begin,
            keep_end=keep_end,
            generated_segment_offset=before,
            insert_frames=insert_frames,
        )
        frame_count = keep_end - keep_begin + insert_frames
        return (segment, mask, frame_count, metadata, len(segment), frames)


class WANUnloopBridge:
    """Restore a WAN Loop Bridge segment into the surviving raw sequence."""

    CATEGORY = "conditioning/video_models"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("frames",)
    OUTPUT_TOOLTIPS = (
        "Surviving raw frames with only the generated seam frames inserted.",
    )
    FUNCTION = "restore"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "raw_frames": (
                    "IMAGE",
                    {"tooltip": "Untouched source animation passed through WAN Loop Bridge."},
                ),
                "inpainted_frames": (
                    "IMAGE",
                    {"tooltip": "Complete WAN-valid bridge segment after sampling."},
                ),
                "metadata": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": "Metadata output from WAN Loop Bridge.",
                    },
                ),
            }
        }

    def restore(
        self,
        raw_frames: torch.Tensor,
        inpainted_frames: torch.Tensor,
        metadata: str,
    ):
        raw_frames = image_batch(raw_frames, "raw_frames")
        inpainted_frames = image_batch(inpainted_frames, "inpainted_frames")
        layout = load_metadata(metadata, METADATA_FORMAT, "WAN Loop Bridge")
        check_restore_inputs(
            raw_frames,
            layout["input_frame_count"],
            inpainted_frames,
            layout["segment_frame_count"],
            "WAN Loop Bridge",
        )

        start = layout["generated_segment_offset"]
        generated = inpainted_frames[start : start + layout["insert_frames"]]
        kept = raw_frames[layout["keep_begin"] : layout["keep_end"]]
        return (torch.cat((kept, generated.to(kept))),)
