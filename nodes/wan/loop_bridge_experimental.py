"""Experimental WAN loop bridge that accepts any insert_frames value above 0."""

from __future__ import annotations

import json

import torch

from .loop_bridge import (
    BRIDGE_METADATA_FORMAT,
    WANLoopBridge,
    WANUnloopBridge,
    _as_image_batch,
)


class WANLoopBridgeExperimental(WANLoopBridge):
    """Loop bridge without the multiple-of-4 insert rule.

    The segment is context before + inserted + context after. When that is not a
    WAN length (1 + 4n), its first frames are repeated at the end with the same
    mask. The unloop node drops the repeated frames.
    """

    CATEGORY = "conditioning/video_models/experimental"
    OUTPUT_TOOLTIPS = (
        "Context before the seam, replacement frames, context after the seam, then the "
        "segment's first frames repeated if needed to reach a WAN length.",
        "White for frames to generate; repeated frames keep the mask of the frames they copy.",
        *WANLoopBridge.OUTPUT_TOOLTIPS[2:],
    )

    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        inputs["required"]["insert_frames"] = (
            "INT",
            {
                "default": 4,
                "min": 1,
                "max": 9996,
                "step": 1,
                "tooltip": (
                    "Number of generated frames inserted into the skipped seam (any value above 0). "
                    "If context_frames + insert_frames is not a WAN length (5, 9, 13, ...), the "
                    "segment's first frames are repeated at its end with the same mask."
                ),
            },
        )
        return inputs

    def create(
        self,
        frames: torch.Tensor,
        skip_end_frames: int = 4,
        skip_begin_frames: int = 4,
        insert_frames: int = 4,
        context_frames: int = 4,
    ):
        frames = _as_image_batch(frames)
        frame_count = int(frames.shape[0])
        skip_end_frames = int(skip_end_frames)
        skip_begin_frames = int(skip_begin_frames)
        insert_frames = int(insert_frames)
        context_frames = int(context_frames)

        if skip_end_frames < 0 or skip_begin_frames < 0:
            raise ValueError("skip_end_frames and skip_begin_frames must be non-negative.")
        if insert_frames < 1:
            raise ValueError(f"insert_frames must be above 0; received {insert_frames}.")
        if context_frames < 2:
            raise ValueError(
                "context_frames must be at least 2 so the bridge has source context "
                "on both sides of the seam."
            )
        keep_begin = skip_begin_frames
        keep_end = frame_count - skip_end_frames
        source_frame_count = keep_end - keep_begin
        if context_frames > source_frame_count:
            raise ValueError(
                f"context_frames={context_frames} needs at least that many source frames, but "
                f"skipping {skip_end_frames + skip_begin_frames} of {frame_count} frames "
                f"leaves {max(source_frame_count, 0)}."
            )

        context_before = (context_frames + 1) // 2
        context_after = context_frames // 2
        blank_frames = torch.ones(
            (insert_frames, *frames.shape[1:]), dtype=frames.dtype, device=frames.device
        )
        segment_frames = torch.cat(
            (
                frames[keep_end - context_before : keep_end],
                blank_frames,
                frames[keep_begin : keep_begin + context_after],
            ),
            dim=0,
        )
        segment_mask = torch.zeros(
            segment_frames.shape[:3], dtype=torch.float32, device=frames.device
        )
        segment_mask[context_before : context_before + insert_frames] = 1.0

        # At most 3 frames, and the segment always has at least 3.
        repeat_count = (1 - int(segment_frames.shape[0])) % 4
        if repeat_count:
            segment_frames = torch.cat((segment_frames, segment_frames[:repeat_count]), dim=0)
            segment_mask = torch.cat((segment_mask, segment_mask[:repeat_count]), dim=0)

        segment_frame_count = int(segment_frames.shape[0])
        target_total = source_frame_count + insert_frames
        metadata = {
            "format": BRIDGE_METADATA_FORMAT,
            "input_frame_count": frame_count,
            "output_frame_count": target_total,
            "segment_frame_count": segment_frame_count,
            "skip_end_frames": skip_end_frames,
            "skip_begin_frames": skip_begin_frames,
            "insert_frames": insert_frames,
            "context_frames": context_frames,
            "context_before_frames": context_before,
            "context_after_frames": context_after,
            "repeated_frames": repeat_count,
            "keep_begin": keep_begin,
            "keep_end": keep_end,
            "source_frame_count": source_frame_count,
            "insert_index": source_frame_count,
            "generated_segment_offset": context_before,
        }
        return (
            segment_frames,
            segment_mask,
            target_total,
            json.dumps(metadata, separators=(",", ":")),
            segment_frame_count,
            frames,
        )


class WANUnloopBridgeExperimental(WANUnloopBridge):
    """Restore a WAN Loop Bridge (Experimental) segment, dropping repeated frames."""

    CATEGORY = "conditioning/video_models/experimental"
