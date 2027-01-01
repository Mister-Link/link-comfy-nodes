"""Connect frame sequences through gaps for WAN to fill, and merge the result back."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ...utils import check_option, image_batch
from .sequence import (
    BLANK_COLORS,
    blank_frames,
    check_restore_inputs,
    dump_metadata,
    frame_mask,
    load_metadata,
    next_wan_length,
    previous_wan_length,
)

METADATA_FORMAT = "link-comfy-nodes/wan-connect-v2"

# Caps repeat the start and end images. Four of them keep the sequence 1 + 4n long.
CAP_FRAMES = 4
PREFERENCES = ["same frame count", "add frames"]


def _split_evenly(amount: int, parts: int) -> list[int]:
    base, remainder = divmod(amount, parts)
    return [base + (index < remainder) for index in range(parts)]


def _split_within(amount: int, first_limit: int, second_limit: int) -> tuple[int, int]:
    """Split an amount in half, or as close to half as both limits allow."""
    if amount > first_limit + second_limit:
        raise ValueError("The requested split exceeds the available capacity.")
    first = min(first_limit, max(amount - second_limit, (amount + 1) // 2))
    return first, amount - first


def _core_length(source: int, transition: int, sections: int, add_frames: bool) -> int:
    """Choose the WAN-valid length of the connected result, without caps."""
    if add_frames:
        return next_wan_length(source + transition)
    shorter, longer = previous_wan_length(source), next_wan_length(source)
    if shorter >= sections and source - shorter < longer - source:
        return shorter
    return longer


@dataclass
class _Sequence:
    """Frames, and for each one whether WAN should generate it."""

    frames: torch.Tensor
    generate: list[bool]
    # Frames added only to reach a valid length; Unconnect drops them again.
    padding: list[int] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.generate)

    def insert(self, index: int, frames: torch.Tensor, generate: bool) -> None:
        """Insert padding frames."""
        count = len(frames)
        self.frames = torch.cat((self.frames[:index], frames, self.frames[index:]))
        self.generate[index:index] = [generate] * count
        self.padding = [i + count if i >= index else i for i in self.padding]
        self.padding.extend(range(index, index + count))


def _join(parts: list[torch.Tensor], blank_count: int, blank_color: str) -> _Sequence:
    """Join the parts, spreading the blank frames evenly over the gaps between them."""
    gaps = [*_split_evenly(blank_count, len(parts) - 1), 0]
    frames, generate = [], []
    for part, gap in zip(parts, gaps, strict=True):
        frames += [part, blank_frames(gap, part, blank_color)]
        generate += [False] * len(part) + [True] * gap
    return _Sequence(torch.cat(frames), generate)


def _context_segment(
    sequence: _Sequence,
    context: int,
    add_frames: bool,
    loop_frames: torch.Tensor | None,
    blank_color: str,
) -> tuple[_Sequence, int, int]:
    """Cut out the gaps plus their context, at a length WAN can sample.

    Returns the segment and the bounds of the part of the sequence it replaces.
    """
    if True not in sequence.generate:
        raise ValueError("WAN Connect Frames produced no masked gap to provide context for.")
    first_gap = sequence.generate.index(True)
    gap_end = len(sequence) - sequence.generate[::-1].index(True)
    trailing = len(sequence) - gap_end

    if first_gap < context:
        raise ValueError(
            f"context_frames={context} requires that many unmasked frames "
            f"before the first masked gap; only {first_gap} are available."
        )
    if loop_frames is None and trailing < context:
        raise ValueError(
            f"context_frames={context} requires that many unmasked frames "
            f"after the last masked gap; only {trailing} are available."
        )

    start, end = first_gap - context, gap_end + min(context, trailing)
    segment = _Sequence(sequence.frames[start:end], sequence.generate[start:end])

    if loop_frames is not None:
        # What follows the gap is an end cap, i.e. one repeated image. Show the sampler
        # the frames that really play after the seam instead.
        needed = context
        if not add_frames:
            needed += (1 - (gap_end - start + context)) % 4
        if len(loop_frames) < needed:
            raise ValueError(
                f"loop needs at least {needed} source frames for context after the seam; "
                f"received {len(loop_frames)}."
            )
        after_gap = gap_end - start
        capped = len(segment) - after_gap
        segment.frames = torch.cat((segment.frames[:after_gap], loop_frames[:capped]))
        segment.insert(len(segment), loop_frames[capped:needed], generate=False)

    missing = (1 - len(segment)) % 4
    if missing and add_frames:
        blanks = blank_frames(missing, segment.frames, blank_color)
        segment.insert(gap_end - start, blanks, generate=True)
    elif missing:
        try:
            before, after = _split_within(missing, start, len(sequence) - end)
        except ValueError as error:
            raise ValueError(
                "WAN Connect Frames cannot add enough unmasked context frames "
                "to make the sampler segment a valid 1 + 4n length."
            ) from error
        segment.insert(0, sequence.frames[start - before : start], generate=False)
        segment.insert(len(segment), sequence.frames[end : end + after], generate=False)
    return segment, start, end


class WANConnectFrames:
    """Create a WAN sequence with optional boundary caps and cleanup metadata."""

    CATEGORY = "conditioning/video_models"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "IMAGE", "INT", "INT")
    RETURN_NAMES = (
        "frames",
        "mask",
        "metadata",
        "raw_frames",
        "frame_count",
        "context_frames",
    )
    OUTPUT_TOOLTIPS = (
        "Only the context segment spanning every masked gap, with blank placeholder frames in the gaps.",
        "Black for context frames and white for frames to inpaint.",
        "Metadata for WAN Unconnect Frames.",
        "Full internal WAN sequence passed through for WAN Unconnect Frames.",
        "Final full-animation frame count after WAN 1 + 4n adjustment.",
        "Actual number of frames in the context segment for the sampler length.",
    )
    FUNCTION = "create"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "section_1_frames": (
                    "IMAGE",
                    {
                        "tooltip": "Required first sequence. Supply only the frames you want to keep.",
                    },
                ),
                "transition_frames": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 9999,
                        "step": 1,
                        "tooltip": "Number of blank placeholder frames to use for transitions between sections. Same-frame-count mode may trim source frames to preserve the requested total.",
                    },
                ),
                "context_frames": (
                    "INT",
                    {
                        "default": 4,
                        "min": 0,
                        "max": 9998,
                        "step": 1,
                        "tooltip": "Number of unmasked context frames required before the first masked gap and after the last masked gap.",
                    },
                ),
                "preference": (
                    PREFERENCES,
                    {
                        "default": "same frame count",
                        "tooltip": "Keep the requested core frame count when possible, or always round it up by adding frames.",
                    },
                ),
                "loop": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Build a seamless loop from section_1_frames alone. Its first frame becomes the end-cap anchor instead of core content, so it is not duplicated when the output repeats. section_2_frames, start_frame, and end_frame are ignored.",
                    },
                ),
                # Last, because saved workflows store widget values by position.
                "blank_color": (
                    list(BLANK_COLORS),
                    {
                        "default": "grey",
                        "tooltip": "Color of the blank frames WAN fills in. Grey is what VACE reads as empty; black and white can tint the result.",
                    },
                ),
            },
            "optional": {
                "section_2_frames": (
                    "IMAGE",
                    {
                        "tooltip": "Optional second sequence. Either provide this or end_frame.",
                    },
                ),
                "start_frame": (
                    "IMAGE",
                    {
                        "tooltip": "Optional leading cap image. It is repeated to fill its share of four removable WAN cap frames.",
                    },
                ),
                "end_frame": (
                    "IMAGE",
                    {
                        "tooltip": "Optional trailing cap image. It is repeated to fill its share of four removable WAN cap frames.",
                    },
                ),
            },
        }

    def create(
        self,
        section_1_frames: torch.Tensor,
        transition_frames: int = 0,
        context_frames: int = 4,
        preference: str = "same frame count",
        loop: bool = False,
        section_2_frames: torch.Tensor | None = None,
        start_frame: torch.Tensor | None = None,
        end_frame: torch.Tensor | None = None,
        blank_color: str = "grey",
    ):
        check_option(preference, "preference", PREFERENCES)
        check_option(blank_color, "blank_color", list(BLANK_COLORS))
        section_1 = image_batch(section_1_frames, "section_1_frames")
        section_2 = start = end = loop_frames = None
        if loop:
            if len(section_1) < 2:
                raise ValueError(
                    "loop requires section_1_frames to contain at least two frames: "
                    "one to close the loop against and at least one core frame."
                )
            # The first frame is what the loop has to arrive back at. Keeping it in the
            # core as well would play it twice in a row, which looks like a pause.
            loop_frames = section_1
            end = section_1[:1]
            section_1 = section_1[1:]
        else:
            if section_2_frames is not None:
                section_2 = image_batch(section_2_frames, "section_2_frames")
            if start_frame is not None:
                start = image_batch(start_frame, "start_frame")[:1]
            if end_frame is not None:
                end = image_batch(end_frame, "end_frame")[-1:]
            if section_2 is None and end is None:
                raise ValueError("At least one of section_2_frames or end_frame must be provided.")
            for name, frames in (
                ("section_2_frames", section_2),
                ("start_frame", start),
                ("end_frame", end),
            ):
                if frames is not None and frames.shape[1:] != section_1.shape[1:]:
                    raise ValueError(
                        "All frame inputs must have the same height, width, and channel count; "
                        f"{name} has shape {tuple(frames.shape[1:])}, "
                        f"expected {tuple(section_1.shape[1:])}."
                    )
        if context_frames < 0:
            raise ValueError("context_frames must be a non-negative integer.")

        add_frames = preference == "add frames"
        transition = max(0, transition_frames)
        sections = [section for section in (section_1, section_2) if section is not None]
        source_count = sum(map(len, sections))
        core_length = _core_length(source_count, transition, len(sections), add_frames)

        # Make room for the transition by trimming both sections where they meet.
        limits = [len(section) - 1 for section in sections]
        trim = min(max(0, source_count + transition - core_length), sum(limits))
        trim_1, trim_2 = _split_within(trim, limits[0], sum(limits[1:]))
        kept = [section_1[: len(section_1) - trim_1]]
        if section_2 is not None:
            kept.append(section_2[trim_2:])

        cap_size = CAP_FRAMES // max(1, (start is not None) + (end is not None))
        start_caps = [] if start is None else [start.repeat(cap_size, 1, 1, 1)]
        end_caps = [] if end is None else [end.repeat(cap_size, 1, 1, 1)]
        parts = [part.to(section_1) for part in (*start_caps, *kept, *end_caps)]
        sequence = _join(parts, core_length - sum(map(len, kept)), blank_color)
        total = len(sequence)
        caps = [
            *range(len(start_caps) * cap_size),
            *range(total - len(end_caps) * cap_size, total),
        ]

        segment, segment_start, segment_end = _context_segment(
            sequence, context_frames, add_frames, loop_frames, blank_color
        )
        metadata = dump_metadata(
            METADATA_FORMAT,
            internal_frame_count=total,
            segment_frame_count=len(segment),
            segment_padding_indices=segment.padding,
            segment_start=segment_start,
            segment_end=segment_end,
            remove_indices=caps,
        )
        return (
            segment.frames,
            frame_mask(segment.generate, section_1),
            metadata,
            sequence.frames,
            total,
            len(segment),
        )


def _without(frames: torch.Tensor, indices: list[int]) -> torch.Tensor:
    dropped = set(indices)
    return frames[[index for index in range(len(frames)) if index not in dropped]]


class WANUnconnectFrames:
    """Merge a sampled connection segment and remove WAN caps/padding."""

    CATEGORY = "conditioning/video_models"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("frames",)
    OUTPUT_TOOLTIPS = (
        "Core connection sequence with the inpainted masked gaps restored.",
    )
    FUNCTION = "unconnect"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "raw_frames": (
                    "IMAGE",
                    {
                        "tooltip": "The full internal sequence output by WAN Connect Frames.",
                    },
                ),
                "inpainted_frames": (
                    "IMAGE",
                    {
                        "tooltip": "The context segment output by WAN Connect Frames after inpainting.",
                    },
                ),
                "metadata": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": "Connect the metadata output from WAN Connect Frames.",
                    },
                ),
            },
        }

    def unconnect(
        self,
        raw_frames: torch.Tensor,
        inpainted_frames: torch.Tensor,
        metadata: str,
    ):
        raw_frames = image_batch(raw_frames, "raw_frames")
        inpainted_frames = image_batch(inpainted_frames, "inpainted_frames")
        layout = load_metadata(metadata, METADATA_FORMAT, "WAN Connect Frames")
        check_restore_inputs(
            raw_frames,
            layout["internal_frame_count"],
            inpainted_frames,
            layout["segment_frame_count"],
            "WAN Connect Frames",
        )

        merged = raw_frames.clone()
        segment = _without(inpainted_frames, layout["segment_padding_indices"])
        merged[layout["segment_start"] : layout["segment_end"]] = segment.to(merged)
        return (_without(merged, layout["remove_indices"]),)
