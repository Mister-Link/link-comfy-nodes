"""Frame counts, batches and metadata shared by the WAN nodes.

WAN's VAE stores the first frame on its own and the rest in groups of four, so every
sequence it samples must be 1 + 4n frames long.
"""
from __future__ import annotations

import json

import torch


def is_wan_length(count: int) -> bool:
    return count >= 1 and count % 4 == 1


def next_wan_length(count: int) -> int:
    return count + (1 - count) % 4


def previous_wan_length(count: int) -> int:
    return count - (count - 1) % 4


def image_batch(frames: torch.Tensor, name: str) -> torch.Tensor:
    """Check an IMAGE input and return it as (frames, height, width, channels)."""
    if not isinstance(frames, torch.Tensor):
        raise ValueError(f"{name} must be an IMAGE tensor.")
    if frames.ndim == 3:
        frames = frames.unsqueeze(0)
    if frames.ndim != 4:
        raise ValueError(
            f"{name} must have shape (frames, height, width, channels); "
            f"received {tuple(frames.shape)}."
        )
    if len(frames) == 0:
        raise ValueError(f"{name} must contain at least one frame.")
    return frames


def white_frames(count: int, like: torch.Tensor) -> torch.Tensor:
    return like.new_ones((count, *like.shape[1:]))


def frame_mask(generate: list[bool], like: torch.Tensor) -> torch.Tensor:
    """Build a MASK that is white on every frame WAN should generate."""
    flags = torch.tensor(generate, dtype=torch.float32, device=like.device)
    return flags.view(-1, 1, 1).repeat(1, *like.shape[1:3])


def dump_metadata(metadata_format: str, **values) -> str:
    return json.dumps({"format": metadata_format, **values}, separators=(",", ":"))


def load_metadata(text: str, metadata_format: str, node_name: str) -> dict:
    try:
        metadata = json.loads(text)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"metadata is not valid {node_name} JSON.") from error
    if not isinstance(metadata, dict) or metadata.get("format") != metadata_format:
        raise ValueError(f"metadata is not recognized {node_name} metadata.")
    return metadata


def check_restore_inputs(
    raw_frames: torch.Tensor,
    raw_count: int,
    inpainted_frames: torch.Tensor,
    segment_count: int,
    node_name: str,
) -> None:
    """Check that a restore node received the batches its metadata describes."""
    if len(raw_frames) != raw_count:
        raise ValueError(
            f"raw_frames must be the untouched {node_name} output: "
            f"metadata expects {raw_count} frames, received {len(raw_frames)}."
        )
    if len(inpainted_frames) != segment_count:
        raise ValueError(
            f"inpainted_frames must keep the length of the {node_name} segment: "
            f"metadata expects {segment_count} frames, received {len(inpainted_frames)}."
        )
    if raw_frames.shape[1:] != inpainted_frames.shape[1:]:
        raise ValueError(
            "raw_frames and inpainted_frames must have matching height, width, and channels."
        )
