"""Helpers for image batches and frames."""
from __future__ import annotations

import numpy as np
import torch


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


def corner_pixels(frame: np.ndarray) -> np.ndarray:
    """Return the pixels in a frame's four corners, which normally show its background."""
    size = max(2, int(min(frame.shape[:2]) * 0.05))
    ends = (slice(None, size), slice(-size, None))
    corners = [frame[rows, columns] for rows in ends for columns in ends]
    return np.concatenate([corner.reshape(-1, frame.shape[-1]) for corner in corners])
