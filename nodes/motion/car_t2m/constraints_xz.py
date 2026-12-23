"""Sparse XZ root constraints (inference subset of CAR-T2M models/constraints_xz.py)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch


@dataclass
class XZConstraintList:
    """Flat (frames, xz) arrays for one clip. n=0 means no constraint."""

    frames: np.ndarray   # [n] int64
    xz:     np.ndarray   # [n, 2] float32

    @property
    def n(self) -> int:
        return int(self.frames.shape[0])

    @classmethod
    def empty(cls) -> "XZConstraintList":
        return cls(frames=np.zeros((0,), dtype=np.int64),
                   xz=np.zeros((0, 2), dtype=np.float32))


def collate_xz_constraints(
    lists: List[XZConstraintList],
    device: Optional[torch.device] = None,
) -> dict:
    """Pad a batch of XZConstraintLists to (B, N_max, *)  for the encoder.

    Returns a dict with:
        frames           [B, N_max] int64
        xz               [B, N_max, 2] float32
        key_padding_mask [B, N_max] bool  (True = pad slot, ignore in attention)
    """
    B = len(lists)
    n_max = max((l.n for l in lists), default=0)

    if n_max == 0:
        # Whole batch is empty constraints. Return a 1-wide dummy slot so the
        # encoder still produces a valid memory tensor; mask it all out.
        n_max = 1

    frames = torch.zeros((B, n_max), dtype=torch.long)
    xz     = torch.zeros((B, n_max, 2), dtype=torch.float32)
    mask   = torch.ones((B, n_max), dtype=torch.bool)  # True = pad

    for i, l in enumerate(lists):
        if l.n == 0:
            continue
        frames[i, :l.n] = torch.from_numpy(l.frames)
        xz[i, :l.n]     = torch.from_numpy(l.xz)
        mask[i, :l.n]   = False

    if device is not None:
        frames = frames.to(device)
        xz = xz.to(device)
        mask = mask.to(device)

    return {"frames": frames, "xz": xz, "key_padding_mask": mask}
