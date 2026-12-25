"""Turn CAR-T2M feature vectors into world-space joints."""
from __future__ import annotations

from typing import Tuple

import numpy as np
import torch

from .kimodo.motion_rep.reps.kimodo_motionrep import KimodoMotionRep
from .kimodo.skeleton.registry import build_skeleton
from .velocity_utils import skeleton_parents_np


# Empirically-calibrated offset between kimodo's heading_cs frame and the
# canonical "+Z forward" pose. See `dynamic_generation/visualization/heading.py`
# for the original derivation: HEADING_OFFSET = -(pi/2 - 12.7deg).
HEADING_OFFSET = -1.3499


def heading_rotations(
    global_root_heading: np.ndarray, heading_offset: float = HEADING_OFFSET
) -> np.ndarray:
    """Return each frame's rotation by `atan2(heading_cs) + heading_offset` around Y."""
    theta = np.arctan2(global_root_heading[:, 1],
                       global_root_heading[:, 0]) + heading_offset
    c, s = np.cos(theta), np.sin(theta)
    R = np.zeros((len(theta), 3, 3), dtype=np.float32)
    R[:, 0, 0] = c
    R[:, 0, 2] = -s
    R[:, 1, 1] = 1.0
    R[:, 2, 0] = s
    R[:, 2, 2] = c
    return R


def rotate_joints_to_heading(
    posed_joints: np.ndarray,
    root_positions: np.ndarray,
    global_root_heading: np.ndarray,
) -> np.ndarray:
    """Rotate each frame's joints around the root to its heading. Required because
    KimodoMotionRep.inverse returns joints in the canonical body frame
    and the recompose pipeline writes the world heading into the
    feats369 heading channel rather than into the rot6d."""
    offsets = posed_joints - root_positions[:, None, :]
    R = heading_rotations(global_root_heading)
    return root_positions[:, None, :] + np.einsum("tij,tkj->tki", R, offsets)


def feats369_to_joints(feats369: np.ndarray) -> Tuple[np.ndarray, np.ndarray, dict]:
    sk = build_skeleton(30)
    parents = skeleton_parents_np(sk)
    rep = KimodoMotionRep(sk, fps=30.0)
    feats_t = torch.from_numpy(feats369.astype(np.float32)).unsqueeze(0)
    out = rep.inverse(feats_t, is_normalized=False, return_numpy=True)
    motion = {k: v[0] if isinstance(v, np.ndarray) and v.shape[0] == 1 else v
              for k, v in out.items()}
    joints = rotate_joints_to_heading(
        motion["posed_joints"].astype(np.float32),
        motion["root_positions"].astype(np.float32),
        motion["global_root_heading"].astype(np.float32),
    )
    return joints.astype(np.float32), parents, motion
