"""What the Text to Motion backends have in common."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import folder_paths
import numpy as np

MODELS_DIR = Path(folder_paths.models_dir)

# Parent of each of the 22 SMPL body joints
SMPL_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
# For each SMPL joint, the matching one of Kimodo's and CAR-T2M's 30 joints
SMPL_FROM_SOMA = [0, 22, 26, 1, 23, 27, 2, 24, 28, 3, 25, 29, 4, 10, 16, 6, 11, 17, 12, 18, 13, 19]


@dataclass
class Motion:
    """Joint positions in meters, Y up. T is the number of frames and J of joints."""

    text: str
    fps: float
    positions: np.ndarray  # (T, J, 3)
    parents: list[int]  # parent of each joint, -1 for the root
    # Only for backends that are exported onto the rigged character. The rotations are those of
    # the SMPL joints: relative to the parent joint for MotionStreamer, but in world space for
    # Kimodo and CAR-T2M, whose files NLF Studio expects like that.
    rotations: np.ndarray | None = None  # (T, 22, 3, 3)
    root_positions: np.ndarray | None = None  # (T, 3)


def waypoints(shape: str, length: float, amplitude: float) -> tuple[np.ndarray, np.ndarray]:
    """Return x and z of five evenly timed points on a path along +z. "left" bends to +x."""
    t = np.linspace(0.0, 1.0, 5)
    x = {
        "static": 0.0 * t,
        "straight": 0.0 * t,
        "left": t * t,
        "right": -t * t,
        "s_curve": 0.5 * (np.tanh(4.0 * (t - 0.5)) + 1.0),
        "zigzag": np.array([0.0, 1.0, -1.0, 1.0, 0.0]),
    }
    if shape not in x:
        raise ValueError(f"Unknown path shape: {shape}")
    return amplitude * x[shape], (0.0 if shape == "static" else length) * t
