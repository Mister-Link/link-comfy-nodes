"""What the Text to Motion backends have in common."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import folder_paths
import numpy as np

MODELS_DIR = Path(folder_paths.models_dir)


@dataclass
class Motion:
    """Joint positions in meters, Y up. T is the number of frames and J of joints."""

    text: str
    fps: float
    positions: np.ndarray  # (T, J, 3)
    parents: list[int]  # parent of each joint, -1 for the root
    # Only for backends that are exported onto the rigged character:
    rotations: np.ndarray | None = None  # (T, J, 3, 3), global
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
