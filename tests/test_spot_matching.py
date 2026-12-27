import importlib.util
import sys
from pathlib import Path

import numpy as np

MODULE_PATH = Path(__file__).parents[1] / "nodes" / "image" / "spot_matching.py"
SPEC = importlib.util.spec_from_file_location("spot_matching", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

RANDOM = np.random.default_rng(0)
ACROSS, DOWN = np.meshgrid(np.arange(20) * 14.0, np.arange(30) * 14.0)
ROOT = np.stack([ACROSS.ravel(), DOWN.ravel()], axis=1)
SIZE = float(np.sqrt(20 * 30) * 14)


def moved(scale: float, mirrored: bool, noise: float) -> np.ndarray:
    """The upper half leans over while the lower half stays, like a bending body."""
    x, y = ROOT.T
    angle = np.where(y < 210, 0.6 * (210 - y) / 210, 0)
    x, y = x * np.cos(angle) - (y - 210) * np.sin(angle), x * np.sin(angle) + (y - 210) * np.cos(angle)
    points = np.stack([-x if mirrored else x, y], axis=1) * scale + (500, 300)
    return points + RANDOM.normal(0, noise * scale, points.shape)


def test_size_survives_bending_mirroring_and_imprecise_spots():
    for scale in (0.5, 1.0, 1.7):
        for mirrored in (False, True):
            measured = MODULE.scale_of(MODULE.Spots(ROOT, moved(scale, mirrored, 6.0)), SIZE)
            assert measured is not None and abs(measured / scale - 1) < 0.05, (scale, mirrored, measured)


def test_unrelated_spots_give_no_size():
    shuffled = RANDOM.permutation(ROOT)
    assert MODULE.scale_of(MODULE.Spots(ROOT, shuffled), SIZE) is None
    assert MODULE.scale_of(MODULE.Spots(ROOT[:10], ROOT[:10]), SIZE) is None


if __name__ == "__main__":
    test_size_survives_bending_mirroring_and_imprecise_spots()
    test_unrelated_spots_give_no_size()
