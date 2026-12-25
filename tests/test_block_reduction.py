import importlib.util
import sys
from pathlib import Path

import torch

MODULE_PATH = Path(__file__).parents[1] / "nodes" / "pixel_art" / "block_reduction.py"
SPEC = importlib.util.spec_from_file_location("block_reduction", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_even_kernel_keeps_block_and_fallback_grids_aligned():
    """Regression for kernel=8, pixel_size=5 on dimensions congruent to 1 mod 5."""
    color, alpha, _ = MODULE.reduce_to_blocks(
        torch.rand(3, 11, 16) * 255.0,
        torch.ones(11, 16),
        pixel_size=5,
        kernel_size=8,
        alpha_threshold=0.58,
    )

    assert color.shape == (3, 4, 3)
    assert alpha.shape == (3, 4)


if __name__ == "__main__":
    test_even_kernel_keeps_block_and_fallback_grids_aligned()
