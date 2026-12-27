import importlib.util
from pathlib import Path

import numpy as np

MODULE_PATH = Path(__file__).parents[1] / "nodes" / "pixel_art" / "point_sampling.py"
SPEC = importlib.util.spec_from_file_location("point_sampling", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

IMAGES = np.random.default_rng(0).random((2, 32, 23, 4), np.float32)


def test_blocks_hold_their_top_left_pixel_like_the_site():
    pixels = MODULE.sample_pixels(IMAGES, 10, None)
    assert np.array_equal(pixels, IMAGES[:, ::10, ::10])
    large = MODULE.repeat_pixels(pixels, 10, (23, 32))
    assert large.shape == IMAGES.shape
    assert np.array_equal(large[:, 10:20, 20:23], np.broadcast_to(pixels[:, 1:2, 2:3], (2, 10, 3, 4)))


def test_target_size_is_exact_and_adds_no_colors():
    pixels = MODULE.sample_pixels(IMAGES, 10, (7, 11))
    assert pixels.shape == (2, 11, 7, 4)
    assert set(map(tuple, pixels.reshape(-1, 4))) <= set(map(tuple, IMAGES.reshape(-1, 4)))


if __name__ == "__main__":
    test_blocks_hold_their_top_left_pixel_like_the_site()
    test_target_size_is_exact_and_adds_no_colors()
