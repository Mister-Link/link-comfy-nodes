import importlib
import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).parents[1]
# The node uses relative imports, so give it parent packages without running their __init__.
for name, path in (("lcn", ROOT), ("lcn.nodes", ROOT / "nodes"), ("lcn.nodes.color", ROOT / "nodes" / "color")):
    package = types.ModuleType(name)
    package.__path__ = [str(path)]
    sys.modules.setdefault(name, package)
MODULE = importlib.import_module("lcn.nodes.color.background")

BLUE = torch.tensor([83, 124, 166]) / 255
EXPECTED = (5471398, "#537CA6", "83, 124, 166")


def picture(frames=1):
    image = BLUE.repeat(frames, 80, 60, 1)
    image[:, 20:60, 20:40] = torch.tensor([0.9, 0.4, 0.1])
    return image


def test_flat_background():
    assert MODULE.GetBackgroundColorNode().get_color(picture()) == EXPECTED


def test_subject_covering_most_of_the_border():
    image = picture()
    image[:, 10:] = torch.rand(1, 70, 60, 3)
    assert MODULE.GetBackgroundColorNode().get_color(image) == EXPECTED


def test_noisy_video_frames():
    torch.manual_seed(0)
    image = picture(5)
    image += torch.randint(-3, 4, image.shape) / 255
    assert MODULE.GetBackgroundColorNode().get_color(image) == EXPECTED


def test_alpha_channel_is_ignored():
    image = torch.cat((picture(), torch.zeros(1, 80, 60, 1)), dim=-1)
    assert MODULE.GetBackgroundColorNode().get_color(image) == EXPECTED


def add(*args, **kwargs):
    return MODULE.AddBackgroundColorNode().add_background(*args, **kwargs)[0]


def error(function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except ValueError as raised:
        return str(raised)
    raise AssertionError("expected a ValueError")


def test_color_formats():
    for color in (*EXPECTED, "5471398", "537ca6", "rgb(83,124,166)", "83 124 166"):
        assert MODULE.parse_any_color(color) == (83, 124, 166), color
    assert MODULE.parse_any_color(255) == (0, 0, 255)
    assert MODULE.parse_any_color("#F80") == (255, 136, 0)
    for color in ("", "blue", "300, 0, 0", -1, 0x1000000):
        assert "Could not read" in error(MODULE.parse_any_color, color)


def test_background_goes_behind_and_edges_blend():
    image = torch.zeros(2, 4, 4, 4)
    image[:, 0] = 1  # opaque white row
    image[:, 1] = torch.tensor([1, 1, 1, 0.5])
    result = add(image, "#537CA6")
    assert result.shape == (2, 4, 4, 3)
    assert torch.equal(result[:, 0], torch.ones(2, 4, 3))
    assert torch.allclose(result[:, 1], ((1 + BLUE) / 2).expand(2, 4, 3))
    assert torch.allclose(result[:, 2:], BLUE.expand(2, 2, 4, 3))


def test_mask_gives_the_same_result_as_alpha():
    image = torch.rand(2, 8, 8, 4)
    expected, mask = add(image, EXPECTED[0]), 1 - image[..., 3]
    assert torch.allclose(add(image[..., :3], EXPECTED[2], mask), expected)
    assert torch.allclose(add(image, EXPECTED[1], mask), expected)


def test_missing_or_wrong_mask_is_reported():
    image = torch.rand(1, 8, 8, 3)
    assert "no transparency" in error(add, image, "#537CA6")
    assert "does not match" in error(add, image, "#537CA6", torch.ones(1, 64, 64))
    assert torch.equal(add(image, "#537CA6", torch.zeros(1, 64, 64)), image)
