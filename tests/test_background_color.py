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
