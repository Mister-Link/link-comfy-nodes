import importlib
import json
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).parents[1]


def _load():
    """Import the node without ComfyUI: its package path is a stand-in."""
    for name, folder in (
        ("link_nodes", ROOT),
        ("link_nodes.nodes", ROOT / "nodes"),
        ("link_nodes.nodes.image", ROOT / "nodes" / "image"),
    ):
        package = types.ModuleType(name)
        package.__path__ = [str(folder)]
        sys.modules[name] = package
    return importlib.import_module("link_nodes.nodes.image.auto_cropper")


NODE = _load().AutoCropperNode()


def _subject():
    """A red block at x 20-50, y 10-90 on white."""
    frames = torch.ones(2, 100, 80, 3)
    frames[:, 10:90, 20:50] = torch.tensor([1.0, 0.0, 0.0])
    return frames


def _crop(frames, padding=5, keep=True, edge=False, **inputs):
    return NODE.auto_crop(frames, "bg_sub", 0.5, padding, "#ffffff", keep, edge, **inputs)


def _noise(count, height, width):
    return torch.rand(count, height, width, 3, generator=torch.Generator().manual_seed(1))


def test_bbox_crops_noise_to_the_same_area():
    subject, _, bbox = _crop(_subject())
    data = json.loads(bbox)
    noise = _noise(3, 100, 80)
    # Its own padding is ignored, and any number of frames works.
    cropped, alpha, passed_on = _crop(noise, padding=40, bbox=bbox)
    assert cropped.shape == (3, *subject.shape[1:])
    assert alpha.shape == cropped.shape[:3]
    top, left = data["y"] - 5, data["x"] - 5
    assert torch.equal(cropped, noise[:, top : top + data["height"], left : left + data["width"]])
    assert json.loads(passed_on) == data


@pytest.mark.parametrize("keep, edge", [(True, False), (False, False), (False, True)])
def test_bbox_on_the_same_frames_changes_nothing(keep, edge):
    # 30 pixels of padding reach past the image.
    frames = _subject()
    first = _crop(frames, padding=30, keep=keep, edge=edge)
    again = _crop(frames, padding=0, keep=keep, edge=edge, bbox=first[2])
    assert torch.equal(first[0], again[0]) and torch.equal(first[1], again[1])


def test_bbox_scales_to_another_frame_size():
    subject, _, bbox = _crop(_subject(), padding=4)
    cropped, _, _ = _crop(_noise(1, 200, 160), bbox=bbox)
    assert cropped.shape[1:3] == (2 * subject.shape[1], 2 * subject.shape[2])


def test_bbox_from_before_the_source_size_was_saved():
    subject, _, bbox = _crop(_subject())
    old = {key: value for key, value in json.loads(bbox).items() if not key.startswith("source")}
    assert _crop(_noise(1, 100, 80), bbox=json.dumps(old))[0].shape[1:] == subject.shape[1:]
    with pytest.raises(ValueError, match="does not fit"):
        _crop(_noise(1, 50, 40), bbox=json.dumps(old))


@pytest.mark.parametrize("bbox", ["", "hello", "[1, 2, 3, 4]", '{"x": 1}'])
def test_other_text_is_refused(bbox):
    with pytest.raises(ValueError, match="another Auto Cropper"):
        _crop(_subject(), bbox=bbox)
