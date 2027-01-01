import importlib
import sys
import types
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parents[1]


def _load():
    """Import the node without ComfyUI: its package path and the one ComfyUI name it uses are stand-ins."""
    sys.modules.setdefault("nodes", types.SimpleNamespace(MAX_RESOLUTION=16384))
    for name, folder in (
        ("link_nodes", ROOT),
        ("link_nodes.nodes", ROOT / "nodes"),
        ("link_nodes.nodes.image", ROOT / "nodes" / "image"),
    ):
        package = types.ModuleType(name)
        package.__path__ = [str(folder)]
        sys.modules[name] = package
    return importlib.import_module("link_nodes.nodes.image.align_subject_pose")


MODULE = _load()


def test_flux_size_matches_flux_kontext_image_scale():
    assert MODULE._flux_size(384, 864) == (688, 1504)
    assert MODULE._flux_size(848, 1855) == (688, 1504)
    assert MODULE._flux_size(500, 500) == (1024, 1024)
    assert all(side % 16 == 0 for size in MODULE.FLUX_SIZES for side in size)


def test_qwen_size_is_one_megapixel_in_the_same_shape():
    assert MODULE._qwen_size(848, 1855) == (704, 1504)
    assert MODULE._qwen_size(500, 500) == (1024, 1024)
    assert MODULE._qwen_size(1920, 1080) == (1376, 768)
    assert all(side % 32 == 0 and side > 0 for side in MODULE._qwen_size(1, 16384))


def test_each_format_gives_its_own_output_size():
    figure = types.SimpleNamespace(mask=np.ones((40, 20), np.float32))
    stand_ins = {
        "load_detector": lambda: None,
        "load_model": lambda: None,
        "_measure_pose": lambda image: figure,
        "_measure_character": lambda image: figure,
        "_match_batch": lambda subjects, poses: [MODULE._Match(1.0, 0.0, 0.0, 0.0)],
        "_fit_canvas": lambda *args: (1.0, 0.0, 0.0),
    }
    originals = {name: getattr(MODULE, name) for name in stand_ins}
    for name, stand_in in stand_ins.items():
        setattr(MODULE, name, stand_in)
    try:
        for format, expected in (("flux", (688, 1504)), ("qwen", (704, 1504)), ("wan", (848, 1840)), ("none", (384, 864))):
            subject, pose, _, width, height = MODULE.AlignSubjectPoseNode().align_subject_pose(
                subject_imgs=torch.zeros(1, 40, 20, 3), pose_imgs=torch.zeros(1, 864, 384, 3),
                width=848, height=1855, upscale_method="area", keep_proportion="pad_edge_pixel",
                divisible_by=1, device="cpu", format=format, pad_factor=0.1,
            )
            assert (width, height) == expected, format
            assert subject.shape == pose.shape == (1, height, width, 3), format
    finally:
        for name, original in originals.items():
            setattr(MODULE, name, original)


def _figure(facing_left: bool, torso: bool = True):
    """A body 300 wide and 1000 tall, its face and hair sticking out to opposite sides."""
    box, face, body = (100, 50, 400, 1050), (180.0, 200.0), (230.0, 450.0)
    if not facing_left:
        box, face, body = (100, 50, 400, 1050), (320.0, 200.0), (270.0, 450.0)
    bones = {"torso": 270.0, "thigh": 200.0, "shin": 200.0}
    joints = MODULE.Body(bones, face, body if torso else None)
    return MODULE._Figure(np.ones((1, 1), bool), box, face, joints)


def test_facing_changes_neither_size_nor_height():
    for torso in (True, False):  # without a torso, the heads are lined up instead
        for pose_left in (True, False):
            results = []
            for subject_left in (True, False):
                subject, pose = _figure(subject_left, torso), _figure(pose_left, torso)
                (match,) = MODULE._match_batch([subject], [pose])
                fit, _, dy = MODULE._fit_canvas([subject], [match], [pose], (480, 1088), 0.1)
                here, there = (f.body.torso or f.body.head for f in (subject, pose))
                assert np.isclose(here[0] * match.scale + match.x, there[0])
                results.append((fit * match.scale, fit * match.y + dy))
            if torso:
                assert np.allclose(*results), (pose_left, results)


def _spots(scale: float, mirrored: bool, share: float = 0.5):
    """A grid of spots on a subject, and where a resized, moved copy shows them."""
    across, down = np.meshgrid(np.arange(100.0, 401, 14), np.arange(50.0, 1051, 14))
    root = np.stack([across.ravel(), down.ravel()], axis=1)
    x = 250 - (root[:, 0] - 250) if mirrored else root[:, 0]
    return MODULE.Spots(root, np.stack([x, root[:, 1]], axis=1) * scale + (30, 20), share)


def test_spots_give_size_and_place_whichever_way_the_frames_face():
    for scale in (0.5, 1.3):
        for mirrored in (False, True):
            match = MODULE._place_by_spots(_figure(True), [_spots(scale, mirrored)] * 3)
            assert np.allclose((match.scale, match.x, match.y), (scale, 30, 20), atol=0.02 * 1000), match
            assert abs(match.scale / scale - 1) < 0.01


def test_subjects_with_little_in_common_are_not_matched_by_spots():
    assert MODULE._place_by_spots(_figure(True), [_spots(1.0, False, share=0.05)] * 3) is None
    good, bad = _spots(1.0, False), _spots(1.0, False, share=0.05)
    assert MODULE._place_by_spots(_figure(True), [good, bad, bad]) is None
    assert MODULE._place_by_spots(_figure(True), [good, good, bad]) is not None


if __name__ == "__main__":
    test_flux_size_matches_flux_kontext_image_scale()
    test_qwen_size_is_one_megapixel_in_the_same_shape()
    test_each_format_gives_its_own_output_size()
    test_facing_changes_neither_size_nor_height()
    test_spots_give_size_and_place_whichever_way_the_frames_face()
    test_subjects_with_little_in_common_are_not_matched_by_spots()
