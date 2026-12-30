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
        "_measure_pose": lambda image, detector: figure,
        "_measure_character": lambda image, detector: figure,
        "_match_batch": lambda subjects, poses: [(1.0, 0.0, 0.0)],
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


if __name__ == "__main__":
    test_flux_size_matches_flux_kontext_image_scale()
    test_qwen_size_is_one_megapixel_in_the_same_shape()
    test_each_format_gives_its_own_output_size()
