import importlib.util
from pathlib import Path

import torch

MODULE_PATH = Path(__file__).parents[1] / "nodes" / "pixel_art" / "dark_lines.py"
SPEC = importlib.util.spec_from_file_location("dark_lines", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

PINK = torch.tensor([0.9, 0.4, 0.6])
DARK = torch.tensor([0.2, 0.0, 0.1])


def picture():
    image = torch.ones(60, 60, 4)
    image[..., :3] = PINK
    return image


def test_thin_lines_go_and_thick_dark_areas_stay():
    image = picture()
    image[:, 10:13, :3] = DARK
    image[20:40, 30:50, :3] = DARK
    result = MODULE.remove_dark_lines(image, 8)
    assert torch.allclose(result[:, 10:13, :3], PINK.expand(60, 3, 3))
    assert torch.equal(result[20:40, 30:50], image[20:40, 30:50])


def test_light_and_colorful_details_stay():
    image = picture()
    image[:, 10:12, :3] = torch.tensor([1.0, 1.0, 1.0])
    image[:, 30:33, :3] = torch.tensor([1.0, 0.45, 0.2])
    assert torch.equal(MODULE.remove_dark_lines(image, 8), image)


def test_outline_along_a_transparent_edge_takes_the_inside_color():
    image = picture()
    image[:, :20] = torch.tensor([0.0, 0.0, 1.0, 0.0])  # blue under the transparent part
    image[:, 20:23, :3] = DARK
    result = MODULE.remove_dark_lines(image, 8)
    assert torch.allclose(result[:, 20:23, :3], PINK.expand(60, 3, 3))
    assert torch.equal(result[..., 3], image[..., 3])


def test_outer_outline_goes_but_the_same_line_inside_stays():
    image = picture()
    image[:, :10] = 0.0
    image[:, 10:18, :3] = DARK
    image[:, 40:48, :3] = DARK
    result = MODULE.remove_outer_outline(image, 8, 12, 6)
    assert torch.allclose(result[:, 10:18, :3], PINK.expand(60, 8, 3))
    assert torch.equal(result[:, 30:], image[:, 30:])


def test_light_line_inside_the_outline_goes_too():
    image = picture()
    image[:, :10] = 0.0
    image[:, 10:13, :3] = DARK
    image[:, 13:16, :3] = torch.tensor([1.0, 0.8, 0.9])
    result = MODULE.remove_outer_outline(image, 8, 12, 6)
    assert torch.allclose(result[:, 10:, :3], PINK.expand(60, 50, 3))
    assert torch.equal(result[..., 3], image[..., 3])


def test_edge_without_an_outline_stays():
    image = picture()
    image[:, :10] = 0.0
    image[20:23, 10:14, :3] = torch.tensor([1.0, 0.8, 0.9])
    assert torch.equal(MODULE.remove_outer_outline(image, 8, 12, 6), image)


def test_images_without_transparency_and_size_one_work():
    image = picture()[..., :3]
    assert MODULE.remove_dark_lines(image, 8).shape == (60, 60, 3)
    assert MODULE.remove_dark_lines(image, 1) is image


if __name__ == "__main__":
    test_thin_lines_go_and_thick_dark_areas_stay()
    test_light_and_colorful_details_stay()
    test_outline_along_a_transparent_edge_takes_the_inside_color()
    test_outer_outline_goes_but_the_same_line_inside_stays()
    test_light_line_inside_the_outline_goes_too()
    test_edge_without_an_outline_stays()
    test_images_without_transparency_and_size_one_work()
    print("ok")
