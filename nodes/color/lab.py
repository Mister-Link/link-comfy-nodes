"""sRGB <-> CIELAB (D65) conversion in torch."""
from __future__ import annotations

import torch

WHITE = (0.95047, 1.0, 1.08883)
EPSILON = 216.0 / 24389.0
KAPPA = 24389.0 / 27.0

RGB_TO_XYZ = (
    (0.4124564, 0.3575761, 0.1804375),
    (0.2126729, 0.7151522, 0.0721750),
    (0.0193339, 0.1191920, 0.9503041),
)
XYZ_TO_RGB = (
    (3.2404542, -1.5371385, -0.4985314),
    (-0.9692660, 1.8760108, 0.0415560),
    (0.0556434, -0.2040259, 1.0572252),
)


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """Convert (..., 3) colors in 0..1 to L in 0..100 and a, b around 0."""
    linear = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055).clamp(min=0) ** 2.4)
    xyz = linear @ rgb.new_tensor(RGB_TO_XYZ).T / rgb.new_tensor(WHITE)
    f = torch.where(
        xyz > EPSILON, xyz.clamp(min=1e-12) ** (1.0 / 3.0), (KAPPA * xyz + 16.0) / 116.0
    )
    fx, fy, fz = f.unbind(-1)
    return torch.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], dim=-1)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """Convert back to RGB, clamped to 0..1."""
    lightness, a, b = lab.unbind(-1)
    fy = (lightness + 16.0) / 116.0
    f = torch.stack([fy + a / 500.0, fy, fy - b / 200.0], dim=-1)
    cubed = f**3
    xyz = torch.where(cubed > EPSILON, cubed, (116.0 * f - 16.0) / KAPPA) * lab.new_tensor(WHITE)
    linear = xyz @ lab.new_tensor(XYZ_TO_RGB).T
    rgb = torch.where(
        linear <= 0.0031308, linear * 12.92, 1.055 * linear.clamp(min=0) ** (1 / 2.4) - 0.055
    )
    return rgb.clamp(0.0, 1.0)
