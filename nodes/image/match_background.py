"""Match Background: give img_target the same flat background color as img_ref.

Background of each image = pixels connected to the image border whose color is close
to the border's median color. Those pixels are replaced by img_ref's background color,
with a soft blend along the subject's edge so no halo of the old color remains.
The subject itself is not changed.
"""

from __future__ import annotations

from itertools import cycle

import numpy as np
import torch
from scipy import ndimage


def _border_color(img: np.ndarray, border: int = 4) -> np.ndarray:
    """Median RGB of the outer `border` pixels. img: [H, W, 3] float 0..1."""
    edge = np.concatenate([
        img[:border].reshape(-1, 3), img[-border:].reshape(-1, 3),
        img[:, :border].reshape(-1, 3), img[:, -border:].reshape(-1, 3),
    ])
    return np.median(edge, axis=0)


def _subject_alpha(img: np.ndarray, bg: np.ndarray, threshold: float, softness: float) -> np.ndarray:
    """1 = subject, 0 = background, soft in between along edges touching the background."""
    dist = np.abs(img - bg).max(axis=-1)
    labels, _ = ndimage.label(dist < threshold)
    edge_labels = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    background = np.isin(labels, edge_labels[edge_labels > 0])
    lo = threshold * 0.35
    alpha = np.clip((dist - lo) / max(softness, 1e-6), 0.0, 1.0)
    alpha[~background] = 1.0
    return alpha


class MatchBackgroundNode:
    """Replace img_target's background color with img_ref's background color."""

    CATEGORY = "image/color"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "subject_mask")
    FUNCTION = "match"
    DESCRIPTION = "Recolors img_target's background to img_ref's background color; the subject is untouched."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "img_target": ("IMAGE", {"tooltip": "Image whose background gets recolored."}),
                "img_ref": ("IMAGE", {"tooltip": "Image whose background color is copied."}),
                "threshold": ("FLOAT", {
                    "default": 0.11, "min": 0.01, "max": 0.5, "step": 0.01,
                    "tooltip": "How close to the border color a pixel must be to count as background.",
                }),
                "edge_softness": ("FLOAT", {
                    "default": 0.12, "min": 0.01, "max": 0.5, "step": 0.01,
                    "tooltip": "Width of the blend along the subject's edge (in color distance).",
                }),
            },
        }

    def match(self, img_target, img_ref, threshold, edge_softness):
        backgrounds = [_border_color(ref) for ref in img_ref[..., :3].cpu().numpy()]
        images, masks = [], []
        for target, background in zip(img_target, cycle(backgrounds)):
            target = target[..., :3].cpu().numpy().astype(np.float32)
            alpha = _subject_alpha(target, _border_color(target), threshold, edge_softness)
            image = target * alpha[..., None] + background * (1.0 - alpha[..., None])
            images.append(torch.from_numpy(image.astype(np.float32)))
            masks.append(torch.from_numpy(alpha.astype(np.float32)))
        return (torch.stack(images), torch.stack(masks))
