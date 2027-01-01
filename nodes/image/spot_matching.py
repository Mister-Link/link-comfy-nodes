"""Find the same spots of a subject in two images, whatever the subject is.

DINOv2 describes every small patch of an image by what it shows: a paw, a roof edge, the
brim of a hat. Equal descriptions mark the same spot in another pose, size or direction.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

log = logging.getLogger(__name__)

# Apache 2.0, about 90 MB
MODEL = "facebook/dinov2-small"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
PATCH = 14
# Patches per subject, however large its image is
PATCH_COUNT = 2600
MEAN, STD = np.float32((0.485, 0.456, 0.406)), np.float32((0.229, 0.224, 0.225))

# Fewer matched spots than this are no basis for a size.
MIN_SPOTS = 30
# Neighborhoods reach this far around a spot, relative to the subject's size. A subject bends
# too much across larger ones, and smaller ones hold too few spots.
REACH = 0.125
MIN_NEIGHBORS = 12
# How well a neighborhood must keep its shape to count, and how many of them must.
MIN_FIT = 0.6
MIN_SHARE = 0.4


@dataclass
class Spots:
    """Matched (x, y) positions, in the pixels of each image."""

    root: np.ndarray
    frame: np.ndarray
    # How much of the smaller side was matched, 0 to 1. Different subjects share little.
    share: float = 0.0


@dataclass
class _Patches:
    features: torch.Tensor
    positions: np.ndarray


def _device() -> torch.device:
    try:
        from comfy.model_management import get_torch_device

        return get_torch_device()
    except ImportError:
        return torch.device("cpu")


def load_model():
    """The matching model, or None (with a warning) when it cannot be loaded."""
    try:
        import folder_paths
        from transformers import AutoModel

        model = AutoModel.from_pretrained(
            MODEL, revision=REVISION, cache_dir=Path(folder_paths.models_dir) / "dinov2"
        )
        return model.float().eval().to(_device())
    except Exception as error:
        log.warning("[Spot matching] could not load %s: %s", MODEL, error)
        return None


@torch.inference_mode()
def _describe(model, rgb: np.ndarray, alpha: np.ndarray, mirrored: bool = False) -> _Patches:
    x, y, width, height = cv2.boundingRect((alpha >= 0.5).astype(np.uint8))
    inside = (slice(y, y + height), slice(x, x + width))
    mask = alpha[inside]
    image = rgb[inside] * mask[..., None] + 0.5 * (1 - mask[..., None])
    if mirrored:
        image, mask = np.ascontiguousarray(image[:, ::-1]), np.ascontiguousarray(mask[:, ::-1])

    zoom = np.sqrt(PATCH_COUNT * PATCH**2 / (width * height))
    columns, rows = (max(4, round(length * zoom / PATCH)) for length in (width, height))
    image = cv2.resize(image, (columns * PATCH, rows * PATCH), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, (columns, rows), interpolation=cv2.INTER_AREA)
    pixels = torch.from_numpy(((image - MEAN) / STD).transpose(2, 0, 1)[None])
    features = model(pixels.to(next(model.parameters()).device)).last_hidden_state[0, 1:]
    features = torch.nn.functional.normalize(features, dim=1)

    across, down = np.meshgrid((np.arange(columns) + 0.5) / columns, (np.arange(rows) + 0.5) / rows)
    if mirrored:
        across = 1 - across
    positions = np.stack([x + across * width, y + down * height], axis=-1).reshape(-1, 2)
    kept = mask.reshape(-1) > 0.6
    return _Patches(features[torch.from_numpy(kept).to(features.device)], positions[kept])


def _match(root: _Patches, frame: _Patches) -> Spots:
    """Pair up patches that are each other's best match."""
    if not len(root.positions) or not len(frame.positions):
        return Spots(np.empty((0, 2)), np.empty((0, 2)))
    similarity = root.features @ frame.features.T
    score, best = similarity.max(dim=1)
    mutual = similarity.argmax(dim=0)[best] == torch.arange(len(best), device=best.device)
    mutual &= score > 0.8 * score[mutual].median()
    kept, best = mutual.cpu().numpy(), best.cpu().numpy()
    share = kept.sum() / min(len(root.positions), len(frame.positions))
    return Spots(root.positions[kept], frame.positions[best[kept]], float(share))


def match_spots(
    root: np.ndarray, root_alpha: np.ndarray, frames: list[np.ndarray], alphas: list[np.ndarray],
    model=None,
) -> list[Spots] | None:
    """Match the root with every frame. None if the model is unavailable."""
    model = model or load_model()
    if model is None:
        return None
    # The subject may look the other way in the frames, which the mirrored root matches better.
    roots = [_describe(model, root, root_alpha, mirrored) for mirrored in (False, True)]
    matches = []
    for frame, alpha in zip(frames, alphas, strict=True):
        if not (alpha >= 0.5).any():
            matches.append(Spots(np.empty((0, 2)), np.empty((0, 2))))
            continue
        patches = _describe(model, frame, alpha)
        matches.append(max((_match(side, patches) for side in roots), key=lambda m: len(m.root)))
    return matches


def scale_of(spots: Spots, root_size: float) -> float | None:
    """Size of the subject in the frame relative to the root, or None without clear evidence.

    Fits a turned, resized and maybe mirrored copy of every small neighborhood of spots. Those
    keep their shape however the subject moves. Comparing the distance between two spots
    instead would come out too long, because errors in their positions add up.
    """
    if len(spots.root) < MIN_SPOTS:
        return None
    # As complex numbers, turning and resizing is one multiplication.
    root, frame = (points[:, 0] + 1j * points[:, 1] for points in (spots.root, spots.frame))
    near = (np.abs(root[:, None] - root[None]) < REACH * root_size).astype(np.float64)
    count = near.sum(axis=1)
    root_mean, frame_mean = near @ root / count, near @ frame / count
    root_spread = near @ np.abs(root) ** 2 - count * np.abs(root_mean) ** 2
    frame_spread = near @ np.abs(frame) ** 2 - count * np.abs(frame_mean) ** 2
    same_way = np.abs(near @ (root.conj() * frame) - count * root_mean.conj() * frame_mean)
    mirrored = np.abs(near @ (root * frame) - count * root_mean * frame_mean)

    usable = (count >= MIN_NEIGHBORS) & (root_spread > 0) & (frame_spread > 0)
    if not usable.any():
        return None
    shared = np.maximum(same_way, mirrored)[usable]
    fits = shared**2 / (root_spread * frame_spread)[usable] > MIN_FIT
    if fits.mean() < MIN_SHARE:
        return None
    return float(np.median((shared / root_spread[usable])[fits]))
