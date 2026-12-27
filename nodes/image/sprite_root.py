"""Give every animation of a subject the same size and the same place in the game.

A pose changes how tall and wide a subject looks, so neither can tell how large it was
drawn. Small parts of it keep their shape and size. Comparing them with one root image, which
all animations share, gives the size of an art pixel in the animation's pixels.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from .spot_matching import Spots, match_spots, scale_of

log = logging.getLogger(__name__)

# Separate parts smaller than this share of the subject are specks left over from keying.
MIN_PART = 0.0005
# How clearly the spots must keep or swap their left and right to tell where it is facing.
CLEAR_FACING = 0.5


@dataclass
class Placement:
    """Where the art pixels lie in the frames."""

    # Size of an art pixel in frame pixels
    step: float
    # Canvas in art pixels
    size: tuple[int, int]
    # The physics body's center on that canvas, in art pixels
    pivot: tuple[int, int]
    # Top left corner of the canvas in every frame, in frame pixels
    origins: np.ndarray
    # Height of the jump taken out of every frame, in art pixels
    lifts: np.ndarray


def without_specks(alpha: np.ndarray) -> np.ndarray:
    """Clear everything but the subject and larger separate parts, like a hat or a prop."""
    solid = (alpha >= 0.5).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    if count <= 1:
        return np.zeros_like(alpha)
    areas = stats[:, cv2.CC_STAT_AREA].copy()
    areas[0] = 0
    kept = (areas >= max(4, areas.max() * MIN_PART))[labels].astype(np.uint8)
    return alpha * cv2.dilate(kept, np.ones((5, 5), np.uint8))


def _box(alpha: np.ndarray) -> np.ndarray | None:
    """Left, top, right and bottom of the subject."""
    x, y, width, height = cv2.boundingRect((alpha >= 0.5).astype(np.uint8))
    return np.array((x, y, x + width, y + height), dtype=np.float64) if width else None


def _measure_scale(matches: list[Spots], root_box: np.ndarray) -> float | None:
    """Median over all frames, so that a few misread ones don't matter."""
    size = float(np.sqrt(np.prod(root_box[2:] - root_box[:2])))
    scales = [scale for spots in matches if (scale := scale_of(spots, size)) is not None]
    return float(np.median(scales)) if len(scales) * 2 >= len(matches) else None


def _facing(matches: list[Spots]) -> int:
    """1 if the subject looks the same way as in the root, -1 if mirrored, 0 if unclear."""
    agreement = float(np.median([
        np.corrcoef(spots.root[:, 0], spots.frame[:, 0])[0, 1] for spots in matches if len(spots.root) > 2
    ]))
    return int(np.sign(agreement)) if abs(agreement) > CLEAR_FACING else 0


def _center_x(matches: list[Spots], scale: float, root_middle: float) -> float:
    """Where the root's middle ends up in the frames.

    Most of the subject decides, so a leg or a branch that reaches out to one side doesn't.
    """
    facing = _facing(matches)
    return float(np.median([
        np.median(spots.frame[:, 0] - scale * facing * (spots.root[:, 0] - root_middle))
        for spots in matches if len(spots.root)
    ]))


def _lifts(
    matches: list[Spots], boxes: np.ndarray, scale: float, ground: float, root_ground: float
) -> np.ndarray:
    """How high the subject jumps in every frame, in frame pixels.

    Its lowest point and most of its body both have to rise. A crouch counts as zero, which
    keeps the feet on the ground.
    """
    lifts = np.zeros(len(matches))
    for index, spots in enumerate(matches):
        if len(spots.root):
            standing = ground - scale * (root_ground - spots.root[:, 1])
            lifts[index] = min(ground - boxes[index, 3], np.median(standing - spots.frame[:, 1]))
    return lifts.clip(0)


def place_by_root(
    frames: list[np.ndarray],
    alphas: list[np.ndarray],
    root: np.ndarray,
    root_alpha: np.ndarray,
    sprite_height: int,
    remove_jumps: bool,
    size_adjustment: float = 1.0,
) -> Placement:
    """Lay an art pixel grid over the frames on which the root is sprite_height tall."""
    root_box = _box(root_alpha)
    found = [_box(alpha) for alpha in alphas]
    visible = [box for box in found if box is not None]
    if root_box is None or not visible:
        raise ValueError("Could not find the subject in the root frame or in the animation.")
    # An empty frame has nothing to place.
    boxes = np.array([visible[0] if box is None else box for box in found])
    root_height = root_box[3] - root_box[1]
    root_middle = (root_box[0] + root_box[2]) / 2

    # The lowest point, except for a stray frame or two.
    ground = float(np.percentile([box[3] for box in visible], 90))
    lifts = np.zeros(len(boxes))
    matches = match_spots(root[..., :3], root_alpha, [frame[..., :3] for frame in frames], alphas)
    scale = _measure_scale(matches, root_box) if matches else None
    if scale is None:
        log.warning(
            "[Stabilize Frames] the frames don't resemble the root enough, matching the height instead"
        )
        scale = float(np.median([box[3] - box[1] for box in visible])) / root_height
        center_x = float(np.median([(box[0] + box[2]) / 2 for box in visible]))
        if remove_jumps:
            lifts = (ground - boxes[:, 3]).clip(0)
    else:
        center_x = _center_x(matches, scale, root_middle)
        if remove_jumps:
            lifts = _lifts(matches, boxes, scale, ground, root_box[3])
    lifts = np.round(lifts)
    step = root_height * scale / sprite_height / size_adjustment

    # It stands on the second to last row of a canvas that is exactly sprite_height tall.
    pivot = np.array((center_x, ground - (sprite_height / 2 - 1) * step))
    boxes[:, [1, 3]] += lifts[:, None]
    before = np.ceil((pivot - boxes[:, :2].min(axis=0)) / step).astype(int) + 1
    after = np.ceil((boxes[:, 2:].max(axis=0) - pivot) / step).astype(int) + 1
    origins = np.tile(pivot - before * step, (len(boxes), 1))
    origins[:, 1] -= lifts
    return Placement(
        step=step,
        size=tuple(int(length) for length in before + after),
        pivot=tuple(int(length) for length in before),
        origins=origins,
        lifts=lifts / step,
    )


def crop_to_canvas(image: np.ndarray, placement: Placement, index: int) -> np.ndarray:
    """Cut the canvas out of a frame without resampling, transparent where it reaches outside."""
    width, height = (round(length * placement.step) for length in placement.size)
    left, top = np.round(placement.origins[index]).astype(int)
    canvas = np.zeros((height, width, *image.shape[2:]), image.dtype)
    x0, y0 = max(left, 0), max(top, 0)
    x1, y1 = min(left + width, image.shape[1]), min(top + height, image.shape[0])
    if x1 > x0 and y1 > y0:
        canvas[y0 - top : y1 - top, x0 - left : x1 - left] = image[y0:y1, x0:x1]
    return canvas
