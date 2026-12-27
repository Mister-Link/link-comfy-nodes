"""Give every animation of a character the same size and the same place in the game.

A pose changes how tall and wide a character looks, so neither can tell how large it was
drawn. Bones keep their length. Measuring them in the animation and in one root image, which
all animations share, gives the size of an art pixel in the animation's own pixels.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from .body_joints import HIPS, MIN_SCORE, SHOULDERS, Body, detect, load_detector, measure_body, scale_between

log = logging.getLogger(__name__)

# Separate parts smaller than this share of the body are specks left over from keying.
MIN_PART = 0.0005
# How far the nose is in front of the ears in a side view, relative to body height.
SIDE_VIEW = 0.03


@dataclass
class Figure:
    """One image of the character, in that image's pixels."""

    # left, top, right, bottom
    box: tuple[int, int, int, int]
    torso: tuple[float, float]
    # -1 looks left, 1 looks right, 0 is a front or back view
    facing: float
    body: Body

    @property
    def height(self) -> int:
        return self.box[3] - self.box[1]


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
    """Clear everything but the character and larger separate parts, like a hat or a prop."""
    solid = (alpha >= 0.5).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    if count <= 1:
        return np.zeros_like(alpha)
    areas = stats[:, cv2.CC_STAT_AREA].copy()
    areas[0] = 0
    kept = (areas >= max(4, areas.max() * MIN_PART))[labels].astype(np.uint8)
    return alpha * cv2.dilate(kept, np.ones((5, 5), np.uint8))


def _figure(session, rgb: np.ndarray, alpha: np.ndarray) -> Figure | None:
    x, y, width, height = cv2.boundingRect((alpha >= 0.5).astype(np.uint8))
    if not width:
        return None
    box = (x, y, x + width, y + height)
    center = (x + width / 2, y + height / 2)
    if session is None:
        return Figure(box, center, 0.0, Body())

    on_gray = rgb * alpha[..., None] + 0.5 * (1 - alpha[..., None])
    points, scores = detect(session, on_gray, (x, y, x + width - 1, y + height - 1))
    corners = [*SHOULDERS, *HIPS]
    torso = points[corners].mean(0) if (scores[corners] >= MIN_SCORE).all() else center
    nose, ears = points[0], points[[3, 4]].mean(0)
    facing = np.clip((nose[0] - ears[0]) / (SIDE_VIEW * height), -1, 1)
    return Figure(box, (float(torso[0]), float(torso[1])), float(facing), measure_body(points, scores))


def _typical_body(figures: list[Figure]) -> Body:
    """Median length of every bone, so that a few misread frames don't matter."""
    lengths: dict[str, list[float]] = {}
    for figure in figures:
        for name, length in figure.body.bones.items():
            lengths.setdefault(name, []).append(length)
    return Body({name: float(np.median(values)) for name, values in lengths.items()})


def _lifts(figures: list[Figure], ground: float, standing: float) -> np.ndarray:
    """How high the character jumps in every frame, in frame pixels.

    Both the feet and the torso have to rise: a tucked leg alone isn't a jump, nor is
    standing on the toes. A crouch counts as zero, which keeps the feet on the ground.
    """
    feet = np.array([ground - figure.box[3] for figure in figures])
    torso = np.array([ground - figure.torso[1] - standing for figure in figures])
    return np.minimum(feet, torso).clip(0)


def place_by_root(
    frames: list[np.ndarray],
    alphas: list[np.ndarray],
    root: np.ndarray,
    root_alpha: np.ndarray,
    sprite_height: int,
    remove_jumps: bool,
) -> Placement:
    """Lay an art pixel grid over the frames on which the root is sprite_height tall."""
    session = load_detector()
    root_figure = _figure(session, root[..., :3], root_alpha)
    found = [_figure(session, frame[..., :3], alpha) for frame, alpha in zip(frames, alphas, strict=True)]
    figures = [figure for figure in found if figure is not None]
    if root_figure is None or not figures:
        raise ValueError("Could not find the character in the root frame or in the animation.")
    # An empty frame has nothing to place.
    found = [figure or figures[0] for figure in found]

    enlarge = scale_between(_typical_body(figures), root_figure.body)
    if enlarge is None:
        log.warning("[Stabilize Frames] no body found, matching the visible height instead")
        enlarge = root_figure.height / float(np.median([figure.height for figure in figures]))
    step = root_figure.height / enlarge / sprite_height

    # The lowest point of the feet, except for a stray frame or two.
    ground = float(np.percentile([figure.box[3] for figure in figures], 90))
    lifts = np.zeros(len(found))
    if remove_jumps:
        standing = (root_figure.box[3] - root_figure.torso[1]) / enlarge
        lifts = np.round(_lifts(found, ground, standing))

    # The root's middle is the body's center. An animation is lined up with it by the torso,
    # because hair and limbs reach further out on one side in some poses.
    torso_x = float(np.median([figure.torso[0] for figure in figures]))
    facing = float(np.median([figure.facing for figure in figures]))
    middle = (root_figure.box[0] + root_figure.box[2]) / 2 - root_figure.torso[0]
    if root_figure.facing:
        middle *= np.clip(facing / root_figure.facing, -1, 1)
    # The feet stand on the second to last row of a canvas that is exactly sprite_height tall.
    pivot = np.array((torso_x + middle / enlarge, ground - (sprite_height / 2 - 1) * step))

    boxes = np.array([figure.box for figure in found], dtype=np.float64)
    boxes[:, [1, 3]] += lifts[:, None]
    before = np.ceil((pivot - boxes[:, :2].min(axis=0)) / step).astype(int) + 1
    after = np.ceil((boxes[:, 2:].max(axis=0) - pivot) / step).astype(int) + 1
    origins = np.tile(pivot - before * step, (len(found), 1))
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
