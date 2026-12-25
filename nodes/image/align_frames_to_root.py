"""Align a frame batch to the scale and placement of a root frame."""

from __future__ import annotations

import cv2
import numpy as np
import torch

from ...utils import check_option, corner_pixels, image_batch

MATCH_AXES = ["Height (Y)", "Width (X)"]
SCALING_MODES = ["Precise", "Proportional"]

CANVAS_PADDING = 8
MAX_EDGE_POINTS = 20000

# Refining only corrects small registration errors. A worse starting score means the
# first frame is in a different pose than the root, which scaling must not try to fit.
MAX_REFINABLE_SCORE = 12.0
# (scale step, offset step) of each refinement pass
REFINEMENT_STEPS = ((0.01, 2.0), (0.003, 0.5), (0.001, 0.15), (0.0003, 0.05))
MAX_ROUNDS_PER_STEP = 8


def _subject_mask(frame: np.ndarray) -> np.ndarray:
    """Mark the largest connected region that isn't background."""
    subject = None
    if frame.shape[-1] > 3:
        alpha = frame[..., 3]
        low, high = np.percentile(alpha, (5, 95))
        if high - low > 0.05 and low < 0.95:
            subject = alpha > 0.05
    if subject is None:
        background = np.median(corner_pixels(frame[..., :3]), axis=0)
        subject = np.linalg.norm(frame[..., :3] - background, axis=2) > 0.08

    subject = subject.astype(np.uint8)
    subject = cv2.morphologyEx(subject, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    subject = cv2.morphologyEx(subject, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(subject, connectivity=8)
    if count <= 1:
        raise ValueError("Could not detect a foreground subject in the image.")
    areas = stats[1:, cv2.CC_STAT_AREA]
    if areas.max() < max(16, int(subject.size * 0.001)):
        raise ValueError("Could not detect a sufficiently large foreground subject.")
    return (labels == 1 + np.argmax(areas)).astype(np.uint8)


def _match_bounds(
    root_mask: np.ndarray, mask: np.ndarray, match_height: bool, proportional: bool
) -> np.ndarray:
    """Return the [scale x, scale y, offset x, offset y] that fits one subject's bounds to another's."""
    root_x, root_y, root_width, root_height = cv2.boundingRect(root_mask)
    x, y, width, height = cv2.boundingRect(mask)

    scale_x, scale_y = root_width / width, root_height / height
    if proportional:
        scale_x = scale_y = scale_y if match_height else scale_x

    # Line up the leading edge of the matched axis and the center of the other one.
    if match_height:
        offset_x = root_x + root_width / 2.0 - (x + width / 2.0) * scale_x
        offset_y = root_y - y * scale_y
    else:
        offset_x = root_x - x * scale_x
        offset_y = root_y + root_height / 2.0 - (y + height / 2.0) * scale_y
    return np.float32((scale_x, scale_y, offset_x, offset_y))


def _sample_distance(distance: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Sample a distance field at floating-point XY coordinates."""
    height, width = distance.shape
    valid = (
        (points[:, 0] >= 0.0)
        & (points[:, 0] < width - 1)
        & (points[:, 1] >= 0.0)
        & (points[:, 1] < height - 1)
    )
    points = points[valid]
    if len(points) == 0:
        return np.empty(0, dtype=np.float32)

    x = points[:, 0]
    y = points[:, 1]
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    dx = x - x0
    dy = y - y0
    return (
        (1.0 - dx) * (1.0 - dy) * distance[y0, x0]
        + dx * (1.0 - dy) * distance[y0, x0 + 1]
        + (1.0 - dx) * dy * distance[y0 + 1, x0]
        + dx * dy * distance[y0 + 1, x0 + 1]
    )


def _edge_points(mask: np.ndarray) -> np.ndarray:
    """Return the XY coordinates of a silhouette's edge, evenly thinned out if there are many."""
    edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    points = np.argwhere(edge)[:, ::-1].astype(np.float32)
    if len(points) > MAX_EDGE_POINTS:
        points = points[np.linspace(0, len(points) - 1, MAX_EDGE_POINTS, dtype=np.int32)]
    return points


def _refine(
    root_mask: np.ndarray, mask: np.ndarray, initial: np.ndarray, proportional: bool
) -> np.ndarray:
    """Nudge scale and offset until the two silhouettes' edges lie closest together.

    Rotation and shear are left out so that a pose change can't tilt or distort the batch.
    """
    root_points, points = _edge_points(root_mask), _edge_points(mask)
    root_distance, distance = (
        cv2.distanceTransform(1 - silhouette, cv2.DIST_L2, 3) for silhouette in (root_mask, mask)
    )

    def score(candidate: np.ndarray) -> float:
        """Average distance between the edges, measured in both directions."""
        scale, offset = candidate[:2], candidate[2:]
        forward = _sample_distance(root_distance, points * scale + offset)
        backward = _sample_distance(distance, (root_points - offset) / scale)
        if not len(forward) or not len(backward):
            return float("inf")
        return float(forward.mean() + backward.mean())

    best, best_score = initial, score(initial)
    if best_score > MAX_REFINABLE_SCORE:
        return initial

    low = np.float32((*(initial[:2] * 0.98), *(initial[2:] - 8.0)))
    high = np.float32((*(initial[:2] * 1.02), *(initial[2:] + 8.0)))
    for scale_step, offset_step in REFINEMENT_STEPS:
        steps = (scale_step, scale_step, offset_step, offset_step)
        for _ in range(MAX_ROUNDS_PER_STEP):
            improved = False
            for index in (0, 2, 3) if proportional else (0, 1, 2, 3):
                candidates = []
                for step in (-steps[index], steps[index]):
                    candidate = best.copy()
                    candidate[index] += step
                    candidate = np.clip(candidate, low, high)
                    if proportional:
                        candidate[1] = candidate[0]
                    candidates.append((score(candidate), candidate))
                candidate_score, candidate = min(candidates, key=lambda item: item[0])
                if candidate_score < best_score:
                    best, best_score, improved = candidate, candidate_score, True
            if not improved:
                break
    return best


def _shared_canvas(
    root_mask: np.ndarray, masks: list[np.ndarray], placement: np.ndarray
) -> tuple[tuple[int, int], np.ndarray]:
    """Size a canvas that fits the whole root frame and every aligned subject.

    Returns its (width, height) and the root frame's XY position on it.
    """
    scale, offset = placement[:2], placement[2:]
    low = np.zeros(2)
    high = np.array(root_mask.shape[::-1], dtype=np.float64)
    for mask in masks:
        x, y, width, height = cv2.boundingRect(mask)
        low = np.minimum(low, np.float32((x, y)) * scale + offset)
        high = np.maximum(high, np.float32((x + width, y + height)) * scale + offset)
    low = np.floor(low - CANVAS_PADDING)
    width, height = np.ceil(high + CANVAS_PADDING) - low
    return (int(width), int(height)), -low


def _border_color(frame: np.ndarray) -> list[float]:
    """Color for the area around a frame: its background, or transparent if that is see-through."""
    color = np.median(corner_pixels(frame), axis=0)
    if len(color) > 3:
        if color[3] < 0.5:
            return [0.0] * len(color)
        color[3:] = 1.0
    return color.tolist()


def _place(frame: np.ndarray, scale, offset, canvas_size: tuple[int, int]) -> np.ndarray:
    return cv2.warpAffine(
        frame,
        np.float32([[scale[0], 0.0, offset[0]], [0.0, scale[1], offset[1]]]),
        canvas_size,
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=_border_color(frame),
    )


class AlignFramesToRootNode:
    """Match a frame batch's subject scale and placement to a root image."""

    CATEGORY = "image/transform"
    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("aligned_root", "aligned_frames")
    FUNCTION = "align"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "root_frame": (
                    "IMAGE",
                    {
                        "tooltip": "This reference image aligns every frame in the animation, preventing noticeable position and scale differences between animations—for example, between a standing idle and a jump-start animation. Choose a root frame that represents the animation’s intended ‘home position’.",
                    },
                ),
                "frames": (
                    "IMAGE",
                    {
                        "tooltip": "Frame batch to align. The correction is estimated from its first frame and applied to every frame.",
                    },
                ),
                "match_axis": (
                    MATCH_AXES,
                    {
                        "default": "Height (Y)",
                        "tooltip": "In proportional mode, this dimension determines the shared scale. Height (Y) anchors their top edges and centers them on X; Width (X) anchors their left edges and centers them on Y.",
                    },
                ),
                "scaling_mode": (
                    SCALING_MODES,
                    {
                        "default": "Precise",
                        "tooltip": "Precise scales X and Y independently to match the root subject bounds. Proportional applies the selected match-axis scale to both dimensions to preserve the frame's aspect ratio.",
                    },
                ),
            },
        }

    def align(
        self,
        root_frame: torch.Tensor,
        frames: torch.Tensor,
        match_axis: str = "Height (Y)",
        scaling_mode: str = "Precise",
    ):
        check_option(match_axis, "match_axis", MATCH_AXES)
        check_option(scaling_mode, "scaling_mode", SCALING_MODES)
        root_batch = image_batch(root_frame, "root_frame")
        frames = image_batch(frames, "frames")
        for name, batch in (("root_frame", root_batch), ("frames", frames)):
            if batch.shape[-1] < 3:
                raise ValueError(f"{name} must have at least three image channels.")
        if root_batch.shape[-1] != frames.shape[-1]:
            raise ValueError(
                "root_frame and frames must have the same channel count; "
                f"received {root_batch.shape[-1]} and {frames.shape[-1]}."
            )

        root = root_batch[0].detach().cpu().numpy().astype(np.float32, copy=False)
        images = frames.detach().cpu().numpy().astype(np.float32, copy=False)
        root_mask = _subject_mask(root)
        masks = [_subject_mask(image) for image in images]

        # Measured on the first frame and applied to all, so the animation keeps its motion.
        proportional = scaling_mode == "Proportional"
        placement = _match_bounds(root_mask, masks[0], match_axis == "Height (Y)", proportional)
        placement = _refine(root_mask, masks[0], placement, proportional)
        canvas_size, root_offset = _shared_canvas(root_mask, masks, placement)

        scale, offset = placement[:2], placement[2:] + np.float32(root_offset)
        aligned_root = _place(root, (1.0, 1.0), root_offset, canvas_size)
        aligned = [_place(image, scale, offset, canvas_size) for image in images]
        return (
            torch.from_numpy(aligned_root[None]).to(frames),
            torch.from_numpy(np.stack(aligned)).to(frames),
        )
