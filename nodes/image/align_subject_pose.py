from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from nodes import MAX_RESOLUTION

from ...utils import check_option
from .body_joints import (
    Body,
    character_body,
    load_detector,
    scale_between,
    skeleton_body,
)

INTERPOLATION = {
    "nearest-exact": cv2.INTER_NEAREST,
    "bilinear": cv2.INTER_LINEAR,
    "area": cv2.INTER_AREA,
    "bicubic": cv2.INTER_CUBIC,
    "lanczos": cv2.INTER_LANCZOS4,
}
PROPORTION_MODES = ["pad_edge_pixel"]
# The sizes FluxKontextImageScale picks from: about one megapixel each, on a 16-pixel grid.
FLUX_SIZES = [
    (672, 1568),
    (688, 1504),
    (720, 1456),
    (752, 1392),
    (800, 1328),
    (832, 1248),
    (880, 1184),
    (944, 1104),
    (1024, 1024),
    (1104, 944),
    (1184, 880),
    (1248, 832),
    (1328, 800),
    (1392, 752),
    (1456, 720),
    (1504, 688),
    (1568, 672),
]
SKELETON_BACKGROUND = 20  # skeleton renders have a background at most this bright (0-255)

Box = tuple[int, int, int, int]  # x0, y0, x1, y1, including the last pixel


@dataclass
class _Figure:
    """A subject or pose, measured in its own image."""

    mask: np.ndarray
    box: Box
    head: tuple[float, float]  # from the outline, for when the joints cannot be found
    body: Body


@dataclass
class _Match:
    """Scale and x, y offset that put a subject on its poses, and the body's x position there."""

    scale: float
    x: float
    y: float
    center: float


def _edge_color(image: np.ndarray) -> np.ndarray:
    border = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])
    return np.median(border, axis=0).astype(np.float32)


def _is_skeleton(pose: np.ndarray) -> bool:
    """Tell skeleton renders from character frames by their nearly black background."""
    brightness = _edge_color(pose)[:3] @ np.array([0.299, 0.587, 0.114])
    return float(brightness) <= SKELETON_BACKGROUND / 255


def _character_mask(image: np.ndarray) -> np.ndarray:
    """Return the largest area that differs from the background."""
    distance = np.linalg.norm(image.astype(np.float32) - _edge_color(image), axis=2)
    mask = (distance > 18.0 / 255.0).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        return mask.astype(bool)
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def _skeleton_mask(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor((image * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    return gray > SKELETON_BACKGROUND


def _bounding_box(mask: np.ndarray) -> Box:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise ValueError("Could not find foreground content in the input image")
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _character_head(mask: np.ndarray, box: Box) -> tuple[float, float]:
    """Estimate the head position from the outline, whichever way the character faces."""
    _, top, _, bottom = box
    head_height = max(1, round((bottom - top + 1) * 0.18))
    _, xs = np.where(mask[top : top + head_height])
    return float(xs.mean()), top + (bottom - top) * 0.18


def _skeleton_head(mask: np.ndarray) -> tuple[float, float]:
    """Find the face drawn above the body, or else the top end of the body."""
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    areas, tops = stats[:, cv2.CC_STAT_AREA], stats[:, cv2.CC_STAT_TOP]
    body = 1 + int(np.argmax(areas[1:]))
    # Relative to the body, so that specks from resized landmarks do not count.
    minimum_area = max(4, areas[body] * 0.005)
    faces = [i for i in range(1, count) if tops[i] < tops[body] and areas[i] >= minimum_area]
    if faces:
        x, y = centroids[max(faces, key=lambda i: areas[i])]
        return float(x), float(y)

    # Some renderers join the head to the skeleton.
    head_height = max(1, round(stats[body, cv2.CC_STAT_HEIGHT] * 0.04))
    ys, xs = np.where(labels[tops[body] : tops[body] + head_height] == body)
    return float(xs.mean()), float(tops[body] + ys.mean())


def _measure_character(image: np.ndarray, detector) -> _Figure:
    mask = _character_mask(image)
    box = _bounding_box(mask)
    body = character_body(detector, image, box) if detector else Body()
    return _Figure(mask, box, _character_head(mask, box), body)


def _measure_pose(pose: np.ndarray, detector) -> _Figure | None:
    """Measure a skeleton render or a character frame; None if the frame is blank."""
    if not _is_skeleton(pose):
        return _measure_character(pose, detector) if _character_mask(pose).any() else None
    mask = _skeleton_mask(pose)
    if not mask.any():
        return None
    body = skeleton_body(pose)
    body.head = _skeleton_head(mask)
    return _Figure(mask, _bounding_box(mask), body.head, body)


def _scale(subject: _Figure, pose: _Figure) -> float:
    scale = scale_between(subject.body, pose.body)
    if scale is None:
        subject_height = subject.box[3] - subject.head[1]
        pose_height = pose.box[3] - pose.head[1]
        if subject_height <= 0 or pose_height <= 0:
            raise ValueError("Align Subject & Pose needs visible body content below each face")
        scale = pose_height / subject_height
    return scale


def _anchors(subject: _Figure, pose: _Figure) -> tuple[np.ndarray, np.ndarray]:
    """The same spot of the body in both images.

    The torso sits in the middle of the body whichever way it faces. The face sticks out to
    one side, so a subject looking the other way than its poses would land beside them.
    """
    if subject.body.torso and pose.body.torso:
        pair = subject.body.torso, pose.body.torso
    elif subject.body.head and pose.body.head:
        pair = subject.body.head, pose.body.head
    else:
        pair = subject.head, pose.head
    return np.array(pair[0]), np.array(pair[1])


def _match_batch(subjects: list[_Figure], poses: list[_Figure | None]) -> list[_Match]:
    """Match every subject to its poses; the shorter batch repeats.

    A subject with several poses gets the median. One that only meets blank frames is
    matched to all the others.
    """
    matches = []
    for s, subject in enumerate(subjects):
        pairs = range(s, max(len(subjects), len(poses)), len(subjects))
        paired = [poses[i % len(poses)] for i in pairs]
        targets = [p for p in paired if p is not None] or [p for p in poses if p is not None]
        scale = float(np.median([_scale(subject, pose) for pose in targets]))
        anchors = [_anchors(subject, pose) for pose in targets]
        x, y = np.median([there - scale * here for here, there in anchors], axis=0)
        center = float(np.median([there[0] for _, there in anchors]))
        matches.append(_Match(scale, float(x), float(y), center))
    return matches


def _fit_canvas(
    subjects: list[_Figure],
    matches: list[_Match],
    poses: list[_Figure | None],
    size: tuple[int, int],
    pad_factor: float,
) -> tuple[float, float, float]:
    """Return one scale and x, y offset that fit all subjects and poses on the canvas.

    Subjects get equal room on both sides of the body, so that the framing stays the same
    whichever way the face, hat or hair points.
    """

    def corners(box: Box) -> np.ndarray:
        # Boxes name the outermost pixels; extend them to the edges of those.
        return np.asarray(box).reshape(2, 2) + [[-0.5], [0.5]]

    boxes = [corners(pose.box) for pose in poses if pose is not None]
    for subject, match in zip(subjects, matches, strict=True):
        box = corners(subject.box) * match.scale + [match.x, match.y]
        reach = np.abs(box[:, 0] - match.center).max()
        box[:, 0] = match.center - reach, match.center + reach
        boxes.append(box)
    low = np.min([box[0] for box in boxes], axis=0)
    high = np.max([box[1] for box in boxes], axis=0)

    span = high - low
    padding = pad_factor * min(span)
    fit = min(size / (span + padding))
    dx, dy = (np.array(size) - 1) / 2 - fit * (low + high) / 2
    return fit, dx, dy


def _place(
    image: np.ndarray, transform, size: tuple[int, int], interpolation: int, fill: np.ndarray
) -> np.ndarray:
    scale, dx, dy = transform
    return cv2.warpAffine(
        image,
        np.array([[scale, 0.0, dx], [0.0, scale, dy]]),
        size,
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=fill.tolist(),
    )


def _wan_size(width: int, height: int) -> tuple[int, int]:
    """Same as WanVideoImageResizeToClosest: keep the area and aspect on a 16-pixel grid."""
    area, aspect = width * height, height / width
    return (
        max(16, int(np.sqrt(area / aspect) // 16) * 16),
        max(16, int(np.sqrt(area * aspect) // 16) * 16),
    )


def _flux_size(width: int, height: int) -> tuple[int, int]:
    """The Flux size closest in shape, like FluxKontextImageScale."""
    return min(FLUX_SIZES, key=lambda size: abs(width / height - size[0] / size[1]))


def _qwen_size(width: int, height: int) -> tuple[int, int]:
    """One megapixel in this shape on a 32-pixel grid, like Qwen Image Edit's own pipeline."""
    scale = math.sqrt(1024 * 1024 / (width * height))
    return tuple(max(32, round(side * scale / 32) * 32) for side in (width, height))


class AlignSubjectPoseNode:
    """Match each subject's body size and torso position to its pose.

    Size comes from bone lengths, so crouched and jumping poses keep the right scale.
    Position comes from the torso, so it does not matter which way either of them faces.
    If the joints cannot be found, the outlines and heads are compared instead.

    Returns one image per subject. All subjects and skeletons are framed together, so the
    crop stays fixed throughout the batch.
    """

    CATEGORY = "image/transform"
    FUNCTION = "align_subject_pose"
    RETURN_TYPES = ("IMAGE", "IMAGE", "FLOAT", "INT", "INT")
    RETURN_NAMES = ("aligned_subject", "pose", "scale", "width", "height")

    @classmethod
    def INPUT_TYPES(cls):
        generation_size = (
            "Output size. wan: width x height on a 16-pixel grid. flux: the one-megapixel Flux size "
            "closest in shape to width x height. qwen: one megapixel in the shape of width x height, on "
            "a 32-pixel grid. none: the size of the pose images."
        )
        return {
            "required": {
                "subject_imgs": ("IMAGE", {"tooltip": "Batch of subject images (1 or more)."}),
                "pose_imgs": ("IMAGE", {"tooltip": "Batch of pose images (1 or more), paired with subject_imgs by index."}),
                "width": (
                    "INT",
                    {"default": 688, "min": 1, "max": MAX_RESOLUTION, "step": 1, "tooltip": generation_size},
                ),
                "height": (
                    "INT",
                    {"default": 1504, "min": 1, "max": MAX_RESOLUTION, "step": 1, "tooltip": generation_size},
                ),
                "upscale_method": (
                    list(INTERPOLATION),
                    {"default": "bilinear"},
                ),
                "keep_proportion": (
                    PROPORTION_MODES,
                    {"default": "pad_edge_pixel"},
                ),
                "divisible_by": (
                    "INT",
                    {"default": 1, "min": 1, "max": 512, "step": 1, "tooltip": "Retained for saved workflows. WAN uses its 16-pixel grid."},
                ),
                "device": (["cpu", "gpu"], {"default": "gpu", "tooltip": "Retained for saved workflows. Alignment uses OpenCV on CPU."}),
                "format": (
                    ["none", "flux", "qwen", "wan"],
                    {
                        "default": "none",
                        "tooltip": generation_size,
                    },
                ),
                "pad_factor": (
                    "FLOAT",
                    {
                        "default": 0.1,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Total extra padding as a fraction of the shorter content dimension, split equally between opposite sides. The output aspect ratio can require more space on one axis.",
                    },
                ),
            }
        }

    def align_subject_pose(
        self,
        subject_imgs: torch.Tensor,
        pose_imgs: torch.Tensor,
        width: int,
        height: int,
        upscale_method: str,
        keep_proportion: str,
        divisible_by: int,
        device: str,
        format: str,
        pad_factor: float,
    ):
        check_option(keep_proportion, "keep_proportion", PROPORTION_MODES)
        source_size = (pose_imgs.shape[2], pose_imgs.shape[1])
        if format == "wan":
            size = _wan_size(width, height)
        elif format == "flux":
            size = _flux_size(width, height)
        elif format == "qwen":
            size = _qwen_size(width, height)
        else:
            size = source_size
        interpolation = INTERPOLATION[upscale_method]
        subject_images = subject_imgs.detach().float().cpu().numpy()
        pose_images = pose_imgs.detach().float().cpu().numpy()

        detector = load_detector()
        poses = [_measure_pose(image, detector) for image in pose_images]
        if not any(poses):
            raise ValueError(
                "Align Subject & Pose: every pose frame is blank (no skeleton or character found)"
            )
        subjects = [_measure_character(image, detector) for image in subject_images]
        matches = _match_batch(subjects, poses)
        fit, dx, dy = _fit_canvas(subjects, matches, poses, size, pad_factor)

        aligned = []
        for image, subject, match in zip(subject_images, subjects, matches, strict=True):
            transform = (fit * match.scale, fit * match.x + dx, fit * match.y + dy)
            background = _edge_color(image)
            placed = _place(image, transform, size, interpolation, background)
            # Fill everything around the subject, not only what lies outside its image.
            mask = subject.mask.astype(np.float32)
            alpha = _place(mask, transform, size, interpolation, np.zeros(1)).clip(0.0, 1.0)
            alpha = alpha[..., None]
            aligned.append((background * (1.0 - alpha) + placed * alpha).clip(0.0, 1.0))

        if size == source_size and (fit, dx, dy) == (1, 0, 0):
            framed_poses = pose_imgs
        else:
            framed_poses = torch.from_numpy(
                np.stack(
                    [
                        _place(image, (fit, dx, dy), size, interpolation, _edge_color(image))
                        for image in pose_images
                    ]
                ).clip(0.0, 1.0)
            )
        scale = fit * float(np.mean([match.scale for match in matches]))
        return torch.from_numpy(np.stack(aligned)), framed_poses, scale, *size
