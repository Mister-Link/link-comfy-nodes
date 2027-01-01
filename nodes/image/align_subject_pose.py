"""Give a subject the size and place of the body in its pose images.

Frames of the same subject are matched by the spots they share, so it can be anything: a person,
a dog, a house. Skeleton drawings share no spots with a subject, and neither do two different
characters, so those are matched by the joints of the human body.
"""
from __future__ import annotations

import logging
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
from .spot_matching import Spots, load_model, match_spots, scale_of

log = logging.getLogger(__name__)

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
# Less than this in common, and the frames show another subject or another side of it.
MIN_SHARE = 0.18
# How clearly the spots must keep or swap their left and right to tell where it is facing.
CLEAR_FACING = 0.5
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


def _measure_character(image: np.ndarray) -> _Figure:
    mask = _character_mask(image)
    box = _bounding_box(mask)
    return _Figure(mask, box, _character_head(mask, box), Body())


def _measure_pose(pose: np.ndarray) -> _Figure | None:
    """Measure a skeleton render or a character frame; None if the frame is blank."""
    if not _is_skeleton(pose):
        return _measure_character(pose) if _character_mask(pose).any() else None
    mask = _skeleton_mask(pose)
    if not mask.any():
        return None
    body = skeleton_body(pose)
    body.head = _skeleton_head(mask)
    return _Figure(mask, _bounding_box(mask), body.head, body)


def _find_joints(
    subject_images: np.ndarray, subjects: list[_Figure],
    pose_images: np.ndarray, poses: list[_Figure | None], skeletons: bool,
) -> None:
    """Add the joints of every character. Skeletons have theirs already."""
    detector = load_detector()
    if detector is None:
        return  # outlines are compared instead
    for image, subject in zip(subject_images, subjects, strict=True):
        subject.body = character_body(detector, image, subject.box)
    for image, pose in zip(pose_images, poses, strict=True):
        if pose is not None and not (skeletons and _is_skeleton(image)):
            pose.body = character_body(detector, image, pose.box)

    # Comparing outlines would only guess here, and a wrong guess looks like a result.
    if any(len(subject.body.bones) < 2 for subject in subjects):
        raise ValueError(
            "Align Subject & Pose: skeletons can only be matched to a human body with visible legs, "
            "and none was found in the subject" if skeletons else
            "Align Subject & Pose: the subject and the pose frames have too little in common to match "
            "them, and the subject has no human body with visible legs to go by instead"
        )
    if not skeletons and not any(pose and len(pose.body.bones) >= 2 for pose in poses):
        raise ValueError(
            "Align Subject & Pose: the subject and the pose frames have too little in common to match "
            "them, and the frames show no human body with visible legs to go by instead"
        )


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


def _paired(index: int, subject_count: int, poses: list[_Figure | None]) -> list[int]:
    """Which poses belong to a subject; the shorter batch repeats.

    Blank frames are left out. A subject that only meets those gets all the other poses.
    """
    paired = [i % len(poses) for i in range(index, max(subject_count, len(poses)), subject_count)]
    visible = [i for i, pose in enumerate(poses) if pose is not None]
    return [i for i in paired if i in visible] or visible


def _match_batch(subjects: list[_Figure], poses: list[_Figure | None]) -> list[_Match]:
    """Match every subject to its poses by joints. One with several poses gets the median."""
    matches = []
    for s, subject in enumerate(subjects):
        targets = [poses[i] for i in _paired(s, len(subjects), poses)]
        scale = float(np.median([_scale(subject, pose) for pose in targets]))
        anchors = [_anchors(subject, pose) for pose in targets]
        x, y = np.median([there - scale * here for here, there in anchors], axis=0)
        center = float(np.median([there[0] for _, there in anchors]))
        matches.append(_Match(scale, float(x), float(y), center))
    return matches


def _place_by_spots(subject: _Figure, matches: list[Spots]) -> _Match | None:
    """Match a subject to frames of itself, or None if they have too little in common."""
    left, top, right, bottom = subject.box
    size = math.sqrt((right - left + 1) * (bottom - top + 1))
    scales = [scale_of(spots, size) if spots.share >= MIN_SHARE else None for spots in matches]
    found = [(scale, spots) for scale, spots in zip(scales, matches, strict=True) if scale]
    if not found or len(found) * 2 < len(matches):
        return None
    scale = float(np.median([scale for scale, _ in found]))

    turned = float(np.median([np.corrcoef(s.root[:, 0], s.frame[:, 0])[0, 1] for _, s in found]))
    facing = np.sign(turned) if abs(turned) > CLEAR_FACING else 0
    offsets = []
    for _, spots in found:
        # Facing the other way, every spot is on the other side of the body's middle.
        middle = np.median(spots.root[:, 0])
        x = np.median(spots.frame[:, 0] - scale * facing * (spots.root[:, 0] - middle))
        y = np.median(spots.frame[:, 1] - scale * spots.root[:, 1])
        offsets.append((x - scale * middle, y, x))
    x, y, center = np.median(offsets, axis=0)
    return _Match(scale, float(x), float(y), float(center))


def _match_frames(
    subject_images: np.ndarray, subjects: list[_Figure],
    pose_images: np.ndarray, poses: list[_Figure | None],
) -> list[_Match] | None:
    """Match subjects to frames by the spots they share, or None if any subject needs its joints."""
    model = load_model()
    if model is None:
        return None
    matches = []
    for s, (image, subject) in enumerate(zip(subject_images, subjects, strict=True)):
        paired = _paired(s, len(subjects), poses)
        spots = match_spots(
            image[..., :3], subject.mask.astype(np.float32),
            [pose_images[i][..., :3] for i in paired],
            [poses[i].mask.astype(np.float32) for i in paired],
            model,
        )
        match = _place_by_spots(subject, spots)
        if match is None:
            log.info("[Align Subject & Pose] subject %d has little in common with its frames, using joints", s + 1)
            return None
        matches.append(match)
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
    """Match each subject's size and position to its pose.

    Frames of the same subject are compared by the spots they share, like Stabilize Frames
    does, so any subject works, in any pose and facing either way. Skeletons and frames of
    another character are compared by human joints.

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

        poses = [_measure_pose(image) for image in pose_images]
        if not any(poses):
            raise ValueError(
                "Align Subject & Pose: every pose frame is blank (no skeleton or character found)"
            )
        subjects = [_measure_character(image) for image in subject_images]
        skeletons = any(
            pose is not None and _is_skeleton(image)
            for image, pose in zip(pose_images, poses, strict=True)
        )
        matches = None if skeletons else _match_frames(subject_images, subjects, pose_images, poses)
        if matches is None:
            _find_joints(subject_images, subjects, pose_images, poses, skeletons)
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
