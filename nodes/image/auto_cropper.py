from __future__ import annotations

import json
import logging
from collections.abc import Iterable

import cv2
import numpy as np
import torch

from ...utils import check_option, corner_pixels, parse_hex_color

Box = tuple[int, int, int, int]  # left, top, right, bottom

METHODS = ["bg_sub", "shared_bg_sub", "trim_bars"]
# Names that older workflows may still contain
RENAMED_METHODS = {
    "background_subtraction": "bg_sub",
    "sequence_bg_sub": "shared_bg_sub",
    "temporal_bg_sub": "shared_bg_sub",
    "shared_background": "shared_bg_sub",
    "letterbox": "trim_bars",
    "pillarbox": "trim_bars",
    "trim": "trim_bars",
    "bars": "trim_bars",
}


def _mask_box(mask: np.ndarray, min_pixels: int = 1) -> Box | None:
    """Bound the rows and columns that contain at least min_pixels set pixels."""
    rows = np.flatnonzero(np.count_nonzero(mask, axis=1) >= min_pixels)
    columns = np.flatnonzero(np.count_nonzero(mask, axis=0) >= min_pixels)
    if not rows.size or not columns.size:
        return None
    return int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1


def _differs_from(
    frame: np.ndarray, background: np.ndarray, sensitivity: float, low: float, high: float
) -> np.ndarray:
    """Mark pixels whose color is further from the background than the threshold."""
    distance = np.linalg.norm(frame[..., :3] - background, axis=2)
    return (distance > low + sensitivity * (high - low)).astype(np.uint8)


def _corner_color(frames: Iterable[np.ndarray]) -> np.ndarray:
    return np.median(np.concatenate([corner_pixels(frame[..., :3]) for frame in frames]), axis=0)


def _box_by_own_background(frame: np.ndarray, sensitivity: float) -> Box | None:
    mask = _differs_from(frame, _corner_color([frame]), sensitivity, 0.02, 0.25)
    # Close small holes, remove thin noise, then grow back over the subject's edge.
    ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ellipse)
    mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)))
    mask = cv2.dilate(mask, ellipse, iterations=2)
    return _mask_box(mask)


def _box_by_shared_background(
    frame: np.ndarray, background: np.ndarray, sensitivity: float
) -> Box | None:
    # Stricter than _box_by_own_background: noise in a single frame would otherwise
    # enlarge the crop of the whole batch.
    mask = _differs_from(frame, background, sensitivity, 40.0 / 255.0, 100.0 / 255.0)
    return _mask_box(mask, min_pixels=4)


def _bar_size(lines: np.ndarray, tolerance: float) -> int:
    """Count how many lines, starting at the edge, belong to a solid bar.

    A bar's lines match the first line's color and are uniform. Without the second
    test, a line of mixed content that averages out to the bar's color would count too.
    """
    edge_color = lines[0].mean(axis=0)
    for index, line in enumerate(lines):
        color = line.mean(axis=0)
        unevenness = np.abs(line - color).sum(axis=-1).max()
        if unevenness > tolerance or np.abs(color - edge_color).sum() > tolerance:
            return index
    return len(lines)


def _box_inside_bars(frame: np.ndarray, sensitivity: float) -> Box | None:
    """Trim solid letterbox and pillarbox bars; each edge is compared to its own color."""
    rows = (frame[..., :3] * 255).astype(np.uint8)
    columns = rows.transpose(1, 0, 2)
    # Rows of a real bar differed from its color by at most 5; the first row of
    # content by 60 or more. Lower sensitivity tolerates noisier bars.
    tolerance = 5.0 + (1.0 - sensitivity) * 45.0
    left, top, right, bottom = (
        # Also drop the blended line between the bar and the content.
        size + 1 if size else 0
        for size in (
            _bar_size(lines, tolerance) for lines in (columns, rows, columns[::-1], rows[::-1])
        )
    )
    box = (left, top, len(columns) - right, len(rows) - bottom)
    return box if box[0] < box[2] and box[1] < box[3] else None


def _find_content(frames: np.ndarray, method: str, sensitivity: float) -> Box:
    """Return one box that contains the content of every frame."""
    sensitivity = min(max(sensitivity, 0.0), 1.0)
    if method == "bg_sub":
        boxes = [_box_by_own_background(frame, sensitivity) for frame in frames]
    elif method == "shared_bg_sub":
        background = _corner_color(frames)
        boxes = [_box_by_shared_background(frame, background, sensitivity) for frame in frames]
    else:
        boxes = [_box_inside_bars(frame, sensitivity) for frame in frames]

    boxes = [box for box in boxes if box is not None]
    if not boxes:
        raise RuntimeError("No content detected in any frame")
    lefts, tops, rights, bottoms = zip(*boxes, strict=True)
    return min(lefts), min(tops), max(rights), max(bottoms)


def _read_bbox(bbox: str, width: int, height: int) -> tuple[Box, int]:
    """Return the box and padding of another Auto Cropper, scaled to this image size."""
    try:
        data = json.loads(bbox)
        left, top, box_width, box_height = (int(data[key]) for key in ("x", "y", "w", "h"))
        padding = (int(data["width"]) - box_width) // 2
        # Older bboxes do not say how large their image was.
        source_width = int(data.get("source_width", width))
        source_height = int(data.get("source_height", height))
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"bbox must come from another Auto Cropper, got: {bbox!r}") from error

    scale_x, scale_y = width / source_width, height / source_height
    box = (
        round(left * scale_x),
        round(top * scale_y),
        round((left + box_width) * scale_x),
        round((top + box_height) * scale_y),
    )
    if not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
        raise ValueError(f"bbox {box} does not fit in frames of {width}x{height}")
    return box, round(padding * (scale_x + scale_y) / 2)


def _pad(
    image: np.ndarray, left: int, top: int, right: int, bottom: int, color: np.ndarray | None
) -> np.ndarray:
    """Pad with a color or, if it is None, with the average color along each edge.

    Averages stay flat; repeating the actual edge pixels turns their noise into streaks.
    """
    height, width = image.shape[:2]
    padded = np.empty(
        (top + height + bottom, left + width + right, *image.shape[2:]), dtype=image.dtype
    )
    if color is not None:
        padded[:] = color
    else:
        rows = ((slice(0, top), image[0]), (slice(top + height, None), image[-1]))
        columns = (
            (slice(0, left), image[:, 0]),
            (slice(left + width, None), image[:, -1]),
        )
        for row, row_pixels in rows:
            padded[row] = row_pixels.mean(axis=0)
        for column, column_pixels in columns:
            padded[:, column] = column_pixels.mean(axis=0)
        for row, row_pixels in rows:
            for column, column_pixels in columns:
                padded[row, column] = (
                    row_pixels.mean(axis=0) + column_pixels.mean(axis=0)
                ) / 2
    padded[top : top + height, left : left + width] = image
    return padded


def _crop(
    image: np.ndarray,
    box: Box,
    padding: int,
    color: np.ndarray | None,
    keep_surroundings: bool,
) -> np.ndarray:
    """Crop to a box plus padding.

    keep_surroundings fills the padding with the image itself as far as it reaches.
    """
    height, width = image.shape[:2]
    left, top, right, bottom = box
    source = (0, 0, width, height) if keep_surroundings else box
    missing = (
        max(0, source[0] - (left - padding)),
        max(0, source[1] - (top - padding)),
        max(0, right + padding - source[2]),
        max(0, bottom + padding - source[3]),
    )
    padded = _pad(image[source[1] : source[3], source[0] : source[2]], *missing, color)

    x = left - padding - source[0] + missing[0]
    y = top - padding - source[1] + missing[1]
    return padded[y : y + bottom - top + 2 * padding, x : x + right - left + 2 * padding]


def _match_alpha(alpha: torch.Tensor | None, frames: np.ndarray) -> np.ndarray:
    """Return one alpha mask per frame, at the frames' size."""
    count, height, width = frames.shape[:3]
    if alpha is None:
        return np.ones((count, height, width), dtype=np.float32)

    masks = alpha.cpu().numpy()
    if masks.ndim == 4 and masks.shape[-1] == 1:
        masks = masks[..., 0]
    if masks.ndim != 3:
        raise ValueError(f"Expected alpha with shape (N, H, W), got {masks.shape}")
    if len(masks) not in (1, count):
        raise ValueError(
            f"alpha has {len(masks)} frames but frames has "
            f"{count}; frame counts must match (or alpha must have 1 frame)"
        )
    if masks.shape[1:] != (height, width):
        logging.warning(
            "[Auto Cropper] Resizing alpha from %s to match frames at %s",
            masks.shape[1:],
            (height, width),
        )
        masks = np.stack([cv2.resize(mask, (width, height)) for mask in masks])
    return np.broadcast_to(masks, (count, height, width))


class AutoCropperNode:
    CATEGORY = "image/transform"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("cropped_frames", "cropped_alpha", "bbox")
    FUNCTION = "auto_crop"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("IMAGE",),
                "method": (METHODS, {"default": "bg_sub"}),
                "sensitivity": (
                    "FLOAT",
                    {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05},
                ),
                "padding": (
                    "INT",
                    {"default": 5, "min": 0, "max": 500, "step": 1},
                ),
                "padding_color": (
                    "STRING",
                    {"default": "#000000"},
                ),
                "use_image_padding": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "If true, padding area is taken from the original frame when in bounds; "
                            "out-of-bounds area uses padding_color."
                        ),
                    },
                ),
                "pad_edge_pixel": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "If true, padding is filled with the averaged color along each edge of "
                            "the crop (not the literal edge pixels -- replicating exact pixels "
                            "streaks if the edge has any per-pixel noise or dither). Overrides "
                            "padding_color and use_image_padding when enabled."
                        ),
                    },
                ),
            },
            "optional": {
                "alpha": ("MASK",),
                "bbox": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": (
                            "The bbox of another Auto Cropper. Crops these frames to that same "
                            "area, padding included, instead of looking for content; method, "
                            "sensitivity and padding are ignored. Scales with the frame size."
                        ),
                    },
                ),
            },
        }

    def auto_crop(
        self,
        frames: torch.Tensor,
        method: str,
        sensitivity: float,
        padding: int,
        padding_color: str,
        use_image_padding: bool,
        pad_edge_pixel: bool = False,
        alpha: torch.Tensor | None = None,
        bbox: str | None = None,
    ):
        method = RENAMED_METHODS.get(method, method)
        check_option(method, "method", METHODS)
        images = frames.cpu().numpy()
        if images.ndim != 4:
            raise ValueError(f"Expected frames with shape (N, H, W, C), got {images.shape}")
        masks = _match_alpha(alpha, images)
        image_height, image_width = images.shape[1:3]
        if bbox is None:
            box = _find_content(images, method, sensitivity)
        else:
            box, padding = _read_bbox(bbox, image_width, image_height)

        image_fill = mask_fill = None
        if not pad_edge_pixel:
            mask_fill = np.float32(0.0)
            image_fill = np.zeros(images.shape[-1], dtype=np.float32)
            if images.shape[-1] >= 3:
                image_fill[:3] = np.array(parse_hex_color(padding_color)) / 255.0

        def crop(batch: np.ndarray, fill: np.ndarray | None) -> torch.Tensor:
            cropped = [_crop(item, box, padding, fill, use_image_padding) for item in batch]
            return torch.from_numpy(np.stack(cropped).astype(np.float32))

        cropped_frames = crop(images, image_fill)
        left, top, right, bottom = box
        used_bbox = {
            "x": left,
            "y": top,
            "w": right - left,
            "h": bottom - top,
            "width": cropped_frames.shape[2],
            "height": cropped_frames.shape[1],
            "source_width": image_width,
            "source_height": image_height,
        }
        return (cropped_frames, crop(masks, mask_fill), json.dumps(used_bbox))
