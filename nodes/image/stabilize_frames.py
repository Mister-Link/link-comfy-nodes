from __future__ import annotations

import json
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .align_frames_to_root import subject_mask
from .sprite_root import crop_to_canvas, place_by_root, without_specks

# Transparent border around the content. Lanczos resampling rings a few pixels beyond it.
PADDING = 4

# Shifts measured with less confidence than this (occlusion, blur, little texture) are
# ignored. Positions add up over time, so one bad shift would move every later frame.
MIN_CONFIDENCE = 0.10

# Averaging over five frames removes the sub-pixel noise in the measured positions but
# keeps the broad movement of a jump.
SMOOTHING_WINDOW = 5

VISIBLE = 1.0 / 255.0


@dataclass
class _Subject:
    alpha: np.ndarray
    # Alpha of the largest connected part only, used to measure movement
    tracked_alpha: np.ndarray
    # left, top, right, bottom of everything visible, including detached hats or props
    box: tuple[int, int, int, int]


def _find_subject(mask: np.ndarray) -> _Subject:
    height, width = mask.shape
    # An image without alpha arrives with an all-zero mask, which means "no mask".
    if not np.any(np.abs(mask) > VISIBLE):
        opaque = np.ones_like(mask)
        return _Subject(opaque, opaque, (0, 0, width, height))

    # Masks may mark either the subject or the background; the border shows which.
    levels = np.clip(mask * 255, 0, 255).astype(np.uint8)
    _, binary = cv2.threshold(levels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([binary[0], binary[-1], binary[:, 0], binary[:, -1]])
    marks_background = np.median(border) > 127
    alpha = 1.0 - mask if marks_background else mask
    foreground = ((binary == 255) != marks_background).astype(np.uint8)

    left, top, box_width, box_height = cv2.boundingRect((alpha > VISIBLE).astype(np.uint8))
    # A frame that is hidden completely has no size of its own to contribute.
    box = (left, top, left + box_width, top + box_height) if box_width else (0, 0, width, height)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
    if count <= 1:
        return _Subject(alpha, alpha, box)
    largest = (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return _Subject(alpha, alpha * cv2.dilate(largest, ellipse).astype(np.float32), box)


def _tracking_image(frame: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Combine shape and brightness, blurred so that pixel noise doesn't register as motion."""
    luminance = frame[..., :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    signal = 0.35 * alpha + 0.65 * luminance * alpha
    return cv2.GaussianBlur(signal.astype(np.float32), (0, 0), 2.0)


def _smooth(positions: np.ndarray) -> np.ndarray:
    """Moving average that holds the first and last position instead of wrapping around."""
    if len(positions) <= SMOOTHING_WINDOW:
        return positions
    margin = SMOOTHING_WINDOW // 2
    kernel = np.ones(SMOOTHING_WINDOW, dtype=np.float32) / SMOOTHING_WINDOW
    padded = np.pad(positions, ((margin, margin), (0, 0)), mode="edge")
    return np.stack([np.convolve(axis, kernel, mode="valid") for axis in padded.T], axis=1)


def _measure_positions(frames: list[np.ndarray], alphas: list[np.ndarray]) -> np.ndarray:
    """Measure where the subject is in each frame, relative to its median position."""
    images = [_tracking_image(*pair) for pair in zip(frames, alphas, strict=True)]
    height, width = images[0].shape
    window = cv2.createHanningWindow((width, height), cv2.CV_32F)

    positions = np.zeros((len(images), 2), dtype=np.float32)
    for index in range(1, len(images)):
        shift, confidence = cv2.phaseCorrelate(images[index - 1], images[index], window)
        positions[index] = positions[index - 1]
        if np.float32(confidence) >= MIN_CONFIDENCE:
            positions[index] += np.float32(shift)
    return _smooth(positions - np.median(positions, axis=0))


def _parse_anchor(anchor, width: int, height: int) -> np.ndarray | None:
    """Read an anchor from Load Folder with Anchor, scaled to the current frame size.

    Anything that isn't an anchor counts as "no anchor".
    """
    if not anchor:
        return None
    try:
        data = json.loads(anchor) if isinstance(anchor, str) else anchor
        point = data.get("anchor", data)
        source = data.get("sourceSize", {})
        return np.float32(
            (
                float(point["x"]) * width / max(1.0, float(source.get("w", width))),
                float(point["y"]) * height / max(1.0, float(source.get("h", height))),
            )
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def _match_masks(mask: torch.Tensor, frames: np.ndarray) -> np.ndarray:
    masks = mask.detach().cpu().numpy().astype(np.float32)
    if masks.ndim == 4:
        masks = masks[..., 0]
    if len(masks) == 1:
        masks = np.repeat(masks, len(frames), axis=0)
    if len(frames) != len(masks):
        raise ValueError(f"Frame count mismatch: image={len(frames)}, mask={len(masks)}")
    if frames.shape[1:3] != masks.shape[1:3]:
        raise ValueError(f"Frame size mismatch: image={frames.shape[1:3]}, mask={masks.shape[1:3]}")
    return masks


def _root_alpha(root: np.ndarray, root_mask: torch.Tensor | None) -> np.ndarray:
    """Find the subject in the root frame, by its mask if there is one, else by its background."""
    if root_mask is not None:
        mask = root_mask.detach().cpu().numpy().astype(np.float32).reshape(-1, *root_mask.shape[-2:])[0]
        # Load Image gives an empty 64x64 mask for a picture without transparency.
        if mask.shape == root.shape[:2] and mask.max() - mask.min() > 0.5:
            return without_specks(_find_subject(mask).alpha)
    return subject_mask(root).astype(np.float32)


def _rounded_point(point: np.ndarray) -> dict[str, int]:
    return {"x": round(float(point[0])), "y": round(float(point[1]))}


class StabilizeFramesNode:
    """Remove jitter from an animation, or pin it to a fixed anchor point.

    Without an anchor, the frames are scaled to fill the canvas, their movement is
    measured and cancelled, and the result is centered. With an anchor, every frame
    stays exactly where it is, so the anchor lands on the same spot throughout.
    Both crop the empty space around the content.

    With a root frame, neither applies. The frames keep their own pixels, and the canvas is
    laid out so that the subject has the root's size and stands where the root stands, in
    every animation. Width and height are the canvas size in art pixels for Pixel Art Studio.
    """

    CATEGORY = "Image/Animation"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "INT", "INT")
    RETURN_NAMES = ("frames", "masks", "stabilization_metadata", "width", "height")
    FUNCTION = "stabilize"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
            },
            "optional": {
                "anchor": ("STRING", {"default": ""}),
                "root_frame": ("IMAGE", {
                    "tooltip": "One clear image of the subject at rest, the same one for all of its "
                               "animations. Curled up or mid-leap makes a poor root. Works for "
                               "people, animals, plants, buildings and objects. Sets the size and "
                               "position. Replaces the anchor.",
                }),
                "root_mask": ("MASK", {
                    "tooltip": "Only needed if the root frame is transparent. A plain background "
                               "is recognized without it.",
                }),
                "sprite_height": ("INT", {
                    "default": 160, "min": 8, "max": 4096,
                    "tooltip": "How tall the root frame's subject is in the game, in pixels. "
                               "Other poses come out as tall as they really are next to it.",
                }),
                "remove_jumps": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Turn on for a jump, where the game moves the subject up. Takes "
                               "the height out of the frames and records it as motionOffset. "
                               "Crouching stays. Leave off for a run, or it loses its bounce.",
                }),
                "size_adjustment": ("FLOAT", {
                    "default": 1.0, "min": 0.5, "max": 2.0, "step": 0.01,
                    "tooltip": "Only if this animation still looks too large or small in the game: "
                               "1.03 makes it 3% larger, with its feet staying on the ground.",
                }),
            },
        }

    def stabilize(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
        anchor: str = "",
        root_frame: torch.Tensor | None = None,
        root_mask: torch.Tensor | None = None,
        sprite_height: int = 160,
        remove_jumps: bool = False,
        size_adjustment: float = 1.0,
    ):
        frames = image.detach().cpu().numpy().astype(np.float32)
        masks = _match_masks(mask, frames)
        if root_frame is not None:
            root = root_frame[0].detach().cpu().numpy().astype(np.float32)
            root_alpha = _root_alpha(root, root_mask)
            return self._stabilize_by_root(
                frames, masks, root, root_alpha, sprite_height, remove_jumps, size_adjustment
            )
        height, width = frames.shape[1:3]
        anchor_point = _parse_anchor(anchor, width, height)

        subjects = [_find_subject(frame_mask) for frame_mask in masks]
        images, alphas = list(frames), [subject.alpha for subject in subjects]
        if not any(np.any(alpha > VISIBLE) for alpha in alphas):
            raise ValueError("The mask hides every frame completely.")
        boxes = np.array([subject.box for subject in subjects], dtype=np.float64)
        scale = 1.0
        positions = np.zeros((len(frames), 2), dtype=np.float32)

        if anchor_point is None:
            box_sizes = (boxes[:, 2:] - boxes[:, :2]).max(axis=0)
            scale = float(min((np.array((width, height)) - 2 * PADDING) / box_sizes))
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            tracked = [cv2.resize(subject.tracked_alpha, size) for subject in subjects]
            images = [cv2.resize(frame, size, interpolation=cv2.INTER_LANCZOS4) for frame in images]
            alphas = [cv2.resize(alpha, size) for alpha in alphas]
            positions = _measure_positions(images, tracked)

        # Bounds of the content once every frame has been moved back into place
        placed = (boxes * scale).astype(np.float32) - np.tile(positions, 2)
        low = placed[:, :2].min(axis=0).astype(np.float64)
        high = placed[:, 2:].max(axis=0).astype(np.float64)
        offset = np.zeros(2)
        if anchor_point is None:
            canvas = np.array((width, height))
            offset = PADDING + (canvas - 2 * PADDING - (high - low)) / 2.0 - low

        # Crop to the content, or grow the canvas where it now extends past the edge.
        origin = np.floor(low + offset).astype(int) - PADDING
        output_width, output_height = (
            int(length) for length in np.ceil(high + offset).astype(int) + PADDING - origin
        )

        def place(source: np.ndarray, position: np.ndarray, interpolation: int) -> np.ndarray:
            x, y = np.float32(offset) - position - np.float32(origin)
            transform = np.float32([[1, 0, x], [0, 1, y]])
            return cv2.warpAffine(
                source, transform, (output_width, output_height), flags=interpolation
            )

        output_masks = np.stack(
            [place(*pair, cv2.INTER_LINEAR) for pair in zip(alphas, positions, strict=True)]
        )
        output_colors = np.stack(
            [
                place(source[..., :3], position, cv2.INTER_LANCZOS4)
                for source, position in zip(images, positions, strict=True)
            ]
        )
        output = np.concatenate([output_colors, output_masks[..., None]], axis=-1)

        # The game places a sprite by its physics body, i.e. the center of the canvas.
        if anchor_point is None:
            pivot = _rounded_point(np.array((width, height)) / 2.0 - origin)
        else:
            pivot = _rounded_point(np.array((output_width, output_height)) / 2.0)
        size = {"w": output_width, "h": output_height}
        metadata = {
            "format": "link-comfy-nodes/stabilization-v1",
            "root": {"type": "physics_body_center", **pivot},
            # motionOffset is only a record of what was removed; the game must not add it back.
            "rootMotion": False,
            "sourceSize": size,
            "pivot": pivot,
            "frames": [
                {
                    "index": index,
                    "spriteSourceSize": {"x": 0, "y": 0, **size},
                    # In pixels of the original frames
                    "motionOffset": {"x": float(x), "y": float(y)},
                }
                for index, (x, y) in enumerate(positions / scale)
            ],
        }
        if anchor_point is not None:
            metadata["anchor"] = _rounded_point(anchor_point - origin)

        return (
            torch.from_numpy(output).to(image),
            torch.from_numpy(output_masks).to(mask),
            json.dumps(metadata),
            output_width,
            output_height,
        )

    def _stabilize_by_root(
        self, frames, masks, root, root_alpha, sprite_height, remove_jumps, size_adjustment
    ):
        alphas = [without_specks(_find_subject(frame_mask).alpha) for frame_mask in masks]
        placement = place_by_root(
            list(frames), alphas, root, root_alpha, sprite_height, remove_jumps, size_adjustment
        )
        output = np.stack([
            crop_to_canvas(np.dstack([frame[..., :3], alpha]), placement, index)
            for index, (frame, alpha) in enumerate(zip(frames, alphas, strict=True))
        ])
        width, height = placement.size
        size = {"w": width, "h": height}
        pivot = {"x": placement.pivot[0], "y": placement.pivot[1]}
        metadata = {
            "format": "link-comfy-nodes/stabilization-v1",
            "root": {"type": "physics_body_center", **pivot},
            "rootMotion": False,
            # Everything here is in art pixels already, at the size the game shows them.
            "sizedByRoot": True,
            "sourceSize": size,
            "pivot": pivot,
            "frames": [
                {
                    "index": index,
                    "spriteSourceSize": {"x": 0, "y": 0, **size},
                    "motionOffset": {"x": 0.0, "y": round(0.0 - float(lift), 3)},
                }
                for index, lift in enumerate(placement.lifts)
            ],
        }
        return (
            torch.from_numpy(output),
            torch.from_numpy(output[..., 3].copy()),
            json.dumps(metadata),
            width,
            height,
        )
