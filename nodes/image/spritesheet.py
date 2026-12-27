from __future__ import annotations

import json
import math

import numpy as np
import torch


def _first(value, default=""):
    """INPUT_IS_LIST wraps every widget value in a list."""
    if isinstance(value, (list, tuple)):
        return value[0] if value else default
    return value


def _flatten_frames(value) -> list[np.ndarray]:
    """Collect every (H, W, C) frame from nested lists of image batches."""
    if isinstance(value, (list, tuple)):
        return [frame for item in value for frame in _flatten_frames(item)]
    batch = value.detach().cpu().float()
    if batch.ndim == 3:
        batch = batch.unsqueeze(0)
    if batch.ndim != 4:
        raise ValueError("Expected frames with shape (N, H, W, C)")
    return list(batch.numpy())


def _load_stabilization(text: str, frames: list[np.ndarray]) -> dict | None:
    """Read Stabilize Frames metadata, scaled to the size the frames have now."""
    if not text:
        return None
    try:
        stabilization = json.loads(text)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError("stabilization_metadata must be valid JSON") from error
    if stabilization.get("format") != "link-comfy-nodes/stabilization-v1":
        raise ValueError("Unsupported stabilization metadata format")
    if len(stabilization["frames"]) != len(frames):
        raise ValueError("Stabilization metadata frame count must match the image batch")

    # Pixel art or resize nodes usually run between Stabilize Frames and this one.
    height, width = frames[0].shape[:2]
    scale_x = width / stabilization["sourceSize"]["w"]
    scale_y = height / stabilization["sourceSize"]["h"]
    pivot = stabilization["pivot"]
    return {
        "height": height,
        "sized_by_root": stabilization.get("sizedByRoot", False),
        "pivot": {"x": round(pivot["x"] * scale_x), "y": round(pivot["y"] * scale_y)},
        "motion": [
            {
                "x": frame["motionOffset"]["x"] * scale_x,
                "y": frame["motionOffset"]["y"] * scale_y,
            }
            for frame in stabilization["frames"]
        ],
    }


def _calibration(frames: list[np.ndarray], canvas_height: int, pivot_y: int) -> dict:
    """Work out the scale and offset at which the game draws this animation.

    Poses fill their canvas to different degrees. Scaling the median visible height to
    the full canvas, with the feet on its bottom edge, keeps the character the same size
    in every animation. Height sets both scales because a pose's width says nothing
    about the character's size.
    """
    heights, bottoms = [], []
    for frame in frames:
        if frame.shape[-1] < 4:
            continue
        rows = np.flatnonzero((frame[..., 3] > 0.05).any(axis=1))
        if rows.size:
            heights.append(rows[-1] - rows[0] + 1)
            bottoms.append(rows[-1] + 1)
    if not heights:
        return {"offset_x": 0, "offset_y": 0, "scale_x": 1, "scale_y": 1}

    scale = canvas_height / float(np.median(heights))
    offset_y = (canvas_height - 1.0 - pivot_y) - (float(np.median(bottoms)) - pivot_y) * scale
    return {
        "offset_x": 0,
        "offset_y": round(offset_y, 6) or 0,
        "scale_x": round(scale, 6),
        "scale_y": round(scale, 6),
    }


def _choose_columns(count: int, width: int, height: int, target_ratio: float) -> int:
    """Return the column count whose sheet comes closest to the target aspect ratio."""

    def difference(columns: int) -> float:
        rows = math.ceil(count / columns)
        return abs((columns * width) / (rows * height) - target_ratio)

    return min(range(1, count + 1), key=difference)


class SpritesheetBuilderNode:
    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("spritesheet", "frames", "metadata")
    FUNCTION = "build_spritesheet"
    CATEGORY = "image/transform"
    INPUT_IS_LIST = True

    ASPECT_RATIOS = {
        "1:1 (Square)": 1 / 1,
        "4:3 (Landscape)": 4 / 3,
        "3:4 (Portrait)": 3 / 4,
        "16:9 (Landscape)": 16 / 9,
        "9:16 (Portrait)": 9 / 16,
    }

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("IMAGE",),
                "aspect_ratio": (list(cls.ASPECT_RATIOS),),
            },
            "optional": {
                "stabilization_metadata": ("STRING", {"forceInput": True}),
            },
        }

    def build_spritesheet(self, frames, aspect_ratio="1:1 (Square)", stabilization_metadata=""):
        images = _flatten_frames(frames)
        if not images:
            raise ValueError("Expected at least one frame")
        stabilization = _load_stabilization(_first(stabilization_metadata), images)

        # Frames keep their own size; smaller ones sit in the top left of their cell.
        count = len(images)
        height = max(image.shape[0] for image in images)
        width = max(image.shape[1] for image in images)
        channels = 4 if any(image.shape[-1] == 4 for image in images) else 3
        columns = _choose_columns(count, width, height, self.ASPECT_RATIOS[_first(aspect_ratio)])
        rows = math.ceil(count / columns)

        cells = np.zeros((rows * columns, height, width, channels), dtype=np.float32)
        records = []
        for index, image in enumerate(images):
            image_height, image_width, image_channels = image.shape
            cell = cells[index, :image_height, :image_width]
            cell[..., 3:] = 1.0
            cell[..., : min(image_channels, channels)] = image[..., :channels]

            row, column = divmod(index, columns)
            size = {"w": image_width, "h": image_height}
            record = {"frame": {"x": column * width, "y": row * height, **size}}
            if stabilization:
                record["spriteSourceSize"] = {"x": 0, "y": 0, **size}
                record["pivot"] = stabilization["pivot"]
                record["motionOffset"] = stabilization["motion"][index]
            records.append(record)

        sheet = (
            cells.reshape(rows, columns, height, width, channels)
            .transpose(0, 2, 1, 3, 4)
            .reshape(rows * height, columns * width, channels)
        )
        metadata = {
            "spritesheet": {
                "width": columns * width,
                "height": rows * height,
                "rows": rows,
                "columns": columns,
                "frame_width": width,
                "frame_height": height,
                "frame_count": count,
            },
            "frames": records,
        }
        if stabilization and stabilization["sized_by_root"]:
            # The frames already have their final size, so the game shows every pixel as it is.
            metadata["calibration"] = {"offset_x": 0, "offset_y": 0, "scale_x": 1, "scale_y": 1}
        elif stabilization:
            metadata["calibration"] = _calibration(
                images, stabilization["height"], stabilization["pivot"]["y"]
            )
        return (
            torch.from_numpy(sheet).unsqueeze(0),
            torch.from_numpy(cells[:count]),
            json.dumps(metadata, indent=2),
        )
