from __future__ import annotations

import json
import os
import zipfile
from collections.abc import Iterator

import numpy as np
import torch

import folder_paths

from .output_files import (
    IMAGE_FORMATS,
    download_link,
    encode_image,
    fill_template,
    first_free,
    template_names,
    timestamp,
)

MAX_INPUTS = 8


def _first(value):
    """INPUT_IS_LIST wraps every widget value in a list."""
    if isinstance(value, (list, tuple)):
        return value[0] if value else ""
    return value


def _with_zip_extension(path: str) -> str:
    return path if path.endswith(".zip") else f"{path}.zip"


def _pick_zip_path(path: str, stamp: str) -> str:
    """Templates never overwrite an earlier zip; a plain path always does."""
    output_dir = folder_paths.get_output_directory()

    def full_path(name: str) -> str:
        return os.path.join(output_dir, _with_zip_extension(name))

    names = template_names(path, stamp)
    if names is None:
        return full_path(path)
    return first_free(map(full_path, names), os.path.exists)


def _text_entry(item: str | dict) -> tuple[str, bytes]:
    """Return the extension and content for a string or dict input."""
    if isinstance(item, dict):
        return "json", json.dumps(item, indent=2).encode("utf-8")
    extension = "json" if item.lstrip().startswith(("{", "[")) else "txt"
    return extension, item.encode("utf-8")


def _to_frames(data) -> list[np.ndarray]:
    """Flatten images and masks into (H, W, C) frames, which may differ in size."""
    if isinstance(data, (list, tuple)):
        frames = [frame for item in data for frame in _to_frames(item)]
        if not frames:
            raise ValueError("Expected non-empty list/tuple for frames")
        return frames

    frames = torch.from_numpy(data) if isinstance(data, np.ndarray) else data.detach().cpu()
    frames = frames.float()
    has_channels = frames.ndim > 2 and frames.shape[-1] in (1, 3, 4)
    if not has_channels:
        frames = frames.unsqueeze(-1)
    if frames.ndim == 3:
        frames = frames.unsqueeze(0)
    if frames.ndim != 4:
        raise ValueError("Expected data with shape (N, H, W, C)")
    return list(frames.numpy())


def _entries(data, prefix: str, stamp: str) -> Iterator[tuple[str, bytes]]:
    """Yield the (file name, content) pairs one input adds to the zip."""
    items = data if isinstance(data, (list, tuple)) else [data]
    if items and all(isinstance(item, (str, dict)) for item in items):
        for index, item in enumerate(items, start=1):
            extension, payload = _text_entry(item)
            yield f"{fill_template(prefix, stamp, index)}.{extension}", payload
        return

    frames = _to_frames(data)
    base, extension = os.path.splitext(prefix.replace("{:datetime}", stamp))
    extension = extension or ".png"
    image_format = IMAGE_FORMATS.get(extension[1:].lower(), "PNG")
    digits = max(2, len(str(len(frames))))
    for index, frame in enumerate(frames, start=1):
        if "{" in base:
            name = fill_template(base, stamp, index)
        elif len(frames) == 1:
            name = base
        else:
            name = f"{base}_{index:0{digits}d}"
        yield f"{name}{extension}", encode_image(frame, image_format)


def _unique_name(name: str, used: set[str]) -> str:
    base, extension = os.path.splitext(name)
    number = 0
    while name in used:
        number += 1
        name = f"{base}_{number:02d}{extension}"
    used.add(name)
    return name


class SaveImageSequenceZip:
    CATEGORY = "Video/Masking"
    RETURN_TYPES = ()
    FUNCTION = "save_sequence"
    OUTPUT_NODE = True
    INPUT_IS_LIST = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "zip_path": ("STRING", {"default": "output/archive", "multiline": False}),
            },
            # web/saveImageSequenceZip.js adds the matching input1..input8 sockets.
            "optional": {
                f"input{number}_prefix": ("STRING", {"default": ""})
                for number in range(1, MAX_INPUTS + 1)
            },
        }

    def save_sequence(self, zip_path, **inputs):
        stamp = timestamp()
        full_path = _pick_zip_path(_first(zip_path).strip(), stamp)
        os.makedirs(os.path.dirname(full_path), exist_ok=True)

        used_names: set[str] = set()
        with zipfile.ZipFile(full_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for number in range(1, MAX_INPUTS + 1):
                data = inputs.get(f"input{number}")
                if data is None:
                    continue
                prefix = _first(inputs.get(f"input{number}_prefix"))
                prefix = prefix.strip() if isinstance(prefix, str) else ""
                for name, payload in _entries(data, prefix or f"input{number}", stamp):
                    archive.writestr(_unique_name(name, used_names), payload)

        return {"ui": {"text": [download_link(full_path) or f"Saved {full_path}"]}}
