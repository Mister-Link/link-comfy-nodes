"""File naming, image encoding and download links shared by the save nodes."""
from __future__ import annotations

import html
import os
from collections.abc import Callable, Iterable, Iterator
from datetime import datetime
from io import BytesIO
from itertools import count
from urllib.parse import quote

import numpy as np
from PIL import Image

import folder_paths

IMAGE_FORMATS = {"png": "PNG", "jpg": "JPEG", "jpeg": "JPEG", "webp": "WEBP"}


def timestamp() -> str:
    return datetime.now().strftime("%m%d%y-%H%M%S")


def fill_template(template: str, stamp: str, index: int = 1) -> str:
    """Fill in {:datetime}, plus {index} or {} (both accept formats such as {:03d})."""
    template = template.replace("{:datetime}", stamp)
    if "{index" in template:
        return template.format_map({"index": index})
    return template.format(index)


def numbered(name: str, separator: str = "_") -> Iterator[str]:
    """Yield name, name_1, name_2, ..."""
    yield name
    for number in count(1):
        yield f"{name}{separator}{number}"


def template_names(template: str, stamp: str) -> Iterator[str] | None:
    """Yield the names a template can produce, or return None if it isn't a valid template."""
    try:
        first, second = (fill_template(template, stamp, index) for index in (1, 2))
    except (ValueError, KeyError, IndexError):
        return None
    if first == template:
        return None
    if first == second:
        # Nothing in the template counts up (e.g. only {:datetime}), so add a suffix.
        return numbered(first)
    return (fill_template(template, stamp, index) for index in count(1))


def first_free(names: Iterable[str], is_taken: Callable[[str], bool]) -> str:
    return next(name for name in names if not is_taken(name))


def encode_image(frame: np.ndarray, image_format: str, **options) -> bytes:
    """Encode an (H, W, C) float frame in 0..1 with 1, 3 or 4 channels."""
    pixels = (np.clip(frame, 0.0, 1.0) * 255.0).astype(np.uint8)
    if pixels.shape[-1] == 1:
        pixels = pixels[..., 0]
    elif pixels.shape[-1] == 4 and image_format == "JPEG":
        pixels = pixels[..., :3]
    elif pixels.shape[-1] not in (3, 4):
        raise ValueError(f"Unsupported number of channels: {pixels.shape[-1]}")

    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format=image_format, **options)
    return buffer.getvalue()


def download_link(file_path: str) -> str | None:
    """HTML link to a saved file, or None if ComfyUI can't serve it from the output folder.

    The buttons in web/downloadButton.js read the URL and the name out of this link.
    """
    output_dir = folder_paths.get_output_directory()
    try:
        relative = os.path.relpath(file_path, output_dir)
    except ValueError:  # different drive on Windows
        return None
    if relative.startswith(".."):
        return None

    subfolder, name = os.path.split(relative)
    url = f"/view?filename={quote(name)}&type=output"
    if subfolder:
        # /view ignores any folder inside `filename`.
        url += f"&subfolder={quote(subfolder.replace(os.sep, '/'))}"
    return (
        f'<a href="{url}" target="_blank" style="color: #4a9eff; text-decoration: underline;">'
        f"Download: {html.escape(name)}</a>"
    )
