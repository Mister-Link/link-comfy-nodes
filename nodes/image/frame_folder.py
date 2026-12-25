"""Read frame folders from ComfyUI's input directory, and serve their previews."""
from __future__ import annotations

import hashlib
import html
import os

import numpy as np
import torch
from aiohttp import web
from PIL import Image, ImageOps

import folder_paths
from comfy.k_diffusion.utils import FolderOfImages
from comfy.utils import ProgressBar
from server import PromptServer


def _clean_name(name: str) -> str:
    """Undo the quoting and HTML escaping some UIs add around folder names."""
    name = name.strip()
    # Names can arrive escaped more than once, e.g. "&amp;apos;folder&amp;apos;".
    for _ in range(3):
        name = html.unescape(name)
    if name.startswith(("'", '"')):
        name = name[1:]
    if name.endswith(("'", '"')):
        name = name[:-1]
    return name


def resolve_folder(name: str) -> str:
    """Return the full path of a folder directly inside the input directory."""
    name = _clean_name(name)
    input_dir = os.path.normpath(folder_paths.get_input_directory())
    folder = os.path.normpath(os.path.join(input_dir, name))
    # Batch Image Save links output folders into the input directory. ComfyUI's own
    # path check follows those links and rejects them, so only rule out names that
    # leave the input directory before any link is followed.
    if os.path.dirname(folder) != input_dir:
        raise ValueError(f"Invalid file path: {name!r}")
    return folder


def frame_files(
    folder: str,
    image_load_cap: int = 0,
    skip_first_images: int = 0,
    select_every_nth: int = 1,
) -> list[str]:
    """List the image files the paging inputs select. A cap of 0 means no limit."""
    paths = (os.path.join(folder, name) for name in sorted(os.listdir(folder)))
    files = [
        path
        for path in paths
        if os.path.splitext(path)[1].lower() in FolderOfImages.IMG_EXTENSIONS
        and os.path.isfile(path)
    ]
    files = files[skip_first_images:][::select_every_nth]
    return files[:image_load_cap] if image_load_cap > 0 else files


def validate_folder(folder: str) -> bool | str:
    if not os.path.isdir(folder):
        return f"Directory '{folder}' cannot be found."
    if not os.listdir(folder):
        return f"No files in directory '{folder}'."
    return True


def folder_fingerprint(folder: str, **paging: int) -> str | bool:
    """Hash the selected names and modification times (contents would be slow to read)."""
    if not os.path.isdir(folder):
        return False
    digest = hashlib.sha256()
    for path in frame_files(folder, **paging):
        digest.update(f"{path}\0{os.path.getmtime(path)}\0".encode())
    return digest.hexdigest()


def _load_image(path: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return an image as (H, W, 3) and its mask as (H, W), where 1 is transparent."""
    image = ImageOps.exif_transpose(Image.open(path))
    # Indexed PNGs keep their transparency in a table instead of an alpha band.
    if "A" in image.getbands() or "transparency" in image.info:
        pixels = np.array(image.convert("RGBA"), dtype=np.float32) / 255.0
        rgb, mask = pixels[..., :3], 1 - pixels[..., 3]
    else:
        rgb = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
        mask = np.zeros(rgb.shape[:2], dtype=np.float32)
    return torch.from_numpy(rgb), torch.from_numpy(mask)


def load_frames(folder: str, **paging: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Load the selected frames as an image batch and a mask batch."""
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Directory '{folder}' cannot be found.")
    files = frame_files(folder, **paging)
    if not files:
        raise FileNotFoundError(f"No files in directory '{folder}'.")

    progress = ProgressBar(len(files))
    images, masks = [], []
    for path in files:
        image, mask = _load_image(path)
        if images and image.shape != images[0].shape:
            raise ValueError(
                "Image size mismatch. All images in the folder must have the same dimensions."
            )
        images.append(image)
        masks.append(mask)
        progress.update(1)
    return torch.stack(images), torch.stack(masks)


def preview_frames(folder: str, *, with_size: bool = True, **paging: int) -> list[dict]:
    """Describe the selected frames for the animated preview on the node."""
    input_dir = folder_paths.get_input_directory()
    frames = []
    for path in frame_files(folder, **paging):
        subfolder, name = os.path.split(os.path.relpath(path, input_dir))
        frame = {"filename": name, "subfolder": subfolder, "type": "input"}
        if with_size:
            with Image.open(path) as image:
                frame["width"], frame["height"] = ImageOps.exif_transpose(image).size
        frames.append(frame)
    return frames


def _query_int(query, name: str, default: int) -> int:
    try:
        return int(query.get(name, default))
    except ValueError:
        return default


@PromptServer.instance.routes.get("/link_comfy/load_folder_preview")
async def _preview_route(request):
    """Let the nodes show a folder before the workflow runs."""
    query = request.rel_url.query
    try:
        folder = resolve_folder(query.get("directory", ""))
    except ValueError:
        return web.json_response({"frames": []})
    if not os.path.isdir(folder):
        return web.json_response({"frames": []})

    frames = preview_frames(
        folder,
        with_size=False,
        image_load_cap=_query_int(query, "image_load_cap", 0),
        skip_first_images=_query_int(query, "skip_first_images", 0),
        select_every_nth=_query_int(query, "select_every_nth", 1) or 1,
    )
    return web.json_response({"frames": frames, "total_frames": len(frame_files(folder))})
