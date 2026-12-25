from __future__ import annotations

import os
import re
import zipfile

import torch

import folder_paths
from comfy.utils import ProgressBar
from comfy_execution.utils import get_executing_context

from .output_files import (
    IMAGE_FORMATS,
    download_link,
    encode_image,
    fill_template,
    first_free,
    numbered,
    template_names,
    timestamp,
)

# ComfyUI calls the node once per item when it receives a list. Every item of one
# list goes into the folder picked for the first: (node id, path) -> folder.
_LIST_FOLDERS: dict[tuple[str, str], str] = {}


def _pick_folder(path: str, stamp: str, node_id: str | None) -> str:
    """Choose the folder to save into, relative to the output directory."""
    if not path:
        return ""

    context = get_executing_context()
    list_index = context.list_index if context else None
    if node_id is None and context:
        node_id = context.node_id
    key = (node_id or "unknown", path)
    if list_index and key in _LIST_FOLDERS:
        return _LIST_FOLDERS[key]

    output_dir = folder_paths.get_output_directory()
    folder = first_free(
        template_names(path, stamp) or numbered(path),
        lambda name: os.path.exists(os.path.join(output_dir, name)),
    )
    if list_index is not None:
        _LIST_FOLDERS[key] = folder
    return folder


def _link_into_input(folder: str, target: str) -> None:
    """Expose a saved folder to the Load Folder nodes as input/[O]<folder>."""
    link = os.path.join(folder_paths.get_input_directory(), f"[O]{folder}")
    parent = os.path.dirname(link)
    os.makedirs(parent, exist_ok=True)

    if os.path.islink(link):
        current = os.path.abspath(os.path.join(parent, os.readlink(link)))
        if current == os.path.abspath(target):
            return
    os.symlink(target, first_free(numbered(link, "__link_"), os.path.lexists))


def _last_number(directory: str, stem: str, extension: str) -> int:
    """Highest number already used by files called <stem><number>.<extension>."""
    pattern = re.compile(rf"{re.escape(stem)}(\d+)\.{re.escape(extension)}")
    matches = map(pattern.fullmatch, os.listdir(directory))
    return max((int(match[1]) for match in matches if match), default=0)


class BatchImageSave:
    CATEGORY = "image"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("folder_path", "file_names")
    FUNCTION = "save_images"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "path": ("STRING", {"default": "batch", "multiline": False}),
                "filename_prefix": ("STRING", {"default": "frame", "multiline": False}),
                "delimiter": ("STRING", {"default": "_", "multiline": False}),
                "extension": (["png", "jpg", "jpeg", "webp"], {"default": "png"}),
                "link_to_input": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "create_zip": ("BOOLEAN", {"default": True}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def save_images(
        self,
        images: torch.Tensor,
        path: str,
        filename_prefix: str,
        delimiter: str,
        extension: str,
        link_to_input: bool,
        create_zip: bool = True,
        unique_id: str | None = None,
    ):
        if images.ndim != 4:
            raise ValueError(
                f"Expected images with shape (N, H, W, C), got shape {tuple(images.shape)}"
            )

        stamp = timestamp()
        output_dir = folder_paths.get_output_directory()
        folder = _pick_folder(path, stamp, unique_id)
        directory = os.path.join(output_dir, folder) if folder else output_dir
        os.makedirs(directory, exist_ok=True)
        if link_to_input and folder:
            _link_into_input(folder, directory)

        extension = extension.lower()
        if extension == "jpg":
            extension = "jpeg"
        stem = f"{fill_template(filename_prefix, stamp)}{delimiter}"
        start = _last_number(directory, stem, extension) + 1
        digits = max(2, len(str(start + len(images) - 1)))
        names = [f"{stem}{start + i:0{digits}d}.{extension}" for i in range(len(images))]

        zip_path = f"{directory}.zip" if create_zip else None
        self._write(images, directory, names, IMAGE_FORMATS.get(extension, "PNG"), zip_path)

        text = [f"Saved {len(images)} images to {folder or 'output'}"]
        link = download_link(zip_path) if zip_path else None
        if link:
            text.insert(0, link)
        return {"ui": {"text": text}, "result": (folder, "\n".join(names))}

    @staticmethod
    def _write(
        images: torch.Tensor,
        directory: str,
        names: list[str],
        image_format: str,
        zip_path: str | None,
    ) -> None:
        options = {"compress_level": 1} if image_format == "PNG" else {}
        progress = ProgressBar(len(images))
        # The images are already compressed, so the zip only stores them.
        archive = zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) if zip_path else None
        try:
            # Convert one frame at a time: a converted copy of a whole video is huge.
            for image, name in zip(images, names, strict=True):
                frame = image.detach().to(device="cpu", dtype=torch.float32).numpy()
                payload = encode_image(frame, image_format, **options)
                with open(os.path.join(directory, name), "wb") as file:
                    file.write(payload)
                if archive:
                    archive.writestr(name, payload)
                progress.update(1)
        finally:
            if archive:
                archive.close()
