from __future__ import annotations

import os

import folder_paths

from .frame_folder import (
    folder_fingerprint,
    load_frames,
    preview_frames,
    resolve_folder,
    validate_folder,
)

BIGMAX = 2**53 - 1  # largest integer JavaScript can represent exactly


class LoadFolderNode:
    """Load every image in one of the input directory's folders as a batch."""

    CATEGORY = "image/io"
    RETURN_TYPES = ("IMAGE", "MASK", "INT")
    RETURN_NAMES = ("IMAGE", "MASK", "frame_count")
    FUNCTION = "load_images"

    PAGING_INPUTS = {
        "image_load_cap": ("INT", {"default": 0, "min": 0, "max": BIGMAX, "step": 1}),
        "skip_first_images": ("INT", {"default": 0, "min": 0, "max": BIGMAX, "step": 1}),
        "select_every_nth": ("INT", {"default": 1, "min": 1, "max": BIGMAX, "step": 1}),
    }

    @staticmethod
    def list_folders() -> list[str]:
        input_dir = folder_paths.get_input_directory()
        return sorted(
            (
                name
                for name in os.listdir(input_dir)
                if name != "clipspace" and not os.path.isfile(os.path.join(input_dir, name))
            ),
            key=str.lower,
        )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"directory": (cls.list_folders(),)},
            "optional": dict(cls.PAGING_INPUTS),
        }

    def load_images(self, directory: str, **paging: int):
        folder = resolve_folder(directory)
        images, masks = load_frames(folder, **paging)
        return {
            "ui": {"fast_images": preview_frames(folder, **paging)},
            "result": (images, masks, len(images)),
        }

    @classmethod
    def IS_CHANGED(cls, directory: str, **inputs):
        paging = {name: value for name, value in inputs.items() if name in cls.PAGING_INPUTS}
        return folder_fingerprint(resolve_folder(directory), **paging)

    # **inputs makes ComfyUI skip its own check, which rejects folders created after
    # the page was loaded.
    @classmethod
    def VALIDATE_INPUTS(cls, directory: str, **inputs):
        return validate_folder(resolve_folder(directory))
