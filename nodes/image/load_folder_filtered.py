from __future__ import annotations

import json
import os

import folder_paths
from aiohttp import web
from server import PromptServer

from .load_folder import BIGMAX, LoadFolderNode

ALL_PREFIX = "all"


def _folder_type(name: str) -> str:
    """Return the part before the first "_", ignoring a marker such as "[O]"."""
    if name.startswith("[") and "]" in name:
        name = name.split("]", 1)[1]
    return name.split("_", 1)[0].casefold()


def _folders_newest_first() -> list[str]:
    folders = []
    try:
        with os.scandir(folder_paths.get_input_directory()) as entries:
            for entry in entries:
                try:
                    if entry.name != "clipspace" and entry.is_dir():
                        folders.append((-entry.stat().st_mtime_ns, entry.name.casefold(), entry.name))
                except OSError:
                    continue
    except OSError:
        return []
    return [name for *_, name in sorted(folders)]


def _folders_by_type(folder_type: str = ALL_PREFIX) -> dict[str, list[str]]:
    """List the folders of one type, along with every type that exists."""
    folder_type = folder_type.strip().casefold() or ALL_PREFIX
    folders = _folders_newest_first()
    return {
        "directories": [
            name for name in folders if folder_type in (ALL_PREFIX, _folder_type(name))
        ],
        "prefixes": list(dict.fromkeys(map(_folder_type, folders))),
    }


@PromptServer.instance.routes.get("/link_comfy/load_folder_filtered_directories")
async def _folders_route(request):
    return web.json_response(_folders_by_type(request.rel_url.query.get("prefix", ALL_PREFIX)))


def _anchor_coordinate(value: int, size: int) -> int:
    """Clamp a coordinate to the frame; -1 (nothing picked) means the center."""
    return size // 2 if value < 0 else min(size - 1, value)


class LoadFolderFilteredNode(LoadFolderNode):
    """Load a frame folder picked from a newest-first list, filtered by name prefix.

    Clicking on the preview picks an anchor point, shared by all frames.
    """

    # The anchor comes last: saved workflows connect to outputs by position.
    RETURN_TYPES = (*LoadFolderNode.RETURN_TYPES, "STRING")
    RETURN_NAMES = (*LoadFolderNode.RETURN_NAMES, "anchor")

    @classmethod
    def INPUT_TYPES(cls):
        folders = _folders_by_type()
        # Set by clicking on the preview, so never shown as a field or an input.
        coordinate = (
            "INT",
            {
                "default": -1,
                "min": -1,
                "max": BIGMAX,
                "step": 1,
                "hidden": True,
                "socketless": True,
            },
        )
        return {
            "required": {
                "directory_prefix": ([ALL_PREFIX, *folders["prefixes"]],),
                "directory": (folders["directories"],),
            },
            "optional": {**cls.PAGING_INPUTS, "anchor_x": coordinate, "anchor_y": coordinate},
        }

    def load_images(
        self,
        directory: str,
        directory_prefix: str = ALL_PREFIX,
        anchor_x: int = -1,
        anchor_y: int = -1,
        **paging: int,
    ):
        # The prefix only filters the folder list in the browser.
        loaded = super().load_images(directory, **paging)
        height, width = loaded["result"][0].shape[1:3]
        anchor = {
            "format": "link-comfy-nodes/anchor-v1",
            "sourceSize": {"w": width, "h": height},
            "anchor": {
                "x": _anchor_coordinate(anchor_x, width),
                "y": _anchor_coordinate(anchor_y, height),
            },
        }
        loaded["result"] = (*loaded["result"], json.dumps(anchor))
        return loaded
