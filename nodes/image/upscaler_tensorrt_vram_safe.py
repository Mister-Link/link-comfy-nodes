"""VRAM-conscious TensorRT upscaling.

The upstream TensorRT upscaler sends whole frames to the engine. TensorRT can then
reserve a huge workspace before it produces a single pixel. This node runs small
overlapping tiles instead, and moves each finished tile to the CPU right away.
"""

from __future__ import annotations

import gc
import json
import re
from pathlib import Path

import comfy.model_management as mm
import folder_paths
import torch
import torch.nn.functional as F
from comfy.utils import ProgressBar

TILE_SIZES = (1024, 768, 640, 512, 384, 256)
RESIZE_PRESETS = {"HD": (1280, 720), "FHD": (1920, 1080), "2k": (2560, 1440), "4k": (3840, 2160)}
OOM_MESSAGES = (
    "out of memory",
    "cudaerror 2",
    "error code 2",
    "could not allocate memory",
    "memory allocation",
    "execution context allocation failed",
)


def _model_scale(model_name: str | None) -> int:
    """Look the model up in the TensorRT node's config, or read its name ("4x_foo")."""
    config_path = (
        Path(folder_paths.base_path)
        / "custom_nodes"
        / "ComfyUI-Upscaler-Tensorrt"
        / "load_upscaler_config.json"
    )
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        for model in config.get("models", []):
            if model.get("name") == model_name:
                return int(model.get("scale", 4))
    except (OSError, ValueError):
        pass

    match = re.match(r"(\d+)(?:\.\d+)?x(?:[-_]|$)", model_name or "")
    return max(1, int(match[1])) if match else 4


def _final_size(
    width: int, height: int, scale: int, resize_to: str, custom_size: tuple[int, int]
) -> tuple[int, int]:
    if resize_to == "none":
        return width * scale, height * scale
    if resize_to == "custom":
        return custom_size
    if resize_to in RESIZE_PRESETS:
        long_side, short_side = RESIZE_PRESETS[resize_to]
        return (short_side, long_side) if height > width else (long_side, short_side)
    factor = float(resize_to.removesuffix("x"))
    return max(1, int(width * factor)), max(1, int(height * factor))


def _tile_sizes(choice: str) -> list[int]:
    """List the tile sizes to try: the chosen one, then smaller ones if memory runs out."""
    if choice == "auto":
        try:
            free_gib = torch.cuda.mem_get_info()[0] / 1024**3
        except RuntimeError:  # not every driver reports it
            free_gib = 20
        limits = ((10, 256), (18, 384), (28, 512))
        first = next((size for limit, size in limits if free_gib < limit), 640)
    else:
        first = int(choice)
    return [size for size in TILE_SIZES if size <= first]


def _tile_spans(length: int, tile_size: int, overlap: int) -> list[tuple[int, int]]:
    """Return the (start, end) of the tiles that cover a length; the last one ends flush."""
    last = max(0, length - tile_size)
    starts = [*range(0, last, tile_size - overlap), last]
    return [(start, min(start + tile_size, length)) for start in starts]


def _fade(start: int, end: int, length: int, scale: int, overlap: int) -> torch.Tensor:
    """Weights along one side of a tile, fading out where it overlaps a neighbor."""
    size = (end - start) * scale
    weights = torch.ones(size)
    edge = min(overlap * scale, size // 2)
    if edge and start > 0:
        weights[:edge] = torch.linspace(0.0, 1.0, edge)
    if edge and end < length:
        weights[-edge:] = torch.linspace(1.0, 0.0, edge)
    return weights


def _is_oom(error: Exception) -> bool:
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    message = str(error).lower()
    return any(text in message for text in OOM_MESSAGES)


def _free_vram(model, unload_models: bool = False) -> None:
    try:
        model.reset()
    except Exception:
        # A context that failed to allocate can leave the model half initialized.
        # Emptying the cache still helps then.
        pass
    if unload_models:
        mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache(force=True)


def _upscale_frame(
    frame: torch.Tensor, model, stream, scale: int, tile_size: int, overlap: int
) -> torch.Tensor:
    """Upscale one (1, C, H, W) frame in tiles and blend them on the CPU as (C, H, W)."""
    _, channels, height, width = frame.shape
    total = torch.zeros((channels, height * scale, width * scale))
    weights = torch.zeros((1, height * scale, width * scale))
    for top, bottom in _tile_spans(height, tile_size, overlap):
        for left, right in _tile_spans(width, tile_size, overlap):
            tile = frame[:, :, top:bottom, left:right]
            missing = (0, tile_size - (right - left), 0, tile_size - (bottom - top))
            if any(missing):
                tile = F.pad(tile, missing, mode="replicate")

            result = model.infer({"input": tile}, stream)["output"]
            area = (
                slice(None),
                slice(top * scale, bottom * scale),
                slice(left * scale, right * scale),
            )
            result = result[0, :, : (bottom - top) * scale, : (right - left) * scale]
            window = (
                _fade(top, bottom, height, scale, overlap)[:, None]
                * _fade(left, right, width, scale, overlap)[None, :]
            )
            total[area] += result.to(device="cpu", dtype=torch.float32) * window
            weights[area] += window
    return total / weights.clamp_min(1e-6)


def _upscale_batch(
    images: torch.Tensor,
    model,
    scale: int,
    tile_size: int,
    overlap: int,
    final_size: tuple[int, int],
) -> torch.Tensor:
    """Upscale (N, C, H, W) images with one tile size."""
    count, channels, height, width = images.shape
    overlap = min(overlap, tile_size // 2 - 1)

    _free_vram(model)
    model.activate()
    if getattr(model, "context", None) is None:
        raise RuntimeError("TensorRT execution context allocation failed (CUDA out of memory).")
    input_shape = (1, channels, tile_size, tile_size)
    output_shape = (1, channels, tile_size * scale, tile_size * scale)
    model.allocate_buffers(
        shape_dict={"input": {"shape": input_shape}, "output": {"shape": output_shape}}
    )
    stream = torch.cuda.current_stream().cuda_stream

    progress = ProgressBar(count)
    final_width, final_height = final_size
    output = torch.empty((count, channels, final_height, final_width))
    for index in range(count):
        frame = _upscale_frame(images[index : index + 1], model, stream, scale, tile_size, overlap)
        if final_size != (width * scale, height * scale):
            frame = F.interpolate(
                frame[None], size=(final_height, final_width), mode="bicubic", antialias=True
            )[0]
        output[index] = frame
        progress.update(1)
    return output


class UpscalerTensorrtVramSafe:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "upscaler_trt_model": ("UPSCALER_TRT_MODEL",),
                "resize_to": (
                    [
                        "none", "custom", "HD", "FHD", "2k", "4k",
                        "1x", "1.5x", "2x", "2.5x", "3x", "3.5x",
                        "4x", "5x", "6x", "7x", "8x", "9x", "10x",
                    ],
                    {"default": "none"},
                ),
                "resize_width": ("INT", {"default": 1024, "min": 1, "max": 8192}),
                "resize_height": ("INT", {"default": 1024, "min": 1, "max": 8192}),
                "tile_size": (["auto", *map(str, sorted(TILE_SIZES))], {"default": "auto"}),
                "tile_overlap": (
                    "INT",
                    {"default": 32, "min": 0, "max": 256, "step": 8},
                ),
                "unload_models_on_oom": (
                    ["on_failure", "before_run", "never"],
                    {"default": "on_failure"},
                ),
            }
        }

    RETURN_NAMES = ("IMAGE",)
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "upscale"
    CATEGORY = "image/upscaling"
    DESCRIPTION = (
        "TensorRT upscaling with fixed overlapping tiles, CPU output staging, "
        "and automatic smaller-tile retry after a CUDA/TensorRT OOM."
    )

    def upscale(
        self,
        images: torch.Tensor,
        upscaler_trt_model,
        resize_to: str,
        resize_width: int,
        resize_height: int,
        tile_size: str,
        tile_overlap: int,
        unload_models_on_oom: str,
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("VRAM-safe TensorRT upscaling requires CUDA.")
        _, height, width, channels = images.shape
        if channels != 3:
            raise ValueError("TensorRT upscaling expects RGB images with 3 channels.")

        model = upscaler_trt_model
        scale = _model_scale(getattr(model, "model_name", None))
        final_size = _final_size(width, height, scale, resize_to, (resize_width, resize_height))
        sizes = _tile_sizes(tile_size)
        if unload_models_on_oom == "before_run":
            _free_vram(model, unload_models=True)

        channels_first = images.permute(0, 3, 1, 2).contiguous()
        try:
            for size in sizes:
                try:
                    output = _upscale_batch(
                        channels_first, model, scale, size, tile_overlap, final_size
                    )
                    return (output.permute(0, 2, 3, 1),)
                except Exception as error:
                    if size == sizes[-1] or not _is_oom(error):
                        raise
                    _free_vram(model, unload_models=unload_models_on_oom != "never")
        finally:
            _free_vram(model)
