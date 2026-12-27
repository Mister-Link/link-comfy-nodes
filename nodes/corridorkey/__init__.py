"""CorridorKey: remove a green or blue screen with a neural network.

The steps around the network follow https://huggingface.co/spaces/Luminia/CorridorKey.
"""
from __future__ import annotations

from pathlib import Path

import comfy.utils
import cv2
import folder_paths
import numpy as np
import torch
from comfy import model_management
from comfy.model_patcher import ModelPatcher
from torchvision.transforms import functional as TF

from ...utils.images import image_batch
from ...utils.options import check_option
from .guide import MASK_MODES, SCREENS, subject_mask
from .model import GreenFormer, load_weights

MAX_BATCH = {"1024": 32, "2048": 16}  # frames; larger batches are hardly faster
BYTES_PER_PIXEL = 750  # of VRAM while the model runs

folder_paths.add_model_folder_path(
    "corridorkey", str(Path(folder_paths.models_dir) / "corridorkey")
)


def _despill(image: torch.Tensor, strength: float, channel: int) -> torch.Tensor:
    """Turn the screen color that exceeds the average of the other two channels into those."""
    screen = image[:, channel]
    others = (image.sum(dim=1) - screen) / 2
    spill = strength * (screen - others).clamp(min=0)
    result = image + spill[:, None] / 2
    result[:, channel] = screen - spill
    return result


def _despeckle(alpha: np.ndarray, min_area: int) -> np.ndarray:
    """Clear all but the largest shape, those of at least min_area pixels, and what is near them."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 0.02).astype(np.uint8))
    areas = stats[1:, cv2.CC_STAT_AREA]
    if not len(areas):
        return alpha
    keep = np.append(False, areas >= min(min_area, areas.max()))
    near = cv2.dilate(keep[labels].astype(np.float32), np.ones((49, 49)))
    return alpha * cv2.GaussianBlur(near, (11, 11), 0)


def _keep_source(source: np.ndarray, color: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Use the source's own pixels where the subject is solid, all of them RGB from 0 to 255.

    Only the edges mix with the screen, so only they need the model's colors. Those are shifted
    by how much the model's colors are off nearby, or else the edges would look like an outline.
    """
    scale = max(alpha.shape) / 1152
    depth = cv2.distanceTransform((alpha > 0.95).astype(np.uint8), cv2.DIST_L2, 5) / scale
    solid = ((depth - 2) / 4).clip(0, 1)[..., None]
    error = source - color
    nearby = cv2.GaussianBlur(error * solid, (0, 0), 6 * scale)
    nearby /= cv2.GaussianBlur(solid, (0, 0), 6 * scale)[..., None] + 0.02
    return color + solid * error + (1 - solid) * nearby


def _to_linear(color: torch.Tensor) -> torch.Tensor:
    return torch.where(color <= 0.04045, color / 12.92, ((color + 0.055) / 1.055) ** 2.4)


def _to_srgb(light: torch.Tensor) -> torch.Tensor:
    return torch.where(light <= 0.0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - 0.055)


def _checkerboard(height: int, width: int, square: int = 64) -> torch.Tensor:
    rows, columns = torch.arange(height) // square, torch.arange(width) // square
    odd = (rows[:, None] + columns) % 2
    return torch.where(odd == 0, 0.15, 0.55)[..., None]


class CorridorKeyModelLoader:
    CATEGORY = "CorridorKey"
    RETURN_TYPES = ("CKL_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    DESCRIPTION = "Loads a CorridorKey checkpoint from models/corridorkey."

    @classmethod
    def INPUT_TYPES(cls):
        files = folder_paths.get_filename_list("corridorkey")
        return {
            "required": {
                "model_name": ([file for file in files if file.endswith((".safetensors", ".pth"))], {
                    "tooltip": "There is one for each screen color:\n"
                               "huggingface.co/nikopueringer/CorridorKey_v1.0 (green)\n"
                               "huggingface.co/nikopueringer/CorridorKeyBlue_1.0 (blue)",
                }),
                "resolution": (list(MAX_BATCH), {
                    "default": "1024",
                    "tooltip": "Frames are keyed as a square of this size, then resized back.",
                }),
            },
        }

    def load(self, model_name: str, resolution: str):
        check_option(resolution, "resolution", MAX_BATCH)
        path = folder_paths.get_full_path_or_raise("corridorkey", model_name)
        with torch.device("meta"):  # the weights follow right away
            model = GreenFormer(int(resolution))
        load_weights(model, comfy.utils.load_torch_file(path, safe_load=True))
        device = model_management.get_torch_device()
        if not model_management.is_device_cpu(device):
            model.half()
        return (
            ModelPatcher(
                model.eval(),
                load_device=device,
                offload_device=model_management.unet_offload_device(),
            ),
        )


class CorridorKeyKeyer:
    CATEGORY = "CorridorKey"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "IMAGE")
    RETURN_NAMES = ("composite", "alpha", "foreground", "processed")
    OUTPUT_TOOLTIPS = (
        "The subject on a checkerboard, to judge the result.",
        "The subject's opacity.",
        "The subject's colors without the screen's, not cut out. Use it with alpha.",
        "The subject on black.",
    )
    FUNCTION = "key"
    DESCRIPTION = "Removes a green or blue screen from images, including its glow on the subject."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("CKL_MODEL",),
                "image": ("IMAGE",),
                "screen_color": (list(SCREENS), {
                    "tooltip": "Must match the screen color that the model is made for.",
                }),
                "mask_mode": (list(MASK_MODES), {
                    "tooltip": "How to find the subject roughly, as a guide for the model. Fast "
                               "looks for the screen's color, AI uses BiRefNet, and Hybrid uses "
                               "AI only for frames where Fast fails.",
                }),
                "despill_strength": ("INT", {
                    "default": 5, "min": 0, "max": 10,
                    "tooltip": "How much of the screen's glow to remove from the subject.",
                }),
                "auto_despeckle": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Remove small leftovers away from the subject.",
                }),
                "despeckle_size": ("INT", {
                    "default": 400, "min": 10, "max": 5000, "step": 10,
                    "tooltip": "Leftovers with fewer pixels than this are removed, counted at the "
                               "model's resolution.",
                }),
            },
            "optional": {
                "keep_source": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Use the original pixels wherever the subject is solid, and the "
                               "model's colors only along the edges. Keeps all detail, and the "
                               "colors of subjects close to the screen's. Meant for drawn or "
                               "generated frames. Filmed ones have the screen's glow inside too.",
                }),
            },
        }

    def key(
        self,
        model: ModelPatcher,
        image: torch.Tensor,
        screen_color: str,
        mask_mode: str,
        despill_strength: int,
        auto_despeckle: bool,
        despeckle_size: int,
        keep_source: bool = False,
    ):
        check_option(screen_color, "screen_color", SCREENS)
        check_option(mask_mode, "mask_mode", MASK_MODES)
        frames = image_batch(image, "image")[..., :3].cpu().float()
        height, width = frames.shape[1:3]
        progress = comfy.utils.ProgressBar(len(frames) * 2)

        guides = np.empty(frames.shape[:3], np.float32)
        for guide, frame in zip(guides, frames.numpy()):
            guide[:] = subject_mask(frame, screen_color, mask_mode)
            progress.update(1)

        network, resolution = model.model, model.model.resolution
        frame_memory = resolution**2 * BYTES_PER_PIXEL
        batch = min(len(frames), MAX_BATCH[str(resolution)])
        # Other models only have to make room for a part of the batch. It's as large as then fits.
        model_management.load_models_gpu(
            [model], memory_required=frame_memory * -(-batch // 4), force_full_load=True
        )
        free = model_management.get_free_memory(model.load_device)
        batch = max(1, min(batch, int(free // frame_memory)))
        weight = next(network.parameters())

        def fit(x: torch.Tensor) -> torch.Tensor:
            return TF.resize(x.to(weight.device), [resolution, resolution], antialias=False)

        cutouts = np.empty((*frames.shape[:3], 4), np.uint8)
        for start in range(0, len(frames), batch):
            part = slice(start, start + batch)
            pixels = fit(frames[part].movedim(-1, 1))
            pixels = TF.normalize(pixels, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            guide = fit(torch.from_numpy(guides[part])[:, None])
            alpha, color = network(pixels.to(weight), guide.to(weight))
            color = _despill(color.float(), despill_strength / 10, SCREENS[screen_color][0])
            results = torch.cat([color, alpha], dim=1).movedim(1, -1).cpu().numpy()
            for cutout, result, frame in zip(cutouts[part], results, frames[part].numpy()):
                if auto_despeckle:
                    result[..., 3] = _despeckle(result[..., 3], despeckle_size)
                result = (result.clip(0, 1) * 255).round().astype(np.uint8)
                cutout[:] = cv2.resize(result, (width, height), interpolation=cv2.INTER_LANCZOS4)
                if keep_source:
                    color, alpha = cutout[..., :3].astype(np.float32), cutout[..., 3] / 255
                    color = _keep_source(frame * 255, color, alpha)
                    cutout[..., :3] = color.clip(0, 255).round()
                progress.update(1)

        foreground, alpha = (torch.from_numpy(cutouts).float() / 255).split([3, 1], dim=-1)
        composite, processed = torch.empty_like(foreground), torch.empty_like(foreground)
        board = _to_linear(_checkerboard(height, width))
        for i, opacity in enumerate(alpha):
            light = _to_linear(foreground[i]) * opacity
            composite[i] = _to_srgb(light + board * (1 - opacity))
            processed[i] = _to_srgb(light)
        return composite, alpha.squeeze(-1), foreground, processed
