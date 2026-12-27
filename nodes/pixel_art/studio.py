from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .block_reduction import reduce_to_blocks
from .dark_lines import remove_dark_lines, remove_outer_outline
from .point_sampling import repeat_pixels, sample_pixels
from .helpers import (
    enlarge_pixel_art,
    pick_processing_device,
    resolve_target_size,
    srgb_to_oklab,
)


# Solid colors gives every art pixel this many source pixels, whatever the source's size.
# kernel_size counts in them, so the same setting looks the same for every clip.
SOLID_PIXEL_SIZE = 12
# The drawn outline around the subject is thicker than the lines inside it. Removing lines this
# thick everywhere would take the eyes along, so it only happens this close to the edge.
OUTLINE_SIZE = 8
OUTLINE_REACH = 12
OUTLINE_RIM = 6


def _frame_order(count: int, loop: bool) -> Iterator[int]:
    """Order in which to process frames when each one depends on the one before it.

    A loop runs twice, and the second run replaces the first one's results. Its first
    frame then continues from the last, so there is no jump where the loop wraps around.
    """
    if loop and count > 1:
        yield from range(count)
    yield from range(count)


def _to_u8(alpha: np.ndarray) -> np.ndarray:
    return (alpha * 255.0).round().clip(0, 255).astype(np.uint8)


def _reduce_frames(
    images: torch.Tensor,
    pixel_size: int,
    kernel_size: int,
    alpha_threshold: float,
    stability: float,
    loop: bool,
    prepare: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce (N, H, W, C) images to 8-bit block colors and block alphas."""
    count = len(images)
    colors, alphas = [None] * count, [None] * count
    previous = None
    for index in _frame_order(count, loop):
        image = prepare(images[index]) if prepare else images[index]
        rgb = image[..., :3].permute(2, 0, 1) * 255.0
        alpha = image[..., 3] if image.shape[-1] == 4 else torch.ones_like(rgb[0])
        color, block_alpha, state = reduce_to_blocks(
            rgb, alpha, pixel_size, kernel_size, alpha_threshold, stability, previous
        )
        colors[index], alphas[index] = color.cpu().numpy(), block_alpha.cpu().numpy()
        if stability > 0:
            previous = state
    return np.stack(colors), np.stack(alphas)


def _fit_to_blocks(image: torch.Tensor, columns: int, rows: int) -> torch.Tensor:
    """Resize an (H, W, C) image so that every block is SOLID_PIXEL_SIZE wide.

    Blocks are read around their top left pixel, so the image is moved by half a block to
    read them around their middle.
    """
    alpha = image[..., 3:] if image.shape[-1] == 4 else torch.ones_like(image[..., :1])
    # Without this, whatever color lies under transparent pixels would bleed into the edges.
    weighted = torch.cat([image[..., :3] * alpha, alpha], dim=-1).permute(2, 0, 1)[None]
    size = (rows * SOLID_PIXEL_SIZE, columns * SOLID_PIXEL_SIZE)
    weighted = F.interpolate(weighted, size, mode="bicubic", antialias=True)[0].permute(1, 2, 0)
    alpha = weighted[..., 3:].clamp(0.0, 1.0)
    color = (weighted[..., :3] / alpha.clamp(min=1e-4)).clamp(0.0, 1.0)
    half = SOLID_PIXEL_SIZE // 2
    moved = torch.cat([color, alpha], dim=-1)[half:, half:].permute(2, 0, 1)[None]
    return F.pad(moved, (0, half, 0, half), mode="replicate")[0].permute(1, 2, 0)


def _solid_blocks(image: torch.Tensor, columns: int, rows: int, line_size: int) -> torch.Tensor:
    fitted = _fit_to_blocks(image, columns, rows)
    if line_size > 1:
        fitted = remove_outer_outline(
            fitted, max(line_size, OUTLINE_SIZE), OUTLINE_REACH, OUTLINE_RIM
        )
    return remove_dark_lines(fitted, line_size)


def _shrink(
    colors: np.ndarray, alphas: np.ndarray, size: tuple[int, int], resample
) -> tuple[np.ndarray, np.ndarray]:
    def resize(frame: np.ndarray) -> np.ndarray:
        return np.asarray(Image.fromarray(frame).resize(size, resample))

    return (
        np.stack([resize(color) for color in colors]),
        np.stack([resize(_to_u8(alpha)).astype(np.float32) / 255.0 for alpha in alphas]),
    )


def _make_opaque_or_clear(alphas: np.ndarray, stability: float, loop: bool) -> np.ndarray:
    """Snap alpha to 0 or 1.

    Edge pixels hover around the threshold, so a pixel only changes state once its alpha
    has moved clearly past it. Otherwise still silhouettes would pulse.
    """
    margin = 0.2 * stability
    result = np.empty_like(alphas)
    opaque = None
    for index in _frame_order(len(alphas), loop):
        threshold = 0.5 if opaque is None else np.where(opaque, 0.5 - margin, 0.5 + margin)
        opaque = alphas[index] >= threshold
        result[index] = opaque
    return result


def _fit_palette(colors: np.ndarray, alphas: np.ndarray, size: int) -> np.ndarray:
    """Fit one palette to the visible pixels of all frames, so it can't change between them."""
    from sklearn.cluster import KMeans

    visible = alphas > 0.5
    samples = np.unique(colors[visible] if visible.any() else colors.reshape(-1, 3), axis=0)
    kmeans = KMeans(
        n_clusters=min(size, len(samples)), max_iter=100, tol=1e-3, random_state=42, n_init="auto"
    )
    return kmeans.fit(samples).cluster_centers_.round().clip(0, 255).astype(np.uint8)


def _apply_palette(
    colors: np.ndarray, palette: np.ndarray, stability: float, loop: bool
) -> np.ndarray:
    """Replace every color with the closest palette entry.

    A still pixel's color drifts a little and can cross the midpoint between two entries,
    so a pixel keeps its entry until another one is clearly closer. On real footage that
    cut the still pixels that changed per frame from about 7.5% to 3%.
    """
    palette_lab = srgb_to_oklab(palette)
    result = np.empty_like(colors)
    entries = None
    for index in _frame_order(len(colors), loop):
        lab = srgb_to_oklab(colors[index].reshape(-1, 3))
        distances = ((lab[:, None] - palette_lab[None]) ** 2).sum(axis=2)
        closest = distances.argmin(axis=1)
        if entries is not None and stability > 0:
            rows = np.arange(len(closest))
            limit = distances[rows, closest] * (1.0 + 1.2 * stability) + 1e-12
            closest = np.where(distances[rows, entries] <= limit, entries, closest)
        entries = closest
        result[index] = palette[entries].reshape(colors[index].shape)
    return result


class PixelArtStudioNode:
    """Turn frames into pixel art: reduce to blocks, limit the palette, resize.

    Frames may carry alpha as a fourth channel, and then the output does too. For videos,
    every step holds on to the previous frame's choice until something clearly changed
    (see stability), because small flips between frames show up as flicker.
    """

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("pixel_art",)
    FUNCTION = "generate"
    CATEGORY = "image/transform"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("IMAGE",),
                "pixel_size": (
                    "INT",
                    {"default": 5, "min": 1, "max": 128, "step": 1},
                ),
                "kernel_size": (
                    "INT",
                    {
                        "default": 5,
                        "min": 1,
                        "max": 128,
                        "step": 1,
                        "tooltip": (
                            "Sampling window per block. Equal to pixel_size = exact "
                            "tiling; larger overlaps neighboring blocks for a softer, "
                            "chunkier look."
                        ),
                    },
                ),
                "num_colors": (
                    ("256", "128", "64", "48", "All"),
                    {
                        "default": "256",
                        "tooltip": (
                            "Global palette size, fit once across all frames on the "
                            "reduced blocks (no per-frame palette flicker). All = keep "
                            "every color."
                        ),
                    },
                ),
                "edge_style": (
                    ["hard", "soft"],
                    {
                        "default": "hard",
                        "tooltip": (
                            "hard = crisp pixel-art edges: the art grid is reduced by "
                            "nearest sampling (no invented in-between colors along "
                            "contours) and output alpha is snapped to fully opaque/"
                            "transparent, matching hand-drawn sprite edges. soft = "
                            "area-averaged reduce and graded alpha (antialiased look)."
                        ),
                    },
                ),
                "alpha_threshold": (
                    "FLOAT",
                    {
                        "default": 0.58,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": (
                            "Coverage level treated as ~50% opacity for the graded "
                            "output alpha. 0 = raw coverage."
                        ),
                    },
                ),
                "stability": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": (
                            "Temporal hysteresis on the block vote (video): previous "
                            "winner keeps a block unless clearly beaten. 0 disables."
                        ),
                    },
                ),
                "loop": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Treat the batch as a seamless loop: every temporal "
                            "mechanism (vote hysteresis, palette hysteresis, alpha "
                            "trigger) gets a hidden warm-up pass so frame 1 starts "
                            "from the end-of-sequence state -- no snap at the "
                            "last-to-first wrap. Disable for non-looping footage."
                        ),
                    },
                ),
            },
            "optional": {
                "width": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 8192,
                        "step": 1,
                        "tooltip": "Output width. 0 = input width. One of width/height set = keep aspect.",
                    },
                ),
                "height": (
                    "INT",
                    {"default": 0, "min": 0, "max": 8192, "step": 1},
                ),
                "sampling": (
                    ["Blended", "Raw pixel", "Solid colors"],
                    {
                        "default": "Blended",
                        "tooltip": (
                            "Solid colors paints over thin dark lines, then takes one pixel per "
                            "block: solid patches, few dark dots, small details stay, and the "
                            "same look for small and large clips. kernel_size sets how thick a "
                            "line it removes, where 12 is one pixel of the result: 6 keeps eyes "
                            "strong, more removes more. The outline around the subject is always "
                            "removed. pixel_size is only used without a width and height. "
                            "Raw pixel takes one source pixel per block and changes nothing "
                            "about it, exactly like Raw Pixel on coding.tools. With a width or "
                            "height, that is the number of blocks and pixel_size is not used. "
                            "kernel_size, stability, loop and alpha_threshold are not used."
                        ),
                    },
                ),
            },
        }

    def generate(
        self,
        frames: torch.Tensor,
        pixel_size: int,
        kernel_size: int,
        num_colors: str,
        edge_style: str,
        alpha_threshold: float,
        stability: float = 1.0,
        loop: bool = True,
        width: int = 0,
        height: int = 0,
        sampling: str = "Blended",
    ):
        if frames.ndim != 4:
            raise ValueError("Expected frames with shape (N, H, W, C)")
        if sampling == "Raw pixel":
            return (self._raw_pixels(frames, pixel_size, num_colors, edge_style, width, height),)
        images = frames.detach().to(device=pick_processing_device(frames), dtype=torch.float32)
        if images.max() > 2.0:
            images = images / 255.0
        images = images.clamp(0.0, 1.0)
        has_alpha = images.shape[-1] == 4
        hard_edges = edge_style == "hard"
        loop = loop and stability > 0

        prepare = None
        if sampling == "Solid colors":
            if width > 0 or height > 0:
                columns, rows = resolve_target_size((images.shape[2], images.shape[1]), width, height)
            else:
                columns, rows = (-(-images.shape[axis] // pixel_size) for axis in (2, 1))
            pixel_size = SOLID_PIXEL_SIZE
            prepare = partial(_solid_blocks, columns=columns, rows=rows, line_size=kernel_size)
            # With the lines gone, one pixel per block keeps small details such as lips.
            kernel_size = 1
        colors, alphas = _reduce_frames(
            images, pixel_size, kernel_size, alpha_threshold, stability, loop, prepare
        )

        # If the output is smaller than the block grid, shrink before choosing the palette.
        # Shrinking afterwards would mix palette colors into new ones.
        target = resolve_target_size((images.shape[2], images.shape[1]), width, height)
        rows, columns = colors.shape[1:3]
        art_size = (min(columns, target[0]), min(rows, target[1]))
        if art_size != (columns, rows):
            resample = Image.NEAREST if hard_edges else Image.BOX
            colors, alphas = _shrink(colors, alphas, art_size, resample)

        if hard_edges:
            alphas = _make_opaque_or_clear(alphas, stability, loop)
        if num_colors != "All":
            palette = _fit_palette(colors, alphas, int(num_colors))
            colors = _apply_palette(colors, palette, stability, loop)

        output = np.stack([enlarge_pixel_art(color, target) for color in colors])
        output = output.astype(np.float32) / 255.0
        if has_alpha:
            alpha = np.stack([enlarge_pixel_art(_to_u8(alpha), target) for alpha in alphas])
            alpha = alpha.astype(np.float32) / 255.0
            if hard_edges:
                # Enlarging by a fraction blends the edges again.
                alpha = (alpha >= 0.5).astype(np.float32)
            output = np.concatenate([output, alpha[..., None]], axis=-1)
        return (torch.from_numpy(output),)

    @staticmethod
    def _raw_pixels(frames, pixel_size, num_colors, edge_style, width, height) -> torch.Tensor:
        images = frames.detach().cpu().float().numpy()
        if images.max() > 2.0:
            images = images / 255.0
        size = (images.shape[2], images.shape[1])
        has_target = width > 0 or height > 0
        target = resolve_target_size(size, width, height) if has_target else None
        pixels = sample_pixels(images, pixel_size, target)

        if edge_style == "hard" and pixels.shape[-1] == 4:
            pixels[..., 3] = pixels[..., 3] >= 0.5
        if num_colors != "All":
            alphas = pixels[..., 3] if pixels.shape[-1] == 4 else np.ones(pixels.shape[:3])
            colors = _to_u8(pixels[..., :3])
            palette = _fit_palette(colors, alphas, int(num_colors))
            pixels[..., :3] = _apply_palette(colors, palette, 0.0, False) / 255.0
        if not has_target:
            pixels = repeat_pixels(pixels, pixel_size, size)
        return torch.from_numpy(pixels)
