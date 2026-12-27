"""Animation Match Shade & Color: per-region Lab color + shading matching across frames.

Purpose: some frames of a sequence (e.g. inpainted/regenerated ones) drift in
color. This node pulls every frame back to the palette of the good frames so
it's not visible where inpainting happened.

How it works (same algorithm as the RefMatch desktop tool):
  * only figure pixels are used (alpha / mask; falls back to a solid-backdrop
    detection from the image corners);
  * each frame's overall colors are first aligned with the reference, so strong
    drift doesn't confuse the next step;
  * figure pixels are clustered into shared color groups (cap, skin, hair,
    dress, ...); each frame's groups are matched to the reference palette's
    mean/contrast, blended softly between groups so there are no seams;
  * the reference palette is the median over the reference frames (default:
    all frames, which is robust as long as most frames are good), or an
    optional separate reference image.
Transparency is preserved: the output is RGBA whenever the input has alpha or
a mask is connected.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .lab import lab_to_rgb, rgb_to_lab

CHUNK_SIZE = 1 << 20  # pixels handled at once, to limit memory use
BLEND_WIDTH = 6.0  # Lab distance over which neighboring color groups blend

# Pass 1: match every frame's palette
ALIGN_SAMPLES = 60000
COLOR_GROUPS = 10
BACKDROP_DISTANCE = 12.0  # Lab distance from the backdrop at which a pixel counts as figure
TRUSTED_PIXELS = 1500.0  # groups with fewer pixels lean towards the reference
CONTRAST_LIMITS = (0.7, 1.4)

# Pass 2: match light and shadow across frames
BANDS = 8  # horizontal slices of the figure: hat, hair, torso, skirt, legs...
MATERIALS = 8
LIGHTNESS_WEIGHT = 0.35  # low, so light and shadow of one material stay together
PERCENTILES = (0.05, 0.95, 19)  # skips highlights and outlines
MAX_LIGHTNESS_SHIFT = 6.0
MIN_CELL_PIXELS = 12


@dataclass
class _Frame:
    lab: torch.Tensor  # (H, W, 3)
    solid: torch.Tensor  # pixels to measure colors on
    touched: torch.Tensor  # pixels to recolor, including soft edges


def _corner_median(image: torch.Tensor) -> torch.Tensor:
    size = max(4, min(image.shape[:2]) // 40)
    ends = (slice(None, size), slice(-size, None))
    corners = [image[rows, columns] for rows in ends for columns in ends]
    return torch.cat([corner.flatten(0, 1) for corner in corners]).median(dim=0).values


def _figure_alpha(
    images: torch.Tensor, lab: torch.Tensor, mask: torch.Tensor | None
) -> tuple[torch.Tensor, bool]:
    """Return the figure's alpha as (N, H, W), and whether the input really had one.

    Masks may mark the figure or, like ComfyUI's loaders do, the transparent part. The
    corners tell which, since a figure doesn't fill them.
    """
    count, height, width = lab.shape[:3]
    if mask is not None:
        mask = mask.to(lab.device).float()
        if mask.ndim == 2:
            mask = mask[None]
        if mask.shape[1:] != (height, width):
            mask = F.interpolate(mask[:, None], size=(height, width), mode="bilinear")[:, 0]
        if len(mask) == 1:
            mask = mask.expand(count, -1, -1)
        if mask.max() > 0 and mask.min() < 1:
            corners = torch.stack([_corner_median(frame) for frame in mask]).mean()
            return (1 - mask if corners > 0.5 else mask), True
    if images.shape[-1] == 4 and images[..., 3].min() < 0.5:
        return images[..., 3], True
    backdrops = torch.stack([_corner_median(frame) for frame in lab])
    distance = (lab - backdrops[:, None, None, :]).norm(dim=-1)
    return (distance > BACKDROP_DISTANCE).float(), False


def _sample(points: torch.Tensor, count: int, generator: torch.Generator) -> torch.Tensor:
    if len(points) <= count:
        return points
    return points[torch.randperm(len(points), generator=generator, device=points.device)[:count]]


def _kmeans(points: torch.Tensor, count: int, generator: torch.Generator) -> torch.Tensor:
    first = torch.randint(len(points), (1,), generator=generator, device=points.device)
    centers = points[first]
    # k-means++: prefer starting centers that are far from the ones already chosen.
    for _ in range(1, count):
        distances = torch.cdist(points, centers).min(dim=1).values ** 2
        if distances.sum() <= 0:
            break
        chosen = torch.multinomial(distances / distances.sum(), 1, generator=generator)
        centers = torch.cat([centers, points[chosen]])
    for _ in range(25):
        nearest = torch.cdist(points, centers).argmin(dim=1)
        sums = torch.zeros_like(centers).index_add_(0, nearest, points)
        sizes = torch.bincount(nearest, minlength=len(centers)).clamp(min=1)
        previous, centers = centers, sums / sizes[:, None]
        if torch.allclose(centers, previous, atol=1e-3):
            break
    return centers


def _group_weights(
    points: torch.Tensor, centers: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return how much each point belongs to each group, and its nearest group."""
    distances = torch.cdist(points, centers) ** 2
    distances = distances - distances.min(dim=1, keepdim=True).values
    weights = torch.exp(-distances / (2 * BLEND_WIDTH**2))
    return weights / weights.sum(dim=1, keepdim=True), distances.argmin(dim=1)


def _group_stats(
    points: torch.Tensor, centers: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the size, mean color and contrast of every color group."""
    size = points.new_zeros(len(centers), 1)
    total = points.new_zeros(len(centers), 3)
    total_squared = points.new_zeros(len(centers), 3)
    for chunk in points.split(CHUNK_SIZE):
        weights, _ = _group_weights(chunk, centers)
        size += weights.sum(0)[:, None]
        total += weights.T @ chunk
        total_squared += weights.T @ (chunk * chunk)
    mean = total / (size + 1e-6)
    variance = (total_squared / (size + 1e-6) - mean**2).clamp(min=0)
    return size, mean, variance.sqrt() + 1e-3


def _match_groups(
    points: torch.Tensor,
    centers: torch.Tensor,
    mean: torch.Tensor,
    contrast: torch.Tensor,
    target_mean: torch.Tensor,
    target_contrast: torch.Tensor,
) -> torch.Tensor:
    """Move every group to its target color, blending between groups."""
    ratio = (target_contrast / contrast).clamp(*CONTRAST_LIMITS)
    chunks = []
    for chunk in points.split(CHUNK_SIZE):
        weights, _ = _group_weights(chunk, centers)
        matched = torch.zeros_like(chunk)
        for group in range(len(centers)):
            moved = (chunk - mean[group]) * ratio[group] + target_mean[group]
            matched += weights[:, group : group + 1] * moved
        chunks.append(matched)
    return torch.cat(chunks)


def _matrix_power(matrix: torch.Tensor, exponent: float) -> torch.Tensor:
    """Power of a symmetric matrix, e.g. 0.5 for its square root."""
    values, vectors = torch.linalg.eigh(matrix)
    return (vectors * values.clamp(min=1e-6) ** exponent) @ vectors.T


def _spread(points: torch.Tensor) -> torch.Tensor:
    # The small diagonal keeps single-color figures invertible.
    return torch.cov(points.T) + 0.5 * torch.eye(3, device=points.device)


def _align_frames(
    frames: list[_Frame], references: list[torch.Tensor], generator: torch.Generator
) -> None:
    """Bring each frame's overall colors close to the reference with one smooth change.

    Grouping pixels by color only works if a frame's colors are already near the
    reference's; a strong tint or washed-out frame would land in the wrong groups.
    Updates the frames.
    """
    references = [points for points in references if len(points) > COLOR_GROUPS * 10]
    if not references:
        return
    # Aim for the most typical reference, so a few bad frames don't count.
    means = torch.stack([points.mean(dim=0) for points in references])
    typical = (means - means.median(dim=0).values).norm(dim=1).argmin()
    reference = _sample(references[typical], ALIGN_SAMPLES, generator)
    palette = _sample(reference, 3000, generator)
    ref_mean, ref_spread = reference.mean(dim=0), _spread(reference)

    for frame in frames:
        figure = frame.lab[frame.solid]
        if len(figure) <= COLOR_GROUPS * 10:
            continue
        points = _sample(figure, ALIGN_SAMPLES, generator)
        mean, spread = points.mean(dim=0), _spread(points)
        # The smallest linear change that gives the frame the reference's mean and spread.
        root, inverse = _matrix_power(spread, 0.5), _matrix_power(spread, -0.5)
        change = inverse @ _matrix_power(root @ ref_spread @ root, 0.5) @ inverse

        # Skip it if it doesn't help, e.g. when the reference shows only part of the figure.
        probe = _sample(points, 3000, generator)
        aligned = (probe - mean) @ change.T + ref_mean
        distance, aligned_distance = (
            torch.cdist(colors, palette).min(dim=1).values.mean() for colors in (probe, aligned)
        )
        if aligned_distance < distance:
            frame.lab[frame.touched] = (frame.lab[frame.touched] - mean) @ change.T + ref_mean


def _match_palettes(
    frames: list[_Frame], references: list[torch.Tensor], generator: torch.Generator
) -> bool:
    """Pass 1: match each frame's color groups to the median of the references.

    Updates the frames; returns False if there are too few figure pixels to work with.
    """
    figures = [frame.lab[frame.solid] for frame in frames]
    samples = [
        _sample(points, max(2000, 100000 // len(source)), generator)
        for source in (references, figures)
        for points in source
        if len(points)
    ]
    if sum(map(len, samples)) < COLOR_GROUPS * 10:
        return False
    centers = _kmeans(torch.cat(samples), COLOR_GROUPS, generator)

    stats = [_group_stats(points, centers) for points in references if len(points)]
    target_mean = torch.stack([mean for _, mean, _ in stats]).median(dim=0).values
    target_contrast = torch.stack([contrast for *_, contrast in stats]).median(dim=0).values

    for frame, figure in zip(frames, figures, strict=True):
        if not len(figure):
            continue
        size, mean, contrast = _group_stats(figure, centers)
        # A group that barely appears in this frame can't be measured well.
        trust = size / (size + TRUSTED_PIXELS)
        mean = trust * mean + (1 - trust) * target_mean
        contrast = trust * contrast + (1 - trust) * target_contrast
        frame.lab[frame.touched] = _match_groups(
            frame.lab[frame.touched], centers, mean, contrast, target_mean, target_contrast
        )
    return True


def _interpolate(x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
    """np.interp for 1-D tensors (xp ascending, clamps at the ends)."""
    xp = torch.cummax(xp, 0).values
    right = torch.searchsorted(xp, x.contiguous()).clamp(1, len(xp) - 1)
    x0, x1, y0, y1 = xp[right - 1], xp[right], fp[right - 1], fp[right]
    return y0 + ((x - x0) / (x1 - x0).clamp(min=1e-6)).clamp(0, 1) * (y1 - y0)


def _heights_in_figure(frame: _Frame) -> torch.Tensor:
    """Return each recolored pixel's height within the figure, from 0 (top) to 1 (bottom)."""
    rows = torch.nonzero(frame.solid.any(dim=1)).flatten()
    top, bottom = rows[0].float(), rows[-1].float() + 1
    pixel_rows = torch.nonzero(frame.touched)[:, 0].float()
    return ((pixel_rows - top) / (bottom - top)).clamp(0, 1)


def _band_weights(heights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return how much each pixel belongs to each band, and the band it is in."""
    centers = (torch.arange(BANDS, device=heights.device) + 0.5) / BANDS
    weights = (1 - (heights[:, None] - centers).abs() * BANDS).clamp(min=0)
    weights = weights / weights.sum(dim=1, keepdim=True)
    return weights, (heights * BANDS).long().clamp(0, BANDS - 1)


def _match_shading(frames: list[_Frame], generator: torch.Generator) -> None:
    """Pass 2: match the light and shadow of each body band and material across frames.

    Inpainted frames can have the right average colors but flatter or darker shading.
    Only lightness moves, by a limited amount: hue is pass 1's job, and stretching without
    a limit turns a faint sheen into glare. Updates the frames.
    """
    frames = [frame for frame in frames if frame.solid.any()]
    if not frames:
        return
    samples = torch.cat([_sample(frame.lab[frame.solid], 20000, generator) for frame in frames])
    if len(samples) < MATERIALS * 10:
        return
    axis_weights = samples.new_tensor((LIGHTNESS_WEIGHT, 1.0, 1.0))
    materials = _kmeans(samples * axis_weights, MATERIALS, generator)
    low, high, steps = PERCENTILES
    percentiles = torch.linspace(low, high, steps, device=samples.device)
    cells = [(band, material) for band in range(BANDS) for material in range(MATERIALS)]

    # Lightness percentiles of each cell; NaN where a frame has too few pixels.
    shading = samples.new_full((len(frames), BANDS, MATERIALS, steps), float("nan"))
    weights = []
    for frame, frame_shading in zip(frames, shading, strict=True):
        pixels = frame.lab[frame.touched]
        measured = frame.solid[frame.touched]
        material_weights, nearest = _group_weights(pixels * axis_weights, materials)
        band_weights, bands = _band_weights(_heights_in_figure(frame))
        weights.append((band_weights, material_weights))
        for band, material in cells:
            cell = pixels[(bands == band) & (nearest == material) & measured, 0]
            if len(cell) >= MIN_CELL_PIXELS:
                frame_shading[band, material] = torch.quantile(cell, percentiles)

    # The median ignores a few bad frames.
    target = torch.nanmedian(shading, dim=0).values
    for frame, frame_shading, (band_weights, material_weights) in zip(
        frames, shading, weights, strict=True
    ):
        lightness = frame.lab[frame.touched][:, 0]
        shift = torch.zeros_like(lightness)
        for band, material in cells:
            current = frame_shading[band, material]
            if current.isnan().any():
                continue
            offset = _interpolate(lightness, current, target[band, material] - current)
            offset = offset.clamp(-MAX_LIGHTNESS_SHIFT, MAX_LIGHTNESS_SHIFT)
            shift += band_weights[:, band] * material_weights[:, material] * offset
        rows, columns = torch.nonzero(frame.touched, as_tuple=True)
        frame.lab[rows, columns, 0] += shift


class AnimationMatchShadeColorNode:
    """Match every frame's palette to a reference image and even out shading across frames."""

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("images", "mask")
    FUNCTION = "match"
    CATEGORY = "color"
    DESCRIPTION = ("Pulls color-drifted frames (e.g. inpainted ones) back to the palette of the "
                   "other frames, region by region. Keeps transparency.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Alpha/mask from the loader (either convention). "
                                             "Connect it to keep transparency."}),
                "reference_image": ("IMAGE", {"tooltip": "The true reference: every frame is matched to "
                                                         "this image's palette. If not connected, the "
                                                         "reference frames are used instead."}),
                "reference_mask": ("MASK", {"tooltip": "Alpha/mask of the reference image (from its "
                                                       "loader). Needed if the reference is transparent."}),
            },
        }

    def match(
        self,
        images: torch.Tensor,
        mask: torch.Tensor | None = None,
        reference_image: torch.Tensor | None = None,
        reference_mask: torch.Tensor | None = None,
    ):
        device = torch.device("cuda") if torch.cuda.is_available() else images.device
        generator = torch.Generator(device=device).manual_seed(0)

        def load(batch: torch.Tensor, batch_mask: torch.Tensor | None):
            """Convert to Lab frame by frame, so a long batch needn't fit on the GPU."""
            batch = batch.to(torch.float32).clamp(0, 1).cpu()
            lab = torch.stack([rgb_to_lab(image[..., :3].to(device)).cpu() for image in batch])
            return batch, lab, *_figure_alpha(batch, lab, batch_mask)

        source, lab, alpha, has_alpha = load(images, mask)
        output_mask = (1 - alpha if has_alpha else torch.zeros_like(alpha)).to(images.device)
        frames = [
            _Frame(
                frame_lab.to(device, copy=True),
                (frame_alpha > 0.5).to(device),
                (frame_alpha > 0.01).to(device),
            )
            for frame_lab, frame_alpha in zip(lab, alpha, strict=True)
        ]
        if reference_image is None:
            references = [frame.lab[frame.solid] for frame in frames]
        else:
            _, ref_lab, ref_alpha, _ = load(reference_image, reference_mask)
            references = [
                frame_lab[frame_alpha > 0.5].to(device)
                for frame_lab, frame_alpha in zip(ref_lab, ref_alpha, strict=True)
            ]

        # Its own generator: where aligning is skipped, the next steps give the same result
        # as without it.
        _align_frames(frames, references, torch.Generator(device=device).manual_seed(0))
        if not _match_palettes(frames, references, generator):
            return (images, output_mask)
        if len(frames) > 2:
            _match_shading(frames, generator)

        output = source[..., :3].clone()
        for image, frame in zip(output, frames, strict=True):
            image[frame.touched.cpu()] = lab_to_rgb(frame.lab[frame.touched]).cpu()
        if has_alpha:
            output = torch.cat([output, alpha[..., None]], dim=-1)
        return (output.to(images), output_mask)
