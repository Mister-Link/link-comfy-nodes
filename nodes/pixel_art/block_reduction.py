"""Reduce an image to pixel-art blocks, one frame at a time.

Averaging a block's pixels turns fine detail to mud. Instead, every pixel votes for its
color family (a hue and brightness range), and the block gets the average color of the
winning family.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

HUE_FAMILIES = 6
TONE_LEVELS = 7
# Every hue at every tone, plus one set of tones for grays
FAMILY_COUNT = (HUE_FAMILIES + 1) * TONE_LEVELS
GRAY_SATURATION = 0.10

# Saturation is a ratio, so it is meaningless for near-black: the ink (7, 3, 5) counts as
# 57% saturated, more than a lavender fill at 26%. Below this brightness it is faded out,
# or thin dark outlines would outvote the larger areas they surround.
MIN_SATURATED_VALUE = 0.12

# The winning family's color is used only if all three hold; otherwise the block takes the
# average color of a wider area. Coverage is counted in fully opaque pixels.
#   - The family covers enough pixels to have a color at all, not just a blended fringe.
MIN_FAMILY_COVERAGE = 2.0
#   - The block isn't nearly empty, like the tip of a silhouette that only catches a
#     sliver of outline.
MIN_BLOCK_COVERAGE = 4.0
#   - The family makes up enough of the block. A vivid seam line can win the vote against
#     a larger gray area whose own votes are split over several tones.
MIN_FAMILY_SHARE = 0.35

# Opacity ramps up over this much coverage on either side of alpha_threshold.
ALPHA_SOFTNESS = 0.12

EPSILON = 1e-8


@dataclass
class BlockState:
    """What the next frame needs to know to keep its blocks from flickering."""

    family: torch.Tensor
    is_reliable: torch.Tensor


def _classify(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return each pixel's color family and the weight of its vote. rgb is (3, H, W) in 0..1."""
    red, green, blue = rgb
    value = rgb.max(dim=0).values
    chroma = value - rgb.min(dim=0).values
    saturation = torch.where(value > 1e-6, chroma / (value + 1e-6), 0.0)
    saturation = saturation * (value / MIN_SATURATED_VALUE).clamp(0.0, 1.0)

    # Angle in an opponent-color plane: red against green, yellow against blue
    hue = torch.atan2(0.5 * (red + green) - blue, red - green + 1e-6)
    hue = (hue + math.pi) / (2.0 * math.pi)
    hue_index = (hue * HUE_FAMILIES).long().clamp(0, HUE_FAMILIES - 1)
    tone_index = (value * TONE_LEVELS).long().clamp(0, TONE_LEVELS - 1)
    hue_index = torch.where(saturation >= GRAY_SATURATION, hue_index, HUE_FAMILIES)
    family = hue_index * TONE_LEVELS + tone_index

    # Colorful pixels count more than bright, nearly gray highlights.
    highlight = (1.0 - saturation) * value
    weight = (
        1.0
        + 0.75 * torch.sqrt(saturation)
        + 0.35 * torch.sqrt(chroma)
        - 0.30 * torch.pow(highlight, 1.20)
    )
    return family, weight.clamp(min=0.25, max=3.0)


def _window_sums(channels: torch.Tensor, window: int, stride: int) -> torch.Tensor:
    """Sum (C, H, W) channels over a window around every block."""
    before = (window - 1) // 2
    # An even window has no center pixel. The extra padding pixel keeps its grid the same
    # size as the grid of an odd window.
    after = before + 1 - window % 2
    padded = F.pad(channels[None], (before, after, before, after), mode="replicate")
    kernel = channels.new_ones((len(channels), 1, window, window))
    return F.conv2d(padded, kernel, stride=stride, groups=len(channels))[0]


def _soften_alpha(coverage: torch.Tensor, threshold: float) -> torch.Tensor:
    """Smoothstep around the threshold, so partly covered blocks stay partly transparent."""
    if threshold <= 0:
        return coverage
    low = max(0.0, threshold - ALPHA_SOFTNESS)
    high = min(1.0, threshold + ALPHA_SOFTNESS)
    ramp = ((coverage - low) / (high - low)).clamp(0.0, 1.0)
    return ramp * ramp * (3 - 2 * ramp)


def reduce_to_blocks(
    rgb: torch.Tensor,
    alpha: torch.Tensor,
    pixel_size: int,
    kernel_size: int,
    alpha_threshold: float,
    stability: float = 0.0,
    previous: BlockState | None = None,
) -> tuple[torch.Tensor, torch.Tensor, BlockState]:
    """Reduce one frame to one color and one alpha value per block.

    rgb is (3, H, W) in 0..255 and alpha (H, W) in 0..1. The colors come back as 8-bit
    (rows, columns, 3), not premultiplied, and the alpha as (rows, columns).

    In a video, noise can change which family wins a block even where nothing moves. Given
    the previous frame's state, a block only changes once the difference is clear.
    """
    family, vote_weight = _classify(rgb / 255.0)
    in_family = F.one_hot(family, FAMILY_COUNT).permute(2, 0, 1).to(rgb.dtype)
    family_alpha = alpha * in_family

    def blocks(channels: torch.Tensor) -> torch.Tensor:
        return _window_sums(channels, kernel_size, pixel_size)

    votes = blocks(alpha * vote_weight * in_family)
    best_votes, winner = votes.max(dim=0)
    if previous is not None:
        kept_votes = votes.gather(0, previous.family[None])[0]
        # Without any votes left, the previous family has really gone from the block.
        keep = (best_votes <= kept_votes * (1.0 + 1.2 * stability)) & (kept_votes > 1e-6)
        winner = torch.where(keep, previous.family, winner)

    def of_winner(channels: torch.Tensor) -> torch.Tensor:
        return channels.gather(0, winner[None])[0]

    family_coverage = of_winner(blocks(family_alpha))
    family_color = torch.stack([of_winner(blocks(channel * family_alpha)) for channel in rgb])
    coverage = blocks(alpha[None])[0]

    share = family_coverage / (coverage + EPSILON)
    min_share = MIN_FAMILY_SHARE
    if previous is not None:
        margin = 0.2 * stability
        min_share = torch.where(
            previous.is_reliable, MIN_FAMILY_SHARE - margin, MIN_FAMILY_SHARE + margin
        )
    is_reliable = (
        (family_coverage >= MIN_FAMILY_COVERAGE)
        & (coverage >= MIN_BLOCK_COVERAGE)
        & (share >= min_share)
    )

    wide_window = 2 * kernel_size + 1
    wide_color = _window_sums(rgb * alpha, wide_window, pixel_size)
    wide_coverage = _window_sums(alpha[None], wide_window, pixel_size)
    color = torch.where(
        is_reliable,
        family_color / (family_coverage + EPSILON),
        wide_color / (wide_coverage + EPSILON),
    )
    color = color.clamp(0, 255).round().to(torch.uint8).permute(1, 2, 0)
    block_alpha = _soften_alpha(coverage / kernel_size**2, alpha_threshold)
    return color, block_alpha, BlockState(winner, is_reliable)
