from __future__ import annotations

from dataclasses import dataclass

import torch

from .lab import lab_to_rgb, rgb_to_lab

MAX_SEED = 2**64 - 1  # same as KSampler


@dataclass
class _Sampling:
    """How to pick the pixels a color distribution is measured on."""

    max_samples: int
    per_bin_cap: int
    lightness_bin: float
    color_bin: float
    trim_low: float
    trim_high: float


def _balanced_sample(
    points: torch.Tensor, sampling: _Sampling, generator: torch.Generator
) -> torch.Tensor:
    """Randomly pick pixels, but only so many of similar color.

    Without the limit, a large flat area would drown out everything else.
    """
    count, device = len(points), points.device
    sizes = points.new_tensor((sampling.lightness_bin, sampling.color_bin, sampling.color_bin))
    bins = torch.floor((points + points.new_tensor((0.0, 128.0, 128.0))) / sizes).long()
    bins -= bins.min(dim=0).values
    a_bins, b_bins = (bins.max(dim=0).values[1:] + 1).tolist()
    keys = bins[:, 0] * (a_bins * b_bins) + bins[:, 1] * b_bins + bins[:, 2]

    # Shuffle, then sort by bin. The first pixels of each bin are now a random pick.
    order = torch.argsort(torch.rand(count, generator=generator, device=device))
    order = order[torch.argsort(keys[order], stable=True)]
    _, bin_sizes = torch.unique_consecutive(keys[order], return_counts=True)
    bin_starts = torch.repeat_interleave(bin_sizes.cumsum(0) - bin_sizes, bin_sizes)
    rank_in_bin = torch.arange(count, device=device) - bin_starts
    picked = order[rank_in_bin < sampling.per_bin_cap]

    if len(picked) > sampling.max_samples:
        shuffled = torch.randperm(len(picked), generator=generator, device=device)
        picked = picked[shuffled[: sampling.max_samples]]
    return points[picked]


def _trim_outliers(points: torch.Tensor, low: float, high: float) -> torch.Tensor:
    """Drop pixels outside the given percentiles, unless that leaves too few."""
    lowest = torch.quantile(points, low / 100.0, dim=0)
    highest = torch.quantile(points, high / 100.0, dim=0)
    kept = points[((points >= lowest) & (points <= highest)).all(dim=1)]
    return kept if len(kept) >= max(100, int(0.30 * len(points))) else points


def _measure(
    lab: torch.Tensor, sampling: _Sampling, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the mean and covariance of an image's colors."""
    generator = torch.Generator(device=lab.device).manual_seed(seed % (MAX_SEED + 1))
    points = _balanced_sample(lab.reshape(-1, 3), sampling, generator)
    points = _trim_outliers(points, sampling.trim_low, sampling.trim_high)
    mean = points.mean(dim=0)
    centered = points - mean
    covariance = (centered.T @ centered) / max(len(points) - 1, 1)
    # The small diagonal keeps single-color images invertible.
    return mean, covariance + 1e-4 * torch.eye(3, device=lab.device, dtype=lab.dtype)


def _matrix_power(matrix: torch.Tensor, exponent: float) -> torch.Tensor:
    """Power of a symmetric matrix, e.g. 0.5 for its square root."""
    values, vectors = torch.linalg.eigh(matrix)
    return (vectors * values.clamp(min=1e-8) ** exponent) @ vectors.T


class MatchColorsToReferenceNode:
    """Give images the overall color distribution (Lab mean and covariance) of a reference."""

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("matched_frames",)
    FUNCTION = "match"
    CATEGORY = "color"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image_target": ("IMAGE",),
            "strength": ("FLOAT", {"default": 0.88, "min": 0.0, "max": 1.0, "step": 0.01}),
            "max_fit_samples": ("INT", {"default": 60000, "min": 1000, "max": 500000, "step": 1000}),
            "per_bin_cap": ("INT", {"default": 300, "min": 1, "max": 10000, "step": 10}),
            "bin_L": ("FLOAT", {"default": 4.0, "min": 0.1, "max": 50.0, "step": 0.5}),
            "bin_ab": ("FLOAT", {"default": 6.0, "min": 0.1, "max": 50.0, "step": 0.5}),
            "trim_low": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 49.0, "step": 0.1}),
            "trim_high": ("FLOAT", {"default": 99.5, "min": 51.0, "max": 100.0, "step": 0.1}),
            "seed": ("INT", {"default": 7, "min": 0, "max": MAX_SEED}),
        }, "optional": {"image_ref": ("IMAGE",)}}

    def match(
        self,
        image_target: torch.Tensor,
        strength: float = 0.88,
        max_fit_samples: int = 60000,
        per_bin_cap: int = 300,
        bin_L: float = 4.0,
        bin_ab: float = 6.0,
        trim_low: float = 0.5,
        trim_high: float = 99.5,
        seed: int = 7,
        image_ref: torch.Tensor | None = None,
    ):
        if strength <= 0.0 or image_ref is None:
            return (image_target,)
        if len(image_ref) not in (1, len(image_target)):
            raise ValueError("Reference batch must contain one image or match the target batch size.")

        target = image_target.to(torch.float32).clamp(0.0, 1.0)
        reference = image_ref.to(target).clamp(0.0, 1.0)
        sampling = _Sampling(max_fit_samples, per_bin_cap, bin_L, bin_ab, trim_low, trim_high)
        references = [
            _measure(lab, sampling, seed + 2 * index)
            for index, lab in enumerate(rgb_to_lab(reference[..., :3]))
        ]

        results = []
        for index, lab in enumerate(rgb_to_lab(target[..., :3])):
            ref_mean, ref_covariance = references[index % len(references)]
            mean, covariance = _measure(lab, sampling, seed + 2 * index + 1)
            transform = _matrix_power(ref_covariance, 0.5) @ _matrix_power(covariance, -0.5)
            matched = (lab - mean) @ transform.T + ref_mean
            matched = matched.clamp(
                lab.new_tensor((0.0, -128.0, -128.0)), lab.new_tensor((100.0, 127.0, 127.0))
            )
            results.append(lab_to_rgb(lab * (1.0 - strength) + matched * strength))

        output = torch.cat([torch.stack(results), target[..., 3:]], dim=-1)
        return (output.to(image_target.dtype),)
