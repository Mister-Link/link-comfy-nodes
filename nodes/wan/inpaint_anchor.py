"""Keep everything outside an inpaint mask, and match the inpainted colors to it.

WAN VACE redraws the whole clip, not only the masked area, and everything it draws comes
out with more contrast and saturation than the source. Two things fix that while sampling:
unmasked latents are held at the source clip, and the color drift WAN shows on them is
measured at every step and taken out of the masked area too. No color correction happens
after sampling, and nothing has to be tuned per clip.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

MIN_CELLS = 64  # latent cells needed before a measurement is trusted
GAIN_RANGE = (0.5, 1.5)
FLAT_BACKGROUND = 0.1  # max color distance from the border color that counts as background
BACKGROUND_TOLERANCE = 1.5  # latent distance from the background that still counts as it


def _cells(mask: torch.Tensor) -> torch.Tensor:
    """Mark latent cells touched by any masked pixel (WAN packs frames as 1, then 4s)."""
    cells = F.max_pool2d(mask[:, None].float(), 8, 8)[:, 0]
    groups = [cells[:1], *(cells[i : i + 4] for i in range(1, len(cells), 4))]
    return torch.stack([group.amax(dim=0) for group in groups]) > 0


def _background(images: torch.Tensor) -> torch.Tensor:
    """Mark pixels that have the color of the image border."""
    border = torch.cat([images[:, :4].flatten(0, 2), images[:, -4:].flatten(0, 2)])
    color = border.median(dim=0).values
    return (images - color).abs().amax(dim=-1) <= FLAT_BACKGROUND


def _fit(drawn: torch.Tensor, true: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-channel gain and centers that turn drawn values (channels, cells) into true ones."""
    drawn_mean, true_mean = drawn.mean(dim=1, keepdim=True), true.mean(dim=1, keepdim=True)
    centered = drawn - drawn_mean
    gain = (centered * (true - true_mean)).sum(dim=1, keepdim=True)
    gain = gain / centered.square().sum(dim=1, keepdim=True).clamp(min=1e-6)
    return gain.clamp(*GAIN_RANGE), drawn_mean, true_mean


class WANInpaintAnchor:
    """Patch a WAN VACE model and latent so inpainting blends into the source clip."""

    CATEGORY = "conditioning/video_models"
    RETURN_TYPES = ("MODEL", "LATENT")
    RETURN_NAMES = ("model", "latent")
    OUTPUT_TOOLTIPS = ("The model to give the KSampler.", "The latent to give the KSampler.")
    FUNCTION = "patch"
    DESCRIPTION = (
        "Put between WanVaceToVideo and the KSampler when inpainting. Keeps everything outside "
        "the mask as it is in the source clip, and keeps WAN from shifting the colors and "
        "contrast of what it paints inside the mask."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "latent": ("LATENT", {"tooltip": "The latent output of WanVaceToVideo."}),
                "vae": ("VAE",),
                "frames": (
                    "IMAGE",
                    {"tooltip": "The source clip, before the masked area was painted over."},
                ),
                "mask": (
                    "MASK",
                    {"tooltip": "The mask given to WanVaceToVideo: white where WAN should paint."},
                ),
                "strength": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "1 removes all the measured color drift, 0 only keeps the unmasked area.",
                    },
                ),
            },
        }

    def patch(self, model, latent, vae, frames, mask, strength=1.0):
        if len(mask) != len(frames) or mask.shape[-2:] != frames.shape[1:3]:
            raise ValueError(
                f"frames are {tuple(frames.shape[:3])} but mask is {tuple(mask.shape)} "
                "(count, height, width); they must match."
            )
        frames = frames[..., :3]
        clean = vae.encode(frames)
        painted = _cells(mask)
        samples = latent["samples"]
        count = clean.shape[2]
        extra = samples.shape[2] - count  # a reference image adds latent frames in front
        if extra < 0 or samples.shape[-2:] != clean.shape[-2:]:
            raise ValueError(
                f"WAN Inpaint Anchor got frames for {tuple(clean.shape[2:])} latents, but the "
                f"latent is {tuple(samples.shape[2:])}. Use the same size and frame count as WanVaceToVideo."
            )

        source = torch.zeros_like(samples)
        source[:, :, extra:] = clean.to(samples)
        noise_mask = torch.cat([torch.ones(extra, *painted.shape[1:]), painted.float().cpu()])
        latent = {**latent, "samples": source, "noise_mask": noise_mask[None, None]}

        model = model.clone()
        if strength <= 0:
            return (model, latent)
        true = model.get_model_object("latent_format").process_in(clean)
        flat = _background(frames)
        backdrop = ~_cells(~flat) & ~painted  # only background pixels, none of them masked
        figure = ~_cells(flat) & ~painted
        if int(figure.sum()) < MIN_CELLS:
            figure = ~painted
        has_backdrop = int(backdrop.sum()) >= MIN_CELLS
        if int(figure.sum()) < MIN_CELLS:
            return (model, latent)

        def remove_drift(args):
            denoised = args["denoised"]
            clip = denoised[:, :, extra:].float()
            target = true.to(clip)
            known = figure.to(clip.device)
            gain, drawn_mean, true_mean = _fit(clip[0][:, known], target[0][:, known])
            shape = (1, -1, 1, 1, 1)
            fixed = (clip - drawn_mean.view(shape)) * gain.view(shape) + true_mean.view(shape)
            if has_backdrop:
                area = backdrop.to(clip.device)
                drawn_color = clip[0][:, area].median(dim=1).values.view(shape)
                true_color = target[0][:, area].median(dim=1).values.view(shape)
                distance = (clip - drawn_color).norm(dim=1, keepdim=True)
                gate = torch.exp(-((distance / BACKGROUND_TOLERANCE) ** 2))
                fixed = torch.lerp(fixed, clip - drawn_color + true_color, gate)
            fixed = torch.lerp(clip, fixed, strength).to(denoised)
            return torch.cat((denoised[:, :, :extra], fixed), dim=2)

        model.set_model_sampler_post_cfg_function(remove_drift)
        return (model, latent)
