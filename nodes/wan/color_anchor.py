"""Keep WAN's colors from drifting while it fills a loop seam.

When WAN fills the gap from WAN Loop Bridge, it redraws the context frames around the gap
too, and everything it draws comes out slightly off in color. The true context frames are
known, so at every sampling step this node measures the drift there and takes it out of
the model's prediction, before the next step builds on it. No color correction happens
after sampling, and nothing has to be tuned per clip.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

STILL_DIFFERENCE = 0.04  # max change across the gap for a pixel to count as background
BACKGROUND_TOLERANCE = 1.5  # latent distance from the background drift that still counts


def _known_latents(known: list[bool]) -> list[int]:
    """Return the latent frames made only of known frames (WAN packs frames as 1, then 4s)."""
    groups = [known[:1], *(known[i : i + 4] for i in range(1, len(known), 4))]
    return [index for index, group in enumerate(groups) if all(group)]


def _fill_gaps(frames: torch.Tensor, known: list[bool]) -> torch.Tensor:
    """Crossfade over unknown frames, so they don't tint the encoding of known ones."""
    filled = frames.clone()
    kept = [index for index, is_known in enumerate(known) if is_known]
    for index, is_known in enumerate(known):
        if is_known:
            continue
        before = max((k for k in kept if k < index), default=kept[0])
        after = min((k for k in kept if k > index), default=kept[-1])
        blend = (index - before) / (after - before) if after != before else 0.0
        filled[index] = torch.lerp(frames[before], frames[after], blend)
    return filled


def _drift_weights(known: list[int], count: int) -> torch.Tensor:
    """Return (count, len(known)) weights that fade the drift of known latents across the gap."""
    runs: list[list[int]] = []
    for index in known:
        if runs and index == runs[-1][-1] + 1:
            runs[-1].append(index)
        else:
            runs.append([index])
    weights = torch.zeros(count, len(known))
    for index in range(count):
        before = next((run for run in reversed(runs) if run[0] <= index), runs[0])
        after = next((run for run in runs if run[-1] >= index), runs[-1])
        blend = 0.0 if before is after else (index - before[-1]) / (after[0] - before[-1])
        for run, share in ((before, 1 - blend), (after, blend)):
            for latent in run:
                weights[index, known.index(latent)] += share / len(run)
    return weights


def _blur(image: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian blur over the last two dimensions."""
    radius = max(1, int(sigma * 2.5))
    offsets = torch.arange(-radius, radius + 1, device=image.device, dtype=image.dtype)
    kernel = torch.exp(-(offsets**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    flat = image.flatten(0, -3)[:, None]
    flat = F.conv2d(F.pad(flat, (radius, radius, 0, 0), mode="replicate"), kernel.view(1, 1, 1, -1))
    flat = F.conv2d(F.pad(flat, (0, 0, radius, radius), mode="replicate"), kernel.view(1, 1, -1, 1))
    return flat.view_as(image)


def _still_area(frames: torch.Tensor, known: list[bool], size: tuple[int, int]) -> torch.Tensor:
    """Mark latent pixels that look the same on both sides of the gap (the background)."""
    unknown = [index for index, is_known in enumerate(known) if not is_known]
    first, last = max(unknown[0] - 1, 0), min(unknown[-1] + 1, len(frames) - 1)
    change = (frames[first, ..., :3] - frames[last, ..., :3]).abs().amax(dim=-1)
    change = F.adaptive_max_pool2d(change[None, None].float(), size)
    still = (change < STILL_DIFFERENCE).float()
    return (-F.max_pool2d(-still, 3, 1, 1))[0, 0] > 0.5


class WANColorAnchor:
    """Patch a WAN model so the frames it generates keep the colors of the context frames."""

    CATEGORY = "conditioning/video_models"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    OUTPUT_TOOLTIPS = ("The model to give the KSampler.",)
    FUNCTION = "patch"
    DESCRIPTION = (
        "Put between the model and the KSampler of a WAN Loop Bridge workflow. While sampling, "
        "it measures WAN's color drift on the context frames and removes it, so the generated "
        "frames match the clip. Works with any clip, sampler and seed."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "vae": ("VAE",),
                "frames": (
                    "IMAGE",
                    {"tooltip": "The frames output of WAN Loop Bridge (the control video)."},
                ),
                "mask": (
                    "MASK",
                    {"tooltip": "The mask output of WAN Loop Bridge: white on generated frames."},
                ),
                "strength": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 1.5,
                        "step": 0.05,
                        "tooltip": "1 removes all the measured drift, 0 turns the node off.",
                    },
                ),
            }
        }

    def patch(self, model, vae, frames, mask, strength=1.0):
        known = (mask.flatten(1).mean(dim=1) < 0.5).tolist()
        if len(known) != len(frames):
            raise ValueError(f"mask has {len(known)} frames but frames has {len(frames)}.")
        if all(known) or not any(known):
            raise ValueError("WAN Color Anchor needs both context frames and generated frames.")
        latents = _known_latents(known)
        if not latents:
            raise ValueError("WAN Color Anchor needs at least one full group of context frames.")

        model = model.clone()
        clean = vae.encode(_fill_gaps(frames, known)[..., :3])
        clean = model.get_model_object("latent_format").process_in(clean)
        count = clean.shape[2]
        weights = _drift_weights(latents, count)
        still = _still_area(frames, known, clean.shape[-2:])
        use_background = int(still.sum()) >= 16

        def remove_drift(args):
            denoised = args["denoised"]
            # A reference image adds latent frames in front of the clip.
            extra = denoised.shape[2] - count
            if extra < 0 or denoised.shape[-2:] != clean.shape[-2:]:
                raise ValueError(
                    f"WAN Color Anchor was set up for {tuple(clean.shape[2:])} latents, but "
                    f"the sampler uses {tuple(denoised.shape[2:])}. Connect the WAN Loop "
                    "Bridge outputs that feed this sampler."
                )
            clip = denoised[:, :, extra:]
            error = clip - clean.to(clip)
            area = still.to(clip.device)
            if use_background:
                background = error[..., area].float().median(dim=-1).values.to(clip)[..., None, None]
                subject = error[:, :, latents][..., ~area].mean(dim=-1)
                subject = torch.einsum("bck,tk->bct", subject, weights.to(clip))[..., None, None]
                distance = (error - background).norm(dim=1, keepdim=True)
                gate = _blur(torch.exp(-((distance / BACKGROUND_TOLERANCE) ** 2)) * area.to(clip), 0.7)
                drift = gate * background + (1 - gate) * subject
            else:
                context = error[:, :, latents].mean(dim=(-2, -1))
                drift = torch.einsum("bck,tk->bct", context, weights.to(clip))[..., None, None]
            return torch.cat((denoised[:, :, :extra], clip - strength * drift), dim=2)

        if strength > 0:
            model.set_model_sampler_post_cfg_function(remove_drift)
        return (model,)
