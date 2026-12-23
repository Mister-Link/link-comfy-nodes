"""Experimental: turn a source video + per-frame mask into a SCAIL-2 inpaint latent.

SCAIL-2 was trained with up to 5 clean "history" frames at the start of a clip, marked
by a dedicated input channel. By default ComfyUI marks every kept latent frame that way
and feeds it in noise-free, including ones after the masked part. The model never saw
that, and generated frames drift brighter and more saturated towards them.

So only the leading history is presented as clean here. Every other kept area is shown at
the same noise level as the frames being generated and pinned to the source each step.
Needs a native sampler (KSampler etc.), not WanVideoWrapper's.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


TEMPORAL_STRIDE = 4
SPATIAL_STRIDE = 8
KEEP_KEY = "scail_keep"  # samplers copy unknown latent keys through
HISTORY_LATENT_FRAMES = 2  # 5 video frames, what SCAIL-2 was trained with
FILL_BLEND = "blend neighbours"
FILL_SOURCE = "keep source"


def _group_mask(mask: torch.Tensor) -> torch.Tensor:
    """(T, H, W) binary mask -> (T_lat, H/8, W/8); any white pixel marks the latent cell.

    WAN packs frames as [1] + groups of 4, so plain interpolation would misalign.
    """
    padded = torch.cat([mask[:1].repeat(TEMPORAL_STRIDE - 1, 1, 1), mask], dim=0)
    pooled = F.max_pool3d(
        padded[None, None],
        kernel_size=(TEMPORAL_STRIDE, SPATIAL_STRIDE, SPATIAL_STRIDE),
        stride=(TEMPORAL_STRIDE, SPATIAL_STRIDE, SPATIAL_STRIDE),
    )
    return pooled[0, 0]


def _ungroup_mask(latent_mask: torch.Tensor) -> torch.Tensor:
    """(T_lat, h, w) -> (T, H, W) mask of the pixels that are really regenerated."""
    frames = latent_mask.repeat_interleave(TEMPORAL_STRIDE, dim=0)[TEMPORAL_STRIDE - 1 :]
    return frames.repeat_interleave(SPATIAL_STRIDE, 1).repeat_interleave(SPATIAL_STRIDE, 2)


def _blend_blank_frames(frames: torch.Tensor, blank: list[bool]) -> torch.Tensor:
    """Replace fully masked frames with a crossfade between the nearest kept frames."""
    kept = [i for i, is_blank in enumerate(blank) if not is_blank]
    if not kept or len(kept) == len(blank):
        return frames
    out = frames.clone()
    for i, is_blank in enumerate(blank):
        if not is_blank:
            continue
        before = max((k for k in kept if k < i), default=None)
        after = min((k for k in kept if k > i), default=None)
        if before is None or after is None:
            out[i] = frames[after if before is None else before]
        else:
            out[i] = torch.lerp(frames[before], frames[after], (i - before) / (after - before))
    return out


def _clean_history(denoise_mask: torch.Tensor) -> torch.Tensor:
    """(T_lat,) bool: fully kept frames at the start, up to the trained history length."""
    kept = denoise_mask.amax(dim=(0, 1, 3, 4)) < 0.5
    history = torch.cumprod(kept.int(), dim=0).bool()
    history[HISTORY_LATENT_FRAMES:] = False
    return history


def _patch_model(model):
    """Clone the model so only leading history frames are treated as clean."""
    base = model.model
    if type(base).__name__ != "WAN21_SCAIL2":
        raise ValueError(
            "SCAIL Masked Latent needs a SCAIL-2 model (e.g. wan2.1_14B_SCAIL_2_fp16). "
            f"Got {type(base).__name__}; SCAIL-preview has no clean-frame input."
        )
    concat_cond = type(base).concat_cond

    def history_concat_cond(**kwargs):
        out = concat_cond(base, **kwargs)
        mask = kwargs.get("denoise_mask")
        if out is None or mask is None or mask.ndim != 5:
            return out
        return out * _clean_history(mask).to(out).view(1, 1, -1, 1, 1)

    def history_scale_latent_inpaint(sigma, noise, latent_image, denoise_mask=None, **kwargs):
        sigma = sigma.reshape([sigma.shape[0]] + [1] * (noise.ndim - 1))
        noised = base.model_sampling.noise_scaling(sigma, noise, latent_image)
        if denoise_mask is None or denoise_mask.ndim != 5:
            return noised
        history = _clean_history(denoise_mask).to(noised.device).view(1, 1, -1, 1, 1)
        return torch.where(history, latent_image, noised)

    patched = model.clone()
    patched.add_object_patch("concat_cond", history_concat_cond)
    patched.add_object_patch("scale_latent_inpaint", history_scale_latent_inpaint)
    return patched


class SCAILMaskedLatent:
    """Lock the black areas of a mask to a source video and let SCAIL-2 regenerate the rest."""

    CATEGORY = "conditioning/video_models"
    EXPERIMENTAL = True
    DESCRIPTION = (
        "Experimental. Place between WanSCAILToVideo and a native sampler (KSampler): both the "
        "model and latent outputs must go to the sampler. White areas or frames are "
        "regenerated, black ones follow the source video. Decode with SCAIL "
        "Masked Decode to get the kept frames back untouched."
    )
    RETURN_TYPES = ("LATENT", "MASK", "MODEL")
    RETURN_NAMES = ("latent", "actual_mask", "model")
    OUTPUT_TOOLTIPS = (
        "Source video latent with the mask attached. Connect to the sampler's latent input.",
        "What will really be regenerated once the mask is rounded out to WAN's 4-frame groups "
        "and 8-pixel blocks.",
        "SCAIL-2 model set up for the mask. Connect to the sampler, or colors will drift.",
    )
    FUNCTION = "build"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (
                    "MODEL",
                    {"tooltip": "SCAIL-2 model, after any LoRA, shift or NAG nodes."},
                ),
                "latent": (
                    "LATENT",
                    {"tooltip": "Latent output of WanSCAILToVideo. Sets the size and length."},
                ),
                "vae": ("VAE",),
                "source_video": (
                    "IMAGE",
                    {"tooltip": "Video to edit. Use the frames you want kept, not the pose video."},
                ),
                "mask": (
                    "MASK",
                    {
                        "tooltip": (
                            "White = regenerate, black = keep. One mask per source frame, or a "
                            "single mask for every frame. Use fully white masks to redo whole frames."
                        )
                    },
                ),
                "grow_mask": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 512,
                        "step": 1,
                        "tooltip": "Expand white areas by this many pixels. No effect on whole-frame masks.",
                    },
                ),
                "masked_frames": (
                    [FILL_BLEND, FILL_SOURCE],
                    {
                        "default": FILL_BLEND,
                        "tooltip": (
                            "What to put in fully white frames before encoding. WAN's VAE carries "
                            "earlier frames forward, so blank frames can tint the kept frames after "
                            "them. Blend neighbours crossfades the kept frames on each side."
                        ),
                    },
                ),
            },
            "optional": {
                "video_frame_offset": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 1000000,
                        "forceInput": True,
                        "tooltip": (
                            "Only for chunked videos: connect the same WanSCAILToVideo's "
                            "video_frame_offset output so the matching source frames are used."
                        ),
                    },
                ),
            },
        }

    def build(
        self,
        model,
        latent,
        vae,
        source_video,
        mask,
        grow_mask=0,
        masked_frames=FILL_BLEND,
        video_frame_offset=0,
    ):
        import comfy.utils

        patched_model = _patch_model(model)
        base = latent["samples"]
        if base.ndim != 5:
            raise ValueError("latent must be a video latent from WanSCAILToVideo.")
        length = (base.shape[2] - 1) * TEMPORAL_STRIDE + 1
        height, width = base.shape[3] * SPATIAL_STRIDE, base.shape[4] * SPATIAL_STRIDE

        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        count = source_video.shape[0]
        if mask.shape[0] == 1:
            mask = mask.expand(count, -1, -1)
        elif mask.shape[0] != count:
            raise ValueError(
                f"mask has {mask.shape[0]} frames but source_video has {count}. "
                "They must match, or use a single mask."
            )

        # WanSCAILToVideo outputs the offset of the *next* chunk.
        start = max(0, int(video_frame_offset) - length)
        if start >= count:
            raise ValueError(
                f"This chunk starts at frame {start}, but source_video only has {count} frames."
            )
        frames = source_video[start : start + length, ..., :3]
        mask = mask[start : start + length]

        frames = comfy.utils.common_upscale(
            frames.movedim(-1, 1), width, height, "bicubic", "center"
        ).movedim(1, -1).clamp(0.0, 1.0)
        mask = comfy.utils.common_upscale(
            mask.unsqueeze(1).float().to(frames.device), width, height, "bilinear", "center"
        )
        mask = (mask > 0.5).float()
        if grow_mask > 0:
            size = 2 * int(grow_mask) + 1
            mask = F.max_pool2d(mask, (size, 1), stride=1, padding=(int(grow_mask), 0))
            mask = F.max_pool2d(mask, (1, size), stride=1, padding=(0, int(grow_mask)))
        mask = mask[:, 0]

        # Frames past the end of the source have nothing to keep, so generate them.
        missing = length - frames.shape[0]
        if missing > 0:
            frames = torch.cat([frames, frames[-1:].repeat(missing, 1, 1, 1)], dim=0)
            mask = torch.cat([mask, torch.ones_like(mask[:1]).repeat(missing, 1, 1)], dim=0)

        # Remembered for SCAILMaskedDecode, before any placeholder frames are filled in.
        keep_frames, keep_mask = frames.cpu(), mask.cpu()

        if masked_frames == FILL_BLEND:
            frames = _blend_blank_frames(frames, (mask.amin(dim=(1, 2)) > 0.5).tolist())

        samples = vae.encode(frames).to(device=base.device, dtype=base.dtype)
        if samples.shape[1:] != base.shape[1:]:
            raise ValueError(
                f"Encoded video is {tuple(samples.shape)} but the latent is {tuple(base.shape)}. "
                "Use the same WAN VAE as WanSCAILToVideo."
            )
        samples = samples.repeat(base.shape[0], 1, 1, 1, 1)
        noise_mask = _group_mask(mask)[None, None].to(device=base.device, dtype=base.dtype)

        # Keep the previous_frames anchor WanSCAILToVideo already locked in.
        anchor = latent.get("noise_mask")
        if anchor is not None:
            anchor = anchor.to(noise_mask)
            samples = torch.where(anchor < 0.5, base, samples)
            noise_mask = torch.minimum(noise_mask, anchor)
            # Anchored areas come from the previous chunk, not from source_video.
            anchored = _ungroup_mask((anchor[0, 0] < 0.5).float()).to(keep_mask)
            keep_mask = torch.maximum(keep_mask, anchored)

        out = dict(latent)
        out["samples"] = samples
        out["noise_mask"] = noise_mask
        out[KEEP_KEY] = {"frames": keep_frames, "mask": keep_mask}
        return (out, _ungroup_mask(noise_mask[0, 0]).cpu().float(), patched_model)


class SCAILMaskedDecode:
    """VAE decode that returns the source pixels wherever the mask said to keep them.

    WAN's VAE decodes each frame relative to the previous ones, so kept frames after a
    regenerated gap come out ghosted even though their latents are untouched.
    """

    CATEGORY = "conditioning/video_models"
    EXPERIMENTAL = True
    DESCRIPTION = (
        "Experimental. Use instead of VAE Decode after sampling a SCAIL Masked Latent. White mask "
        "areas come from the sampler, black ones are the original source_video pixels."
    )
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("frames",)
    FUNCTION = "decode"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": (
                    "LATENT",
                    {"tooltip": "Sampler output that started from SCAIL Masked Latent."},
                ),
                "vae": ("VAE",),
            }
        }

    def decode(self, samples, vae):
        keep = samples.get(KEEP_KEY)
        if keep is None:
            raise ValueError(
                "This latent has no source frames attached. Connect the sampler that uses "
                "SCAIL Masked Latent's latent output directly to this node."
            )
        images = vae.decode(samples["samples"])
        if images.ndim == 4:
            images = images.unsqueeze(0)
        frames = keep["frames"].to(images)
        if images.shape[1:] != frames.shape:
            raise ValueError(
                f"Decoded video is {tuple(images.shape[1:])} but the source frames are "
                f"{tuple(frames.shape)}. Do not resize or trim the latent before decoding."
            )
        regenerate = keep["mask"].to(images.device)[None, ..., None] > 0.5
        images = torch.where(regenerate, images, frames[None])
        return (images.flatten(0, 1),)
