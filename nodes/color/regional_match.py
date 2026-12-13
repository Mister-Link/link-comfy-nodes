"""Regional (per-color-group) Lab color transfer.

Port of the RefMatch desktop tool's matcher. Unlike the global full-covariance
transfer in hist_match.py, this:
  * ignores the background (auto-detected from the image corners, from the
    alpha channel, or from optional masks), so a blue backdrop doesn't skew
    the character's colors;
  * clusters figure pixels of reference + target into shared color groups
    (cap, skin, hair, dress, ...) and matches each group's mean/contrast
    separately, blended softly between groups so there are no seams;
  * by default pools target statistics over the whole batch, so every frame
    of an animation gets the same correction (no flicker).
"""
from __future__ import annotations

import torch

from .hist_match import _lab_to_rgb_torch, _rgb_to_lab_torch

_CHUNK = 1 << 20


def _corner_bg(lab: torch.Tensor) -> torch.Tensor:
    h, w, _ = lab.shape
    c = max(4, min(h, w) // 40)
    corners = torch.cat([lab[:c, :c].reshape(-1, 3), lab[:c, -c:].reshape(-1, 3),
                         lab[-c:, :c].reshape(-1, 3), lab[-c:, -c:].reshape(-1, 3)])
    return corners.median(dim=0).values


def _figure_masks(img: torch.Tensor, lab: torch.Tensor, mask, mode: str, threshold: float):
    """Return (bool masks [B,H,W], per-image bg Lab [B,3] or None)."""
    b = lab.shape[0]
    if mask is not None:
        m = mask.to(lab.device).float()
        if m.dim() == 2:
            m = m.unsqueeze(0)
        if m.shape[0] == 1 and b > 1:
            m = m.expand(b, -1, -1)
        if m.shape[1:] != lab.shape[1:3]:
            m = torch.nn.functional.interpolate(m.unsqueeze(1), size=lab.shape[1:3], mode="bilinear")[:, 0]
        return m > 0.5, None
    if mode == "whole image":
        return torch.ones(lab.shape[:3], dtype=torch.bool, device=lab.device), None
    if img.shape[-1] == 4 and (img[..., 3] < 0.5).any():
        return img[..., 3] > 0.5, None
    bgs = torch.stack([_corner_bg(lab[i]) for i in range(b)])
    dist = (lab - bgs[:, None, None, :]).norm(dim=-1)
    return dist > threshold, bgs


def _sample(points: torch.Tensor, n: int, gen: torch.Generator) -> torch.Tensor:
    if points.shape[0] <= n:
        return points
    idx = torch.randperm(points.shape[0], generator=gen, device=points.device)[:n]
    return points[idx]


def _kmeans(points: torch.Tensor, k: int, gen: torch.Generator, iters: int = 25) -> torch.Tensor:
    # k-means++ init
    first = torch.randint(points.shape[0], (1,), generator=gen, device=points.device)
    centers = points[first]
    for _ in range(1, k):
        d = torch.cdist(points, centers).min(dim=1).values ** 2
        if d.sum() <= 0:
            break
        nxt = torch.multinomial(d / d.sum(), 1, generator=gen)
        centers = torch.cat([centers, points[nxt]])
    for _ in range(iters):
        assign = torch.cdist(points, centers).argmin(dim=1)
        new = torch.zeros_like(centers).index_add_(0, assign, points)
        cnt = torch.bincount(assign, minlength=centers.shape[0]).clamp(min=1).unsqueeze(1)
        new = new / cnt
        if torch.allclose(new, centers, atol=1e-3):
            centers = new
            break
        centers = new
    return centers


def _soft(points: torch.Tensor, centers: torch.Tensor, softness: float) -> torch.Tensor:
    d = torch.cdist(points, centers) ** 2
    d = d - d.min(dim=1, keepdim=True).values
    w = torch.exp(-d / (2 * softness ** 2))
    return w / w.sum(dim=1, keepdim=True)


def _stats(points, centers, softness):
    """Weighted per-cluster mean/std, computed in chunks."""
    k = centers.shape[0]
    s0 = torch.zeros(k, 1, device=points.device)
    s1 = torch.zeros(k, 3, device=points.device)
    s2 = torch.zeros(k, 3, device=points.device)
    for i in range(0, points.shape[0], _CHUNK):
        p = points[i:i + _CHUNK]
        w = _soft(p, centers, softness)
        s0 += w.sum(0).unsqueeze(1)
        s1 += w.T @ p
        s2 += w.T @ (p * p)
    s0 = s0 + 1e-6
    mu = s1 / s0
    sd = (s2 / s0 - mu ** 2).clamp(min=0).sqrt() + 1e-3
    return mu, sd


def _transfer(points, centers, softness, mu_s, sd_s, mu_t, sd_t, strength):
    ratio = (sd_t / sd_s).clamp(0.6, 1.6)
    out = torch.empty_like(points)
    for i in range(0, points.shape[0], _CHUNK):
        p = points[i:i + _CHUNK]
        w = _soft(p, centers, softness)
        moved = torch.zeros_like(p)
        for k in range(centers.shape[0]):
            moved += w[:, k:k + 1] * ((p - mu_s[k]) * ratio[k] + mu_t[k])
        out[i:i + _CHUNK] = p + (moved - p) * strength
    return out


class MatchColorsRegionalNode:
    """Per-region Lab color transfer with background masking (RefMatch algorithm)."""

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("matched_frames", "figure_mask")
    FUNCTION = "match"
    CATEGORY = "color"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_target": ("IMAGE",),
                "image_ref": ("IMAGE",),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "background": (["auto (corners/alpha)", "whole image"], {
                    "default": "auto (corners/alpha)",
                    "tooltip": "auto: ignore a solid backdrop (detected from the image corners) or "
                               "transparent pixels. whole image: match everything."}),
                "match_background": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Shift the target's backdrop color to the reference's (auto mode only)."}),
                "batch_stats": (["pooled (consistent across frames)", "per frame"], {
                    "default": "pooled (consistent across frames)"}),
                "regions": ("INT", {"default": 10, "min": 1, "max": 32,
                                    "tooltip": "Number of color groups matched separately."}),
                "softness": ("FLOAT", {"default": 6.0, "min": 0.5, "max": 40.0, "step": 0.5,
                                       "tooltip": "Lab blend width between groups. Higher = smoother, "
                                                  "more global."}),
                "bg_threshold": ("FLOAT", {"default": 12.0, "min": 1.0, "max": 60.0, "step": 0.5,
                                           "tooltip": "Lab distance from backdrop color to count as figure."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0x7fffffff}),
            },
            "optional": {
                "mask_target": ("MASK", {"tooltip": "Figure mask for the target (1 = figure). Overrides auto."}),
                "mask_ref": ("MASK", {"tooltip": "Figure mask for the reference (1 = figure). Overrides auto."}),
            },
        }

    def match(self, image_target, image_ref, strength=1.0, background="auto (corners/alpha)",
              match_background=True, batch_stats="pooled (consistent across frames)", regions=10,
              softness=6.0, bg_threshold=12.0, seed=0, mask_target=None, mask_ref=None):
        device = image_target.device
        tgt = image_target.to(device=device, dtype=torch.float32).clamp(0, 1)
        ref = image_ref.to(device=device, dtype=torch.float32).clamp(0, 1)
        if torch.cuda.is_available() and device.type == "cpu":
            dev = torch.device("cuda")
            tgt, ref = tgt.to(dev), ref.to(dev)
        else:
            dev = device
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))

        tgt_lab = _rgb_to_lab_torch(tgt[..., :3])
        ref_lab = _rgb_to_lab_torch(ref[..., :3])
        tmask, tbg = _figure_masks(tgt, tgt_lab, mask_target, background, bg_threshold)
        rmask, rbg = _figure_masks(ref, ref_lab, mask_ref, background, bg_threshold)

        ref_pts = ref_lab[rmask]
        tgt_pts_all = tgt_lab[tmask]
        if ref_pts.shape[0] < 100 or tgt_pts_all.shape[0] < 100 or strength <= 0:
            return (image_target, tmask.float().to(image_target.device))

        k = int(regions)
        sample = torch.cat([_sample(ref_pts, 50000, gen), _sample(tgt_pts_all, 50000, gen)])
        centers = _kmeans(sample, k, gen)
        mu_r, sd_r = _stats(ref_pts, centers, softness)

        pooled = batch_stats.startswith("pooled")
        mu_t, sd_t = _stats(tgt_pts_all, centers, softness) if pooled else (None, None)

        out_lab = tgt_lab.clone()
        for i in range(tgt_lab.shape[0]):
            m = tmask[i]
            pts = tgt_lab[i][m]
            if pts.shape[0] == 0:
                continue
            if not pooled:
                mu_t, sd_t = _stats(pts, centers, softness)
            out_lab[i][m] = _transfer(pts, centers, softness, mu_t, sd_t, mu_r, sd_r, float(strength))
            if match_background and tbg is not None and rbg is not None:
                ref_bg = rbg[0] if rbg.shape[0] == 1 else rbg[min(i, rbg.shape[0] - 1)]
                out_lab[i][~m] += (ref_bg - tbg[i]) * float(strength)

        out = _lab_to_rgb_torch(out_lab)
        if tgt.shape[-1] == 4:
            out = torch.cat([out, tgt[..., 3:4]], dim=-1)
        return (out.clamp(0, 1).to(device=image_target.device, dtype=image_target.dtype),
                tmask.float().to(image_target.device))
