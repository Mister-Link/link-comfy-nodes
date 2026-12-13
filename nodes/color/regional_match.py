"""Animation Match Shade & Color: per-region Lab color + shading matching across frames.

Purpose: some frames of a sequence (e.g. inpainted/regenerated ones) drift in
color. This node pulls every frame back to the palette of the good frames so
it's not visible where inpainting happened.

How it works (same algorithm as the RefMatch desktop tool):
  * only figure pixels are used (alpha / mask; falls back to a solid-backdrop
    detection from the image corners);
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

import torch

from .hist_match import _lab_to_rgb_torch, _rgb_to_lab_torch

_CHUNK = 1 << 20
_REGIONS = 10
_SOFTNESS = 6.0      # Lab blend width between color groups
_BG_THRESHOLD = 12.0  # Lab distance from backdrop color to count as figure
_PRIOR_PX = 1500.0   # groups with few pixels in a frame are trusted less (shrink to reference)

# pass 2 (shading consistency across frames)
_BANDS = 8           # horizontal bands over the figure's height (hat, hair, torso, skirt, legs...)
_MATERIALS = 8       # material groups (light and shadow of one material stay together)
_MAT_L_WEIGHT = 0.35 # how much lightness counts when grouping materials
_QUANTILES = 19     # 5th..95th percentile; extremes (specular highlights, outlines) aren't matched
_MAX_SHIFT = 6.0    # most a pixel's lightness may move in pass 2 (Lab L units)
_MIN_PX = 12         # fewest pixels in a band/material cell to measure it


def _corner_median(x: torch.Tensor) -> torch.Tensor:
    h, w = x.shape[:2]
    c = max(4, min(h, w) // 40)
    parts = [x[:c, :c], x[:c, -c:], x[-c:, :c], x[-c:, -c:]]
    return torch.cat([p.reshape(-1, *x.shape[2:]) for p in parts]).median(dim=0).values


def _alpha(img: torch.Tensor, lab: torch.Tensor, mask):
    """Return (alpha [B,H,W] in 0..1, has_alpha). Accepts ComfyUI-style masks
    (1 = transparent, as LoadImage/Load Folder output) or 1 = figure; the
    orientation is detected from the corners (figure doesn't fill the corners)."""
    b, h, w = lab.shape[:3]
    if mask is not None:
        m = mask.to(lab.device).float()
        if m.dim() == 2:
            m = m.unsqueeze(0)
        if m.shape[1:] != (h, w):
            m = torch.nn.functional.interpolate(m.unsqueeze(1), size=(h, w), mode="bilinear")[:, 0]
        if m.shape[0] == 1 and b > 1:
            m = m.expand(b, -1, -1)
        if m.max() > 0 and (m < 1).any():
            corners = torch.stack([_corner_median(m[i]) for i in range(m.shape[0])]).mean()
            return (1 - m if corners > 0.5 else m), True
    if img.shape[-1] == 4 and (img[..., 3] < 0.5).any():
        return img[..., 3], True
    bgs = torch.stack([_corner_median(lab[i]) for i in range(b)])
    return ((lab - bgs[:, None, None, :]).norm(dim=-1) > _BG_THRESHOLD).float(), False


def _sample(points, n, gen):
    if points.shape[0] <= n:
        return points
    return points[torch.randperm(points.shape[0], generator=gen, device=points.device)[:n]]


def _kmeans(points, k, gen, iters=25):
    centers = points[torch.randint(points.shape[0], (1,), generator=gen, device=points.device)]
    for _ in range(1, k):
        d = torch.cdist(points, centers).min(dim=1).values ** 2
        if d.sum() <= 0:
            break
        centers = torch.cat([centers, points[torch.multinomial(d / d.sum(), 1, generator=gen)]])
    for _ in range(iters):
        assign = torch.cdist(points, centers).argmin(dim=1)
        new = torch.zeros_like(centers).index_add_(0, assign, points)
        new = new / torch.bincount(assign, minlength=centers.shape[0]).clamp(min=1).unsqueeze(1)
        done = torch.allclose(new, centers, atol=1e-3)
        centers = new
        if done:
            break
    return centers


def _soft(points, centers):
    d = torch.cdist(points, centers) ** 2
    d = d - d.min(dim=1, keepdim=True).values
    w = torch.exp(-d / (2 * _SOFTNESS ** 2))
    return w / w.sum(dim=1, keepdim=True)


def _stats(points, centers):
    """Per-group pixel weight, mean and std."""
    k = centers.shape[0]
    s0 = torch.zeros(k, 1, device=points.device)
    s1 = torch.zeros(k, 3, device=points.device)
    s2 = torch.zeros(k, 3, device=points.device)
    for i in range(0, points.shape[0], _CHUNK):
        p = points[i:i + _CHUNK]
        w = _soft(p, centers)
        s0 += w.sum(0).unsqueeze(1)
        s1 += w.T @ p
        s2 += w.T @ (p * p)
    mu = s1 / (s0 + 1e-6)
    sd = (s2 / (s0 + 1e-6) - mu ** 2).clamp(min=0).sqrt() + 1e-3
    return s0, mu, sd


def _transfer(points, centers, mu_s, sd_s, mu_t, sd_t):
    ratio = (sd_t / sd_s).clamp(0.7, 1.4)
    out = torch.empty_like(points)
    for i in range(0, points.shape[0], _CHUNK):
        p = points[i:i + _CHUNK]
        w = _soft(p, centers)
        moved = torch.zeros_like(p)
        for k in range(centers.shape[0]):
            moved += w[:, k:k + 1] * ((p - mu_s[k]) * ratio[k] + mu_t[k])
        out[i:i + _CHUNK] = moved
    return out


def _interp(x, xp, fp):
    """np.interp for 1-D torch tensors (xp ascending, clamps at the ends)."""
    xp = torch.cummax(xp, 0).values
    idx = torch.searchsorted(xp, x.contiguous()).clamp(1, xp.shape[0] - 1)
    x0, x1 = xp[idx - 1], xp[idx]
    y0, y1 = fp[idx - 1], fp[idx]
    t = ((x - x0) / (x1 - x0).clamp(min=1e-6)).clamp(0, 1)
    return y0 + t * (y1 - y0)


def _shading_pass(labs, solids, toucheds, ref_idx, gen, dev):
    """Make each frame's light/shadow distribution per (vertical band, material)
    match the median over the reference frames. Fixes inpainted frames whose
    average colors match but whose shading is flatter/darker. labs: list of
    [H,W,3] Lab tensors on dev (modified copies returned)."""
    n = len(labs)
    w_l = torch.tensor([_MAT_L_WEIGHT, 1.0, 1.0], device=dev)
    pts = torch.cat([_sample(labs[i][solids[i]], 20000, gen) for i in range(n) if solids[i].any()])
    if pts.shape[0] < _MATERIALS * 10:
        return labs
    mats = _kmeans(pts * w_l, _MATERIALS, gen)
    q = torch.linspace(0.05, 0.95, _QUANTILES, device=dev)
    centers_b = (torch.arange(_BANDS, device=dev) + 0.5) / _BANDS

    def weights(P, yrel):
        d = torch.cdist(P * w_l, mats) ** 2
        d = d - d.min(1, keepdim=True).values
        wm = torch.exp(-d / (2 * _SOFTNESS ** 2))
        wm = wm / wm.sum(1, keepdim=True)
        wb = (1 - (yrel[:, None] - centers_b[None]).abs() * _BANDS).clamp(min=0)
        wb = wb / wb.sum(1, keepdim=True).clamp(min=1e-9)
        return wm, wb, d.argmin(1), (yrel * _BANDS).long().clamp(0, _BANDS - 1)

    stats = torch.full((n, _BANDS, _MATERIALS, 3, _QUANTILES), float("nan"), device=dev)
    cache = []
    for i in range(n):
        if not solids[i].any():
            cache.append(None)
            continue
        rows = torch.nonzero(solids[i].any(1)).flatten()
        y0, y1 = rows[0].float(), rows[-1].float() + 1
        yy, xx = torch.nonzero(toucheds[i], as_tuple=True)
        P = labs[i][yy, xx]
        yrel = ((yy.float() - y0) / (y1 - y0)).clamp(0, 1)
        wm, wb, hm, hb = weights(P, yrel)
        solid_here = solids[i][yy, xx]
        for b in range(_BANDS):
            for k in range(_MATERIALS):
                sel = P[(hb == b) & (hm == k) & solid_here]
                if sel.shape[0] >= _MIN_PX:
                    stats[i, b, k] = torch.quantile(sel, q, dim=0).T
        cache.append((yy, xx, P, wm, wb))

    ref = torch.nanmedian(stats[ref_idx], dim=0).values
    out = []
    for i in range(n):
        lab = labs[i]
        if cache[i] is None:
            out.append(lab)
            continue
        yy, xx, P, wm, wb = cache[i]
        acc = torch.zeros_like(P)
        tot = torch.zeros(P.shape[0], 1, device=dev)
        for b in range(_BANDS):
            inb = wb[:, b] > 0
            if not inb.any():
                continue
            Pb = P[inb]
            for k in range(_MATERIALS):
                w = (wb[inb, b] * wm[inb, k]).unsqueeze(1)
                src, dst = stats[i, b, k], ref[b, k]
                if torch.isnan(src).any() or torch.isnan(dst).any():
                    mapped = Pb
                else:
                    # lightness only, as a bounded offset: hue/chroma are pass 1's job,
                    # and unbounded quantile stretching turns faint sheen into glare
                    shift = _interp(Pb[:, 0], src[0], dst[0] - src[0]).clamp(-_MAX_SHIFT, _MAX_SHIFT)
                    mapped = Pb.clone()
                    mapped[:, 0] = Pb[:, 0] + shift
                acc[inb] += w * mapped
                tot[inb] += w
        new = lab.clone()
        new[yy, xx] = acc / tot.clamp(min=1e-9)
        out.append(new)
    return out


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

    def match(self, images, mask=None, reference_image=None, reference_mask=None):
        out_device = images.device
        dev = torch.device("cuda") if torch.cuda.is_available() else images.device
        gen = torch.Generator(device=dev)
        gen.manual_seed(0)

        img = images.to(torch.float32).clamp(0, 1)          # stays on its device (CPU usually)
        lab = torch.cat([_rgb_to_lab_torch(f.to(dev)[None, ..., :3]).cpu() for f in img])
        alpha, has_alpha = _alpha(img.cpu(), lab, mask)
        solid = alpha > 0.5          # pixels used to measure colors
        touched = alpha > 0.01       # pixels recolored (includes soft edges)
        n = lab.shape[0]

        if reference_image is not None:
            rimg = reference_image.to(torch.float32).clamp(0, 1).cpu()
            rlab = torch.cat([_rgb_to_lab_torch(f.to(dev)[None, ..., :3]).cpu() for f in rimg])
            ralpha, _ = _alpha(rimg, rlab, reference_mask)
            ref_pts = [rlab[i][ralpha[i] > 0.5].to(dev) for i in range(rlab.shape[0])]
        else:
            ref_pts = [lab[i][solid[i]].to(dev) for i in range(n)]

        frame_pts = [lab[i][solid[i]].to(dev) for i in range(n)]
        sample = torch.cat([_sample(p, max(2000, 100000 // len(ref_pts)), gen) for p in ref_pts if len(p)]
                           + [_sample(p, max(2000, 100000 // n), gen) for p in frame_pts if len(p)])
        if sample.shape[0] < _REGIONS * 10:
            return (images, (1 - alpha).to(out_device) if has_alpha else torch.zeros_like(alpha).to(out_device))
        centers = _kmeans(sample, _REGIONS, gen)

        # reference palette: per-group median over reference frames
        rs = [_stats(p, centers) for p in ref_pts if len(p)]
        mu_r = torch.stack([s[1] for s in rs]).median(dim=0).values
        sd_r = torch.stack([s[2] for s in rs]).median(dim=0).values

        new_labs = []
        for i in range(n):
            f_lab = lab[i].to(dev)
            m = touched[i].to(dev)
            if frame_pts[i].shape[0]:
                w, mu_f, sd_f = _stats(frame_pts[i], centers)
                # a group barely present in this frame can't be measured well: trust it less
                t = w / (w + _PRIOR_PX)
                mu_f = t * mu_f + (1 - t) * mu_r
                sd_f = t * sd_f + (1 - t) * sd_r
                f_lab = f_lab.clone()
                f_lab[m] = _transfer(f_lab[m], centers, mu_f, sd_f, mu_r, sd_r)
            new_labs.append(f_lab)

        # pass 2: even out light/shadow per body band across frames
        if n > 2:
            ref_idx = list(range(n))   # median over all frames: a few bad frames don't count
            new_labs = _shading_pass(new_labs, [solid[i].to(dev) for i in range(n)],
                                     [touched[i].to(dev) for i in range(n)], ref_idx, gen, dev)

        frames = []
        for i in range(n):
            rgb = img[i, ..., :3].to(dev).clone()
            m = touched[i].to(dev)
            rgb[m] = _lab_to_rgb_torch(new_labs[i][m])
            frames.append(rgb.cpu())
            new_labs[i] = None
        rgb = torch.stack(frames)
        out = torch.cat([rgb, alpha[..., None]], dim=-1) if has_alpha else rgb
        comfy_mask = 1 - alpha if has_alpha else torch.zeros_like(alpha)
        return (out.clamp(0, 1).to(out_device, images.dtype), comfy_mask.to(out_device))
