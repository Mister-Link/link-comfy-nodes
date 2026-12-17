"""Match Subject Position: rescale and move the slave's subject into the master's subject box.

Each subject is found as the pixels that differ from the image's background color
(estimated from the image border), unless a mask is supplied. The slave's subject
is scaled to the master subject's height (top and bottom rows match) and shifted
horizontally so the two bodies line up (center of mass).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _parse_hex(color: str):
    c = (color or "").strip().lstrip("#")
    if len(c) != 6:
        return None
    try:
        return [int(c[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    except ValueError:
        return None


def _background_color(img: torch.Tensor, border: int) -> torch.Tensor:
    """Median color of the image's outer border. img: [H, W, C]."""
    h, w = img.shape[:2]
    b = max(1, min(border, h // 4, w // 4))
    edge = torch.cat([
        img[:b].reshape(-1, img.shape[2]),
        img[-b:].reshape(-1, img.shape[2]),
        img[:, :b].reshape(-1, img.shape[2]),
        img[:, -b:].reshape(-1, img.shape[2]),
    ])
    return edge.median(dim=0).values


def _subject_mask(img: torch.Tensor, threshold: float, border: int) -> torch.Tensor:
    rgb = img[..., :3]
    bg = _background_color(rgb, border)
    return (rgb - bg).abs().amax(dim=-1) > threshold


def _center_of_mass_x(mask: torch.Tensor) -> float:
    return torch.nonzero(mask, as_tuple=True)[1].float().mean().item()


def _bbox(mask: torch.Tensor, min_pixels: int):
    """(x0, y0, x1, y1), exclusive ends, ignoring rows/columns with < min_pixels hits."""
    rows = torch.nonzero(mask.sum(dim=1) >= min_pixels).flatten()
    cols = torch.nonzero(mask.sum(dim=0) >= min_pixels).flatten()
    if rows.numel() == 0 or cols.numel() == 0:
        return None
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


class MatchSubjectPositionNode:
    """Scale and position the slave image's subject to occupy the master's subject box."""

    CATEGORY = "image/transform"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "mask", "info")
    FUNCTION = "match"
    DESCRIPTION = (
        "Scales the slave's subject to the master subject's height and moves it so the two "
        "superimpose: same top and bottom, bodies lined up horizontally."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "master": ("IMAGE", {"tooltip": "Reference: its subject box is the target."}),
                "slave": ("IMAGE", {"tooltip": "Image whose subject is moved and scaled."}),
                "output_size": (["master", "slave"], {
                    "default": "master",
                    "tooltip": "Canvas size of the result. 'slave' keeps the slave's size and maps "
                               "the master box onto it proportionally.",
                }),
                "threshold": ("FLOAT", {
                    "default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "How different from the border color a pixel must be to count as subject.",
                }),
                "background": ("STRING", {
                    "default": "",
                    "tooltip": "Fill color for the new canvas, e.g. #507ba8. Empty: the slave's own "
                               "background color.",
                }),
            },
            "optional": {
                "master_mask": ("MASK", {"tooltip": "Subject mask for master (overrides detection)."}),
                "slave_mask": ("MASK", {"tooltip": "Subject mask for slave (overrides detection)."}),
            },
        }

    def match(self, master, slave, output_size,
              threshold, background, master_mask=None, slave_mask=None):
        border = 4
        min_pixels = 2
        out_images, out_masks, info = [], [], []

        for i in range(slave.shape[0]):
            m_img = master[i % master.shape[0]]
            s_img = slave[i]
            mh, mw = m_img.shape[:2]
            sh, sw, sc = s_img.shape

            m_mask = (master_mask[i % master_mask.shape[0]] > 0.5) if master_mask is not None \
                else _subject_mask(m_img, threshold, border)
            s_mask = (slave_mask[i % slave_mask.shape[0]] > 0.5) if slave_mask is not None \
                else _subject_mask(s_img, threshold, border)

            m_box = _bbox(m_mask, min_pixels)
            s_box = _bbox(s_mask, min_pixels)

            W, H = (mw, mh) if output_size == "master" else (sw, sh)
            fill = _parse_hex(background)
            if fill is None:
                fill = _background_color(s_img[..., :3], border).tolist()
            fill = (fill + [1.0] * sc)[:sc]
            canvas = torch.tensor(fill, dtype=s_img.dtype, device=s_img.device).expand(H, W, sc).clone()
            out_mask = torch.zeros(H, W, dtype=s_img.dtype, device=s_img.device)

            if m_box is None or s_box is None:
                which = "master" if m_box is None else "slave"
                info.append(f"[{i}] no subject found in {which}; output is the background only")
                out_images.append(canvas)
                out_masks.append(out_mask)
                continue

            # Master box in output-canvas coordinates.
            kx, ky = W / mw, H / mh
            tx0, ty0 = m_box[0] * kx, m_box[1] * ky
            th = (m_box[3] - m_box[1]) * ky
            cw, ch = s_box[2] - s_box[0], s_box[3] - s_box[1]

            # Same top-to-bottom height as the master subject; feet on the master's lowest row.
            # Width follows from the slave's own proportions (a wide master pose doesn't shrink it).
            scale = th / ch
            nw, nh = max(1, round(cw * scale)), max(1, round(ch * scale))
            px = round(_center_of_mass_x(m_mask) * kx - (_center_of_mass_x(s_mask) - s_box[0]) * scale)
            py = round(ty0 + th - nh)

            crop = s_img[s_box[1]:s_box[3], s_box[0]:s_box[2]]
            crop_mask = s_mask[s_box[1]:s_box[3], s_box[0]:s_box[2]].to(s_img.dtype)
            both = torch.cat([crop, crop_mask[..., None]], dim=-1).permute(2, 0, 1)[None]
            resized = F.interpolate(both, size=(nh, nw), mode="bilinear",
                                    align_corners=False, antialias=scale < 1)[0].permute(1, 2, 0)
            r_img, r_mask = resized[..., :sc].clamp(0, 1), resized[..., sc].clamp(0, 1)

            # Paste with clipping (match_height/width can overflow the canvas).
            x0, y0 = max(px, 0), max(py, 0)
            x1, y1 = min(px + nw, W), min(py + nh, H)
            if x1 > x0 and y1 > y0:
                canvas[y0:y1, x0:x1] = r_img[y0 - py:y1 - py, x0 - px:x1 - px]
                out_mask[y0:y1, x0:x1] = r_mask[y0 - py:y1 - py, x0 - px:x1 - px]

            info.append(
                f"[{i}] master box {m_box} -> slave box {s_box} scaled x{scale:.3f} "
                f"to {nw}x{nh} at ({px},{py}) on {W}x{H}"
            )
            out_images.append(canvas)
            out_masks.append(out_mask)

        return (torch.stack(out_images), torch.stack(out_masks), "\n".join(info))
