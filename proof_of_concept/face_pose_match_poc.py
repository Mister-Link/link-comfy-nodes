"""Proof of concept for matching an illustrated subject to an OpenPose frame.

This is intentionally a standalone experiment, not a ComfyUI node yet.  It
uses two semantic anchors instead of the whole visible bounding box:

* the subject's face
* the bottom of the subject / pose skeleton

That keeps oversized accessories (such as the mushroom hat) from shrinking
the person.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


DEFAULT_SUBJECT = Path("/tmp/codex-clipboard-btwn4V.png")
DEFAULT_POSE = Path("/tmp/codex-clipboard-l3ljUV.png")


def largest_component(mask: np.ndarray) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if count <= 1:
        return mask.astype(bool)
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == index


def subject_foreground(image: np.ndarray) -> np.ndarray:
    """Remove a mostly uniform background and retain the largest subject."""
    border = np.concatenate(
        [image[0], image[-1], image[:, 0], image[:, -1]], axis=0
    ).astype(np.int16)
    background = np.median(border, axis=0)
    distance = np.linalg.norm(image.astype(np.int16) - background, axis=2)
    mask = (distance > 18).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return largest_component(mask)


def edge_background_color(image: np.ndarray) -> np.ndarray:
    """Return the solid color to extend into newly exposed canvas areas."""
    border = np.concatenate(
        [image[0], image[-1], image[:, 0], image[:, -1]], axis=0
    ).astype(np.float32)
    return np.median(border, axis=0).round().clip(0, 255).astype(np.uint8)


def subject_face_anchor(image: np.ndarray) -> tuple[float, float]:
    """Find the purple face component in this proof image.

    The color cue is only for this POC; a production node should expose a
    landmark or manual override for different art styles.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hue, saturation, value = cv2.split(hsv)
    mask = ((hue > 125) & (hue < 170) & (saturation > 50) & (value > 60)).astype(
        np.uint8
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    candidates: list[tuple[int, int]] = []
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        if 1000 <= area <= 15000 and y < image.shape[0] * 0.45 and 30 <= width <= 130:
            candidates.append((area, index))
    if not candidates:
        raise RuntimeError("Could not find the subject face component")
    # The head is the uppermost substantial colored component.  Choosing the
    # largest component would accidentally select the shoulder/torso, because
    # the body enters this cropped region in many OpenPose renderings.
    _, index = min(
        candidates,
        key=lambda item: (
            stats[item[1], cv2.CC_STAT_TOP],
            -item[0],
        ),
    )
    y0 = stats[index, cv2.CC_STAT_TOP]
    y1 = y0 + stats[index, cv2.CC_STAT_HEIGHT] * 0.55
    ys, xs = np.where(labels == index)
    keep = ys <= y1
    return float(xs[keep].mean()), float(ys[keep].mean())


def pose_foreground(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    mask = (gray > 20).astype(np.uint8)
    body = largest_component(mask)
    # Keep the small head cluster too; it is disconnected from the body in
    # this particular OpenPose rendering.
    return body | (gray > 20)


def pose_face_anchor(image: np.ndarray) -> tuple[float, float]:
    """Use the upper colored head cluster as the pose face anchor."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    mask = ((gray > 20) & (np.indices(gray.shape)[0] < gray.shape[0] * 0.23)).astype(
        np.uint8
    )
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    candidates = []
    for index in range(1, count):
        area = stats[index, cv2.CC_STAT_AREA]
        if area >= 40:
            candidates.append((area, index))
    if not candidates:
        raise RuntimeError("Could not find the pose head cluster")
    # The head is the uppermost substantial colored component.  The body can
    # enter this crop, so selecting the largest component is not reliable.
    _, index = min(
        candidates,
        key=lambda item: (
            stats[item[1], cv2.CC_STAT_TOP],
            -item[0],
        ),
    )
    return float(centroids[index, 0]), float(centroids[index, 1])


def bottom_anchor(mask: np.ndarray) -> tuple[float, float]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise RuntimeError("Could not find a foreground bottom anchor")
    bottom = ys.max()
    return float(np.median(xs[ys >= bottom - 3])), float(bottom)


def bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def crop_to_content(image: np.ndarray, mask: np.ndarray, padding_ratio: float = 0.02) -> np.ndarray:
    """Crop away large margins while retaining a small solid-background border."""
    x0, y0, x1, y1 = bbox(mask)
    content_width = x1 - x0 + 1
    content_height = y1 - y0 + 1
    padding = max(8, int(round(max(content_width, content_height) * padding_ratio)))
    x0 = max(0, x0 - padding)
    y0 = max(0, y0 - padding)
    x1 = min(image.shape[1] - 1, x1 + padding)
    y1 = min(image.shape[0] - 1, y1 + padding)
    return image[y0 : y1 + 1, x0 : x1 + 1]


def safe_common_crop(
    subject_mask: np.ndarray,
    pose_mask: np.ndarray,
    pose_padding_x: float = 0.15,
    pose_padding_y: float = 0.08,
) -> tuple[int, int, int, int]:
    """Find one shared crop that keeps the pose and aligned subject intact."""
    combined = subject_mask | pose_mask
    x0, y0, x1, y1 = bbox(combined)
    pose_x0, pose_y0, pose_x1, pose_y1 = bbox(pose_mask)
    pose_width = pose_x1 - pose_x0 + 1
    pose_height = pose_y1 - pose_y0 + 1
    padding_x = max(32, int(round(pose_width * pose_padding_x)))
    padding_y = max(48, int(round(pose_height * pose_padding_y)))
    return (
        max(0, x0 - padding_x),
        max(0, y0 - padding_y),
        min(combined.shape[1] - 1, x1 + padding_x),
        min(combined.shape[0] - 1, y1 + padding_y),
    )


def warp_rgb_and_mask(
    image: np.ndarray,
    mask: np.ndarray,
    scale: float,
    offset_x: float,
    offset_y: float,
    output_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    width, height = output_size
    matrix = np.array([[scale, 0, offset_x], [0, scale, offset_y]], dtype=np.float32)
    warped = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR)
    warped_mask = cv2.warpAffine(
        (mask.astype(np.uint8) * 255), matrix, (width, height), flags=cv2.INTER_LINEAR
    )
    return warped, warped_mask.astype(np.float32) / 255.0


def alpha_composite(background: np.ndarray, foreground: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    a = np.clip(alpha[..., None], 0.0, 1.0)
    return (background.astype(np.float32) * (1.0 - a) + foreground.astype(np.float32) * a).clip(
        0, 255
    ).astype(np.uint8)


def add_marker(image: np.ndarray, point: tuple[float, float], color: tuple[int, int, int], label: str) -> None:
    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas)
    x, y = map(int, point)
    draw.ellipse((x - 10, y - 10, x + 10, y + 10), outline=color, width=5)
    draw.line((x - 16, y, x + 16, y), fill=color, width=3)
    draw.line((x, y - 16, x, y + 16), fill=color, width=3)
    draw.text((x + 16, y - 20), label, fill=color)
    image[:] = np.asarray(canvas)


def panel(image: np.ndarray, title: str, subtitle: str, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    canvas = Image.new("RGB", (width, height + 76), (28, 28, 32))
    canvas.paste(Image.fromarray(resized), (0, 76))
    draw = ImageDraw.Draw(canvas)
    draw.text((14, 12), title, fill=(245, 245, 245))
    draw.text((14, 40), subtitle, fill=(190, 190, 195))
    return np.asarray(canvas)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", type=Path, default=DEFAULT_SUBJECT)
    parser.add_argument("--pose", type=Path, default=DEFAULT_POSE)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("face_pose_match_comparison.png"),
    )
    args = parser.parse_args()

    subject = np.asarray(Image.open(args.subject).convert("RGB"))
    pose = np.asarray(Image.open(args.pose).convert("RGB"))
    if subject.shape[:2] != pose.shape[:2]:
        raise ValueError("The proof images must have the same canvas size")

    subject_mask = subject_foreground(subject)
    background_color = edge_background_color(subject)
    pose_mask = pose_foreground(pose)

    subject_cropped = crop_to_content(subject, subject_mask)
    pose_cropped = crop_to_content(pose, pose_mask)
    subject_cropped_path = args.output.with_name("subject_cropped.png")
    pose_cropped_path = args.output.with_name("pose_cropped.png")
    Image.fromarray(subject_cropped).save(subject_cropped_path)
    Image.fromarray(pose_cropped).save(pose_cropped_path)

    crop_preview = np.concatenate(
        [
            panel(subject_cropped, "Cropped subject", "content bbox + small margin", (344, 752)),
            panel(pose_cropped, "Cropped pose", "skeleton bbox + small margin", (344, 752)),
        ],
        axis=1,
    )
    Image.fromarray(crop_preview).save(args.output.with_name("cropped_inputs_comparison.png"))

    subject_face = subject_face_anchor(subject)
    pose_face = pose_face_anchor(pose)
    subject_bottom = bottom_anchor(subject_mask)
    pose_bottom = bottom_anchor(pose_mask)

    # This is the important transform: match face-to-bottom span, then
    # translate so the face anchors coincide.
    scale = (pose_bottom[1] - pose_face[1]) / (subject_bottom[1] - subject_face[1])
    offset_x = pose_face[0] - scale * subject_face[0]
    offset_y = pose_face[1] - scale * subject_face[1]
    aligned, aligned_alpha = warp_rgb_and_mask(
        subject, subject_mask, scale, offset_x, offset_y, (pose.shape[1], pose.shape[0])
    )

    # Naive reference: fit the complete visible subject bbox to the complete
    # pose foreground bbox. This is what makes the oversized hat shrink her.
    sx0, sy0, sx1, sy1 = bbox(subject_mask)
    px0, py0, px1, py1 = bbox(pose_mask)
    naive_scale = min((px1 - px0) / (sx1 - sx0), (py1 - py0) / (sy1 - sy0))
    naive_offset_x = (px0 + px1) / 2 - naive_scale * (sx0 + sx1) / 2
    naive_offset_y = py0 - naive_scale * sy0
    naive, naive_alpha = warp_rgb_and_mask(
        subject, subject_mask, naive_scale, naive_offset_x, naive_offset_y, (pose.shape[1], pose.shape[0])
    )

    # Make a transparent aligned cutout as a useful artifact for inspection.
    aligned_background = np.broadcast_to(
        background_color, aligned.shape
    ).copy()
    aligned_on_background = alpha_composite(
        aligned_background, aligned, aligned_alpha
    )
    Image.fromarray(aligned_on_background, mode="RGB").save(
        args.output.with_name("aligned_subject.png")
    )

    # Shared generation crop: use the pose as the framing reference, but
    # include the aligned subject too so the oversized hat and full legs stay
    # inside the same frame.
    common_x0, common_y0, common_x1, common_y1 = safe_common_crop(
        aligned_alpha > 0.05, pose_mask
    )
    generation_subject = aligned_on_background[
        common_y0 : common_y1 + 1, common_x0 : common_x1 + 1
    ]
    generation_pose = pose[common_y0 : common_y1 + 1, common_x0 : common_x1 + 1]
    generation_subject_path = args.output.with_name("generation_subject.png")
    generation_pose_path = args.output.with_name("generation_pose.png")
    Image.fromarray(generation_subject).save(generation_subject_path)
    Image.fromarray(generation_pose).save(generation_pose_path)
    generation_preview = np.concatenate(
        [
            panel(generation_subject, "Generation subject", "shared safe crop", (344, 752)),
            panel(generation_pose, "Generation pose", "same crop window", (344, 752)),
        ],
        axis=1,
    )
    Image.fromarray(generation_preview).save(
        args.output.with_name("generation_inputs_comparison.png")
    )

    subject_marked = subject.copy()
    add_marker(subject_marked, subject_face, (255, 70, 70), "face")
    pose_marked = pose.copy()
    add_marker(pose_marked, pose_face, (70, 255, 120), "face")
    add_marker(pose_marked, pose_bottom, (70, 255, 120), "feet")

    naive_overlay = alpha_composite(pose, naive, naive_alpha * 0.55)
    add_marker(naive_overlay, pose_face, (70, 255, 120), "target face")

    matched_overlay = alpha_composite(pose, aligned, aligned_alpha * 0.55)
    add_marker(matched_overlay, pose_face, (70, 255, 120), "target face")
    add_marker(matched_overlay, (pose_bottom[0], pose_bottom[1]), (255, 220, 60), "feet")

    panel_size = (344, 752)
    panels = [
        panel(subject_marked, "1  Subject", "face anchor detected under hat", panel_size),
        panel(pose_marked, "2  OpenPose frame", "head and feet anchors", panel_size),
        panel(
            naive_overlay,
            "3  Naive whole-bbox fit",
            f"scale {naive_scale:.2f}x  (hat shrinks the person)",
            panel_size,
        ),
        panel(
            matched_overlay,
            "4  Face + feet match",
            f"scale {scale:.2f}x  face and feet aligned",
            panel_size,
        ),
    ]
    top = np.concatenate(panels[:2], axis=1)
    bottom = np.concatenate(panels[2:], axis=1)
    comparison = np.concatenate([top, bottom], axis=0)
    Image.fromarray(comparison).save(args.output)
    print(f"subject face:  ({subject_face[0]:.1f}, {subject_face[1]:.1f})")
    print(f"pose face:     ({pose_face[0]:.1f}, {pose_face[1]:.1f})")
    print(f"subject feet:  ({subject_bottom[0]:.1f}, {subject_bottom[1]:.1f})")
    print(f"pose feet:     ({pose_bottom[0]:.1f}, {pose_bottom[1]:.1f})")
    print(f"face/feet scale: {scale:.4f}")
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
