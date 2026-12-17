from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from comfy import model_management
from comfy.utils import common_upscale
from nodes import MAX_RESOLUTION


MAX_EXTRA_INPUTS = 8  # subject_image .. subject_image_8, pose_image .. pose_image_8

FLUX_KONTEXT_RESOLUTIONS = [
    (672, 1568),
    (688, 1504),
    (720, 1456),
    (752, 1392),
    (800, 1328),
    (832, 1248),
    (880, 1184),
    (944, 1104),
    (1024, 1024),
    (1104, 944),
    (1184, 880),
    (1248, 832),
    (1328, 800),
    (1392, 752),
    (1456, 720),
    (1504, 688),
    (1568, 672),
]


class AlignSubjectPoseNode:
    """Align a subject to an OpenPose frame using face and feet anchors.

    Takes one or more subject images and one or more pose images (extra sockets
    appear in the UI as you connect them; batches count as several images). All
    subjects and all poses are flattened in socket order, then paired by index:
    output i = subject i aligned to pose i, with the shorter list repeating.
    Every output gets the same size, so the result is one batch.

    The subject is scaled from its face-to-feet span, so large accessories do
    not shrink the person. The aligned subject keeps its edge/background
    color when it is placed on the pose canvas.
    """

    CATEGORY = "image/transform"
    FUNCTION = "align_subject_pose"
    RETURN_TYPES = ("IMAGE", "IMAGE", "FLOAT", "INT", "INT")
    RETURN_NAMES = ("aligned_subject", "pose", "scale", "width", "height")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "subject_image": ("IMAGE",),
                "pose_image": ("IMAGE",),
                "width": (
                    "INT",
                    {"default": 688, "min": 1, "max": MAX_RESOLUTION, "step": 1},
                ),
                "height": (
                    "INT",
                    {"default": 1504, "min": 1, "max": MAX_RESOLUTION, "step": 1},
                ),
                "upscale_method": (
                    ["nearest-exact", "bilinear", "area", "bicubic", "lanczos"],
                    {"default": "bilinear"},
                ),
                "keep_proportion": (
                    ["pad_edge_pixel"],
                    {"default": "pad_edge_pixel"},
                ),
                "divisible_by": (
                    "INT",
                    {"default": 1, "min": 1, "max": 512, "step": 1},
                ),
                "device": (["cpu", "gpu"], {"default": "gpu"}),
                "format": (
                    ["none", "flux", "wan"],
                    {
                        "default": "none",
                        "tooltip": "Output size. none: width x height as given. flux: the Flux Kontext "
                                   "resolution nearest width/height's aspect. wan: Wan-compatible size "
                                   "(multiples of 16, same pixel count and aspect as width x height), "
                                   "as WanVideo Image Resize To Closest computes it.",
                    },
                ),
                "pad_factor": (
                    "FLOAT",
                    {
                        "default": 0.1,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Margin around the combined pose/subject content, the same number of "
                                   "pixels on every side and scaled to the content's size: "
                                   "pad_factor x half the square root of its area. 0 = tight crop, "
                                   "1 = maximum. The canvas grows if needed, so padding is never cut off.",
                    },
                ),
            },
            "optional": {
                **{f"subject_image_{i}": ("IMAGE",) for i in range(2, MAX_EXTRA_INPUTS + 1)},
                **{f"pose_image_{i}": ("IMAGE",) for i in range(2, MAX_EXTRA_INPUTS + 1)},
            },
        }

    @staticmethod
    def _gather(first: torch.Tensor, extra: dict, prefix: str) -> list[np.ndarray]:
        """Frames from `first` then `prefix_2..N`, each IMAGE batch split into frames."""
        tensors = [first] + [
            extra[f"{prefix}_{i}"] for i in range(2, MAX_EXTRA_INPUTS + 1)
            if extra.get(f"{prefix}_{i}") is not None
        ]
        frames = []
        for tensor in tensors:
            if tensor.ndim != 4:
                raise ValueError(f"{prefix}: expected an IMAGE tensor")
            frames.extend(tensor.detach().float().cpu().numpy())
        return frames

    @staticmethod
    def _foreground_mask(image: np.ndarray) -> np.ndarray:
        border = np.concatenate(
            [image[0], image[-1], image[:, 0], image[:, -1]], axis=0
        ).astype(np.float32)
        background = np.median(border, axis=0)
        distance = np.linalg.norm(image.astype(np.float32) - background, axis=2)
        mask = (distance > 18.0 / 255.0).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if count <= 1:
            return mask.astype(bool)
        component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return labels == component

    @staticmethod
    def _pose_mask(image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor((image * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        return gray > 20

    @staticmethod
    def _bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
        ys, xs = np.where(mask)
        if len(xs) == 0:
            raise ValueError("Could not find foreground content in the input image")
        return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

    @classmethod
    def _subject_face_anchor(cls, image: np.ndarray) -> tuple[float, float]:
        hsv = cv2.cvtColor((image * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        hue, saturation, value = cv2.split(hsv)
        # Purple/lilac skin is a useful cue for the illustrated subject used
        # by this workflow. The fallback keeps the node usable for other art.
        purple = ((hue > 125) & (hue < 170) & (saturation > 50) & (value > 60)).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(purple, 8)
        candidates = []
        for index in range(1, count):
            x, y, width, height, area = stats[index]
            if 1000 <= area <= 15000 and y < image.shape[0] * 0.45 and 30 <= width <= 130:
                candidates.append((area, index))
        if candidates:
            _, index = max(candidates)
            y0 = stats[index, cv2.CC_STAT_TOP]
            y1 = y0 + stats[index, cv2.CC_STAT_HEIGHT] * 0.55
            ys, xs = np.where(labels == index)
            keep = ys <= y1
            return float(xs[keep].mean()), float(ys[keep].mean())

        mask = cls._foreground_mask(image)
        x0, y0, x1, y1 = cls._bbox(mask)
        return x0 + (x1 - x0) * 0.38, y0 + (y1 - y0) * 0.18

    @staticmethod
    def _pose_face_anchor(image: np.ndarray) -> tuple[float, float]:
        gray = cv2.cvtColor((image * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        rows = np.indices(gray.shape)[0]
        mask = ((gray > 20) & (rows < gray.shape[0] * 0.23)).astype(np.uint8)
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
        candidates = []
        for index in range(1, count):
            area = stats[index, cv2.CC_STAT_AREA]
            if area >= 20:
                candidates.append((area, index))
        if not candidates:
            ys, xs = np.where(gray > 20)
            return float(xs.mean()), float(ys.min())
        _, index = min(
            candidates,
            key=lambda item: (stats[item[1], cv2.CC_STAT_TOP], -item[0]),
        )
        return float(centroids[index, 0]), float(centroids[index, 1])

    @staticmethod
    def _bottom_y(mask: np.ndarray) -> float:
        ys, _ = np.where(mask)
        if len(ys) == 0:
            raise ValueError("Could not find a bottom anchor in the input image")
        return float(ys.max())

    @staticmethod
    def _edge_color(image: np.ndarray) -> np.ndarray:
        border = np.concatenate(
            [image[0], image[-1], image[:, 0], image[:, -1]], axis=0
        )
        return np.median(border, axis=0).astype(np.float32)

    @classmethod
    def _align_one(
        cls, subject: np.ndarray, pose: np.ndarray
    ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        subject_mask = cls._foreground_mask(subject)
        pose_mask = cls._pose_mask(pose)
        subject_face_x, subject_face_y = cls._subject_face_anchor(subject)
        pose_face_x, pose_face_y = cls._pose_face_anchor(pose)
        subject_bottom = cls._bottom_y(subject_mask)
        pose_bottom = cls._bottom_y(pose_mask)

        subject_span = subject_bottom - subject_face_y
        pose_span = pose_bottom - pose_face_y
        if subject_span <= 1 or pose_span <= 1:
            raise ValueError("Could not calculate a valid face-to-feet span")
        scale = pose_span / subject_span
        offset_x = pose_face_x - scale * subject_face_x
        offset_y = pose_face_y - scale * subject_face_y

        height, width = pose.shape[:2]
        matrix = np.array(
            [[scale, 0.0, offset_x], [0.0, scale, offset_y]], dtype=np.float32
        )
        edge_color = cls._edge_color(subject)
        warped = cv2.warpAffine(
            subject,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=tuple(float(x) for x in edge_color),
        )
        warped_mask = cv2.warpAffine(
            subject_mask.astype(np.float32),
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        background = np.broadcast_to(edge_color, warped.shape).copy()
        alpha = np.clip(warped_mask[..., None], 0.0, 1.0)
        aligned = background * (1.0 - alpha) + warped * alpha
        return (
            aligned.clip(0.0, 1.0).astype(np.float32),
            float(scale),
            warped_mask > 0.05,
            edge_color,
        )

    @classmethod
    def _apply_pad_factor(
        cls,
        aligned: np.ndarray,
        pose: np.ndarray,
        subject_mask: np.ndarray,
        pad_factor: float,
        subject_fill: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Crop to the subject+pose content plus a uniform margin.

        margin = pad_factor * 0.5 * sqrt(content_width * content_height): the
        same pixel count on every side, proportional to the content's size.
        The crop may extend past the canvas; that area is filled with each
        image's background color instead of being clipped away.
        """
        pose_mask = cls._pose_mask(pose)
        x0, y0, x1, y1 = cls._bbox(subject_mask | pose_mask)
        content_width = x1 - x0 + 1
        content_height = y1 - y0 + 1
        margin = int(round(float(pad_factor) * 0.5 * np.sqrt(content_width * content_height)))
        x0, y0, x1, y1 = x0 - margin, y0 - margin, x1 + margin, y1 + margin
        pose_fill = cls._edge_color(pose)
        return (
            cls._crop_with_fill(aligned, x0, y0, x1, y1, subject_fill),
            cls._crop_with_fill(pose, x0, y0, x1, y1, pose_fill),
        )

    @staticmethod
    def _crop_with_fill(
        image: np.ndarray, x0: int, y0: int, x1: int, y1: int, fill: np.ndarray
    ) -> np.ndarray:
        """image[y0:y1+1, x0:x1+1], where out-of-bounds pixels are `fill`."""
        height, width = image.shape[:2]
        out = np.empty((y1 - y0 + 1, x1 - x0 + 1, image.shape[2]), dtype=image.dtype)
        out[:] = fill
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(width - 1, x1), min(height - 1, y1)
        if sx1 >= sx0 and sy1 >= sy0:
            out[sy0 - y0 : sy1 - y0 + 1, sx0 - x0 : sx1 - x0 + 1] = image[sy0 : sy1 + 1, sx0 : sx1 + 1]
        return out

    @staticmethod
    def _snap_dimensions(width: int, height: int, divisible_by: int) -> tuple[int, int]:
        if divisible_by <= 1:
            return width, height
        width = max(divisible_by, width - width % divisible_by)
        height = max(divisible_by, height - height % divisible_by)
        return width, height

    @staticmethod
    def _wan_dimensions(width: int, height: int) -> tuple[int, int]:
        """WanVideoImageResizeToClosest's size rule (VAE stride 8 x patch 2 = 16 px),
        with the aspect ratio taken from width/height."""
        max_area = width * height
        aspect_ratio = height / width
        lat_h = round(np.sqrt(max_area * aspect_ratio) // 8 // 2 * 2)
        lat_w = round(np.sqrt(max_area / aspect_ratio) // 8 // 2 * 2)
        return int(lat_w * 8), int(lat_h * 8)

    @staticmethod
    def _flux_dimensions(width: int, height: int) -> tuple[int, int]:
        aspect_ratio = width / height
        return min(
            FLUX_KONTEXT_RESOLUTIONS,
            key=lambda item: abs(aspect_ratio - item[0] / item[1]),
        )

    @staticmethod
    def _resize_pad_edge_pixel(
        image: np.ndarray,
        width: int,
        height: int,
        upscale_method: str,
        device_name: str,
    ) -> np.ndarray:
        source_height, source_width = image.shape[:2]
        ratio = min(width / source_width, height / source_height)
        resized_width = max(1, round(source_width * ratio))
        resized_height = max(1, round(source_height * ratio))

        if device_name == "gpu":
            device = model_management.get_torch_device()
        else:
            device = torch.device("cpu")
        if upscale_method == "lanczos" and device.type != "cpu":
            device = torch.device("cpu")

        tensor = torch.from_numpy(image).to(device=device, dtype=torch.float32)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        resized = common_upscale(
            tensor, resized_width, resized_height, upscale_method, crop="disabled"
        )
        pad_left = (width - resized_width) // 2
        pad_right = width - resized_width - pad_left
        pad_top = (height - resized_height) // 2
        pad_bottom = height - resized_height - pad_top
        resized = F.pad(
            resized,
            (pad_left, pad_right, pad_top, pad_bottom),
            mode="replicate",
        )
        return resized.squeeze(0).permute(1, 2, 0).detach().cpu().numpy().clip(0.0, 1.0)

    def align_subject_pose(
        self,
        subject_image: torch.Tensor,
        pose_image: torch.Tensor,
        width: int,
        height: int,
        upscale_method: str,
        keep_proportion: str,
        divisible_by: int,
        device: str,
        format: str,
        pad_factor: float,
        **extra_images,
    ):
        if keep_proportion != "pad_edge_pixel":
            raise ValueError("Align Subject & Pose currently requires pad_edge_pixel")

        width, height = self._snap_dimensions(int(width), int(height), int(divisible_by))

        subjects = self._gather(subject_image, extra_images, "subject_image")
        poses = self._gather(pose_image, extra_images, "pose_image")
        batch_size = max(len(subjects), len(poses))

        # 1. align each subject onto its pose, 2. crop to content + margin,
        # 3. pick the output size (width/height, or the nearest Flux/Wan size),
        # 4. resize into it. Nothing is cropped after the margin is added.
        padded = []
        scales = []
        for index in range(batch_size):
            subject = subjects[index % len(subjects)]
            pose = poses[index % len(poses)]
            aligned, scale, aligned_mask, fill = self._align_one(subject, pose)
            padded.append(
                self._apply_pad_factor(aligned, pose, aligned_mask, float(pad_factor), fill)
            )
            scales.append(scale)

        # Output size from width/height; the padded content is then fit into it
        # (edge-colored letterbox, never cropped).
        if format == "flux":
            width, height = self._flux_dimensions(width, height)
        elif format == "wan":
            width, height = self._wan_dimensions(width, height)

        aligned_outputs = [
            self._resize_pad_edge_pixel(a, width, height, upscale_method, device) for a, _ in padded
        ]
        pose_outputs = [
            self._resize_pad_edge_pixel(p, width, height, upscale_method, device) for _, p in padded
        ]

        aligned_tensor = torch.from_numpy(np.stack(aligned_outputs, axis=0)).float()
        pose_tensor = torch.from_numpy(np.stack(pose_outputs, axis=0)).float()
        return aligned_tensor, pose_tensor, float(np.mean(scales)), width, height
