from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from comfy import model_management
from comfy.utils import common_upscale
from nodes import MAX_RESOLUTION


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

    subject_imgs and pose_imgs are IMAGE batches (1 or more frames each), paired
    by index: output i = subject i aligned to pose i, the shorter batch
    repeating. Alignment and crop are a consensus over the batch (median
    transform per subject image, one shared crop box), blank pose frames
    ignored, so every frame lines up the same way. Outputs: one aligned image
    per subject image, one pose image per pose frame.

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
                "subject_imgs": ("IMAGE", {"tooltip": "Batch of subject images (1 or more)."}),
                "pose_imgs": ("IMAGE", {"tooltip": "Batch of pose images (1 or more), paired with subject_imgs by index."}),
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
            }
        }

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
        mask = AlignSubjectPoseNode._pose_mask(image).astype(np.uint8)
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if count == 1:
            raise ValueError("Could not find foreground content in the pose image")

        areas = stats[:, cv2.CC_STAT_AREA]
        body = 1 + int(np.argmax(areas[1:]))
        body_top = stats[body, cv2.CC_STAT_TOP]
        # Search above the body regardless of canvas padding. Measure small
        # components relative to the body so resized landmark specks do not win.
        minimum_area = max(4, areas[body] * 0.005)
        head_candidates = [
            index for index in range(1, count)
            if stats[index, cv2.CC_STAT_TOP] < body_top and areas[index] >= minimum_area
        ]
        if head_candidates:
            head = max(head_candidates, key=lambda index: areas[index])
            return float(centroids[head, 0]), float(centroids[head, 1])

        # Some renderers join the head to the skeleton. Use its top section.
        head_height = max(1, round(stats[body, cv2.CC_STAT_HEIGHT] * 0.04))
        ys, xs = np.where(labels[body_top : body_top + head_height] == body)
        return float(xs.mean()), float(body_top + ys.mean())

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
    def _subject_anchors(cls, subject: np.ndarray):
        """(face_x, face_y, bottom_y, mask) of the subject."""
        mask = cls._foreground_mask(subject)
        face_x, face_y = cls._subject_face_anchor(subject)
        return face_x, face_y, cls._bottom_y(mask), mask

    @classmethod
    def _pose_anchors(cls, pose: np.ndarray):
        """(face_x, face_y, bottom_y) of the skeleton."""
        face_x, face_y = cls._pose_face_anchor(pose)
        return face_x, face_y, cls._bottom_y(cls._pose_mask(pose))

    @staticmethod
    def _transform(subject_anchors, pose_anchors) -> tuple[float, float, float]:
        """(scale, offset_x, offset_y) mapping subject face/feet onto pose face/feet."""
        s_face_x, s_face_y, s_bottom, _ = subject_anchors
        p_face_x, p_face_y, p_bottom = pose_anchors
        subject_span = s_bottom - s_face_y
        pose_span = p_bottom - p_face_y
        if subject_span <= 1 or pose_span <= 1:
            raise ValueError("Could not calculate a valid face-to-feet span")
        scale = pose_span / subject_span
        return scale, p_face_x - scale * s_face_x, p_face_y - scale * s_face_y

    @staticmethod
    def _warp(subject, subject_mask, transform, width, height):
        """Subject placed on a width x height canvas of its edge color, plus its mask."""
        scale, offset_x, offset_y = transform
        matrix = np.array([[scale, 0.0, offset_x], [0.0, scale, offset_y]], dtype=np.float32)
        edge_color = AlignSubjectPoseNode._edge_color(subject)
        warped = cv2.warpAffine(
            subject, matrix, (width, height), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=tuple(float(x) for x in edge_color),
        )
        warped_mask = cv2.warpAffine(
            subject_mask.astype(np.float32), matrix, (width, height), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
        )
        alpha = np.clip(warped_mask[..., None], 0.0, 1.0)
        aligned = np.broadcast_to(edge_color, warped.shape) * (1.0 - alpha) + warped * alpha
        return aligned.clip(0.0, 1.0).astype(np.float32), warped_mask > 0.05, edge_color

    @staticmethod
    def _padded_box(subject_boxes, pose_boxes, pad_factor: float):
        """One crop box for the whole batch, plus a uniform margin.

        Always contains every subject in full. For the poses it's a consensus:
        each edge is the 10th/90th percentile of the per-frame skeleton edges,
        so a rare outlier frame doesn't shrink everything (with few frames this
        is close to their union). margin = pad_factor * 0.5 * sqrt(box area):
        the same pixel count on every side, scaled to the content size.
        """
        s = np.array(subject_boxes, dtype=np.float64)
        p = np.array(pose_boxes, dtype=np.float64)
        x0 = min(s[:, 0].min(), np.percentile(p[:, 0], 10))
        y0 = min(s[:, 1].min(), np.percentile(p[:, 1], 10))
        x1 = max(s[:, 2].max(), np.percentile(p[:, 2], 90))
        y1 = max(s[:, 3].max(), np.percentile(p[:, 3], 90))
        margin = float(pad_factor) * 0.5 * np.sqrt((x1 - x0 + 1) * (y1 - y0 + 1))
        return tuple(int(round(v)) for v in (x0 - margin, y0 - margin, x1 + margin, y1 + margin))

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
        subject_imgs: torch.Tensor,
        pose_imgs: torch.Tensor,
        width: int,
        height: int,
        upscale_method: str,
        keep_proportion: str,
        divisible_by: int,
        device: str,
        format: str,
        pad_factor: float,
    ):
        if keep_proportion != "pad_edge_pixel":
            raise ValueError("Align Subject & Pose currently requires pad_edge_pixel")

        width, height = self._snap_dimensions(int(width), int(height), int(divisible_by))

        subjects = list(subject_imgs.detach().float().cpu().numpy())
        poses = list(pose_imgs.detach().float().cpu().numpy())
        batch_size = max(len(subjects), len(poses))

        # 1. align each subject onto its pose, 2. crop to content + margin,
        # 3. pick the output size (width/height, or the nearest Flux/Wan size),
        # 4. resize into it. Nothing is cropped after the margin is added.
        # Consensus over the batch, ignoring blank pose frames (e.g. Shift Pose
        # Frames padding): each subject image gets ONE transform (median over the
        # frames it is paired with), and every frame uses ONE crop box, so the
        # output doesn't jitter frame to frame. Blank frames reuse both.
        pose_anchors = [
            self._pose_anchors(pose) if self._pose_mask(pose).any() else None for pose in poses
        ]
        if all(a is None for a in pose_anchors):
            raise ValueError("Align Subject & Pose: every pose frame is blank (no skeleton found)")
        subject_anchors = [self._subject_anchors(subject) for subject in subjects]
        pairs = [(i % len(subjects), i % len(poses)) for i in range(batch_size)]

        transforms = {}
        for s_index in sorted({s for s, _ in pairs}):
            candidates = [
                self._transform(subject_anchors[s_index], pose_anchors[p])
                for s, p in pairs if s == s_index and pose_anchors[p] is not None
            ] or [  # this subject only meets blank frames: use every skeleton frame
                self._transform(subject_anchors[s_index], a) for a in pose_anchors if a is not None
            ]
            transforms[s_index] = tuple(np.median(np.array(candidates), axis=0))

        # Work canvas = the pose frame grown to hold every transformed subject in
        # full (a hat sticking out above the skeleton frame must not be clipped).
        pose_h, pose_w = poses[0].shape[:2]
        ext_x0, ext_y0, ext_x1, ext_y1 = 0, 0, pose_w - 1, pose_h - 1
        for s_index, (scale, off_x, off_y) in transforms.items():
            sx0, sy0, sx1, sy1 = self._bbox(subject_anchors[s_index][3])
            ext_x0 = min(ext_x0, int(np.floor(scale * sx0 + off_x)) - 2)
            ext_y0 = min(ext_y0, int(np.floor(scale * sy0 + off_y)) - 2)
            ext_x1 = max(ext_x1, int(np.ceil(scale * (sx1 + 1) + off_x)) + 2)
            ext_y1 = max(ext_y1, int(np.ceil(scale * (sy1 + 1) + off_y)) + 2)
        canvas_w, canvas_h = ext_x1 - ext_x0 + 1, ext_y1 - ext_y0 + 1
        warped = {
            s: self._warp(
                subjects[s], subject_anchors[s][3],
                (transforms[s][0], transforms[s][1] - ext_x0, transforms[s][2] - ext_y0),
                canvas_w, canvas_h,
            )
            for s in transforms
        }
        poses = [
            self._crop_with_fill(pose, ext_x0, ext_y0, ext_x1, ext_y1, self._edge_color(pose))
            for pose in poses
        ]

        # Crop box: every subject in full, plus where most pose frames have content.
        subject_boxes = [self._bbox(warped[s][1]) for s in warped]
        pose_boxes = [
            self._bbox(self._pose_mask(pose))
            for pose, anchors in zip(poses, pose_anchors) if anchors is not None
        ]
        x0, y0, x1, y1 = self._padded_box(subject_boxes, pose_boxes, float(pad_factor))

        # One aligned output per subject image, one pose output per pose frame
        # (all cropped with the shared box).
        cropped_subjects = []
        for s_index in range(len(subjects)):
            aligned, _, fill = warped[s_index]
            cropped_subjects.append(self._crop_with_fill(aligned, x0, y0, x1, y1, fill))
        cropped_poses = [
            self._crop_with_fill(pose, x0, y0, x1, y1, self._edge_color(pose)) for pose in poses
        ]
        scales = [transforms[s][0] for s in range(len(subjects))]

        # Output size from width/height; the padded content is then fit into it
        # (edge-colored letterbox, never cropped).
        if format == "flux":
            width, height = self._flux_dimensions(width, height)
        elif format == "wan":
            width, height = self._wan_dimensions(width, height)

        aligned_outputs = [
            self._resize_pad_edge_pixel(a, width, height, upscale_method, device) for a in cropped_subjects
        ]
        pose_outputs = [
            self._resize_pad_edge_pixel(p, width, height, upscale_method, device) for p in cropped_poses
        ]

        aligned_tensor = torch.from_numpy(np.stack(aligned_outputs, axis=0)).float()
        pose_tensor = torch.from_numpy(np.stack(pose_outputs, axis=0)).float()
        return aligned_tensor, pose_tensor, float(np.mean(scales)), width, height
