from __future__ import annotations

import cv2
import numpy as np
import torch
from nodes import MAX_RESOLUTION

from .body_joints import Body, character_body, load_detector, scale_between, skeleton_body


class AlignSubjectPoseNode:
    """Match each subject's body size and head position to its pose.

    Size comes from bone lengths, so crouched and jumping poses keep the right scale.
    If the joints cannot be found, the outlines are compared instead.

    Return one image per subject. For a subject paired with several poses,
    use the median transform of its nonblank frames. Frame all visible subjects
    and skeletons together so the crop stays fixed throughout the batch.
    """

    CATEGORY = "image/transform"
    FUNCTION = "align_subject_pose"
    RETURN_TYPES = ("IMAGE", "IMAGE", "FLOAT", "INT", "INT")
    RETURN_NAMES = ("aligned_subject", "pose", "scale", "width", "height")

    @classmethod
    def INPUT_TYPES(cls):
        generation_size = "Generation size used for WAN. Other formats keep the original pose dimensions."
        return {
            "required": {
                "subject_imgs": ("IMAGE", {"tooltip": "Batch of subject images (1 or more)."}),
                "pose_imgs": ("IMAGE", {"tooltip": "Batch of pose images (1 or more), paired with subject_imgs by index."}),
                "width": (
                    "INT",
                    {"default": 688, "min": 1, "max": MAX_RESOLUTION, "step": 1, "tooltip": generation_size},
                ),
                "height": (
                    "INT",
                    {"default": 1504, "min": 1, "max": MAX_RESOLUTION, "step": 1, "tooltip": generation_size},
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
                    {"default": 1, "min": 1, "max": 512, "step": 1, "tooltip": "Retained for saved workflows. WAN uses its 16-pixel grid."},
                ),
                "device": (["cpu", "gpu"], {"default": "gpu", "tooltip": "Retained for saved workflows. Alignment uses OpenCV on CPU."}),
                "format": (
                    ["none", "flux", "wan"],
                    {
                        "default": "none",
                        "tooltip": generation_size,
                    },
                ),
                "pad_factor": (
                    "FLOAT",
                    {
                        "default": 0.1,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Total extra padding as a fraction of the shorter content dimension, split equally between opposite sides. The output aspect ratio can require more space on one axis.",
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

    @classmethod
    def _is_skeleton(cls, pose: np.ndarray) -> bool:
        """Skeleton renders have a near-black background; anything else is a character frame."""
        return float(cls._edge_color(pose)[:3] @ np.array([0.299, 0.587, 0.114])) <= 20 / 255

    @classmethod
    def _pose_mask(cls, image: np.ndarray) -> np.ndarray:
        if not cls._is_skeleton(image):
            return cls._foreground_mask(image)
        gray = cv2.cvtColor((image * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        return gray > 20

    @staticmethod
    def _bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
        ys, xs = np.where(mask)
        if len(xs) == 0:
            raise ValueError("Could not find foreground content in the input image")
        return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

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
    def _edge_color(image: np.ndarray) -> np.ndarray:
        border = np.concatenate(
            [image[0], image[-1], image[:, 0], image[:, -1]], axis=0
        )
        return np.median(border, axis=0).astype(np.float32)

    @staticmethod
    def _outline_head(mask: np.ndarray, box) -> tuple[float, float]:
        """Head position from the outline alone, whichever way the character faces."""
        _, y0, _, y1 = box
        _, xs = np.where(mask[y0 : y0 + max(1, round((y1 - y0 + 1) * 0.18))])
        return float(xs.mean()), y0 + (y1 - y0) * 0.18

    @classmethod
    def _character_anchors(cls, image: np.ndarray, detector):
        """Outline head, visible box, body joints and foreground mask of a character."""
        mask = cls._foreground_mask(image)
        box = cls._bbox(mask)
        body = character_body(detector, image, box) if detector else Body()
        return cls._outline_head(mask, box), box, body, mask

    @classmethod
    def _skeleton_anchors(cls, pose: np.ndarray):
        head = cls._pose_face_anchor(pose)
        body = skeleton_body(pose)
        body.head = head
        return head, cls._bbox(cls._pose_mask(pose)), body

    @staticmethod
    def _transform(subject_anchors, pose_anchors) -> tuple[float, float, float]:
        """Match bone lengths and head position; fall back to the head-to-bottom span."""
        s_head, s_box, s_body = subject_anchors[:3]
        p_head, p_box, p_body = pose_anchors[:3]
        scale = scale_between(s_body, p_body)
        if scale is None:
            if s_box[3] <= s_head[1] or p_box[3] <= p_head[1]:
                raise ValueError("Align Subject & Pose needs visible body content below each face")
            scale = (p_box[3] - p_head[1]) / (s_box[3] - s_head[1])
        if s_body.head and p_body.head:
            s_head, p_head = s_body.head, p_body.head
        return scale, p_head[0] - scale * s_head[0], p_head[1] - scale * s_head[1]

    @staticmethod
    def _wan_dimensions(width, height):
        # WanVideoImageResizeToClosest with the supplied generation aspect.
        # VAE stride 8 and patch size 2 give a 16-pixel output grid.
        area = width * height
        aspect = height / width
        w = int(np.sqrt(area / aspect) // 16) * 16
        h = int(np.sqrt(area * aspect) // 16) * 16
        return max(16, w), max(16, h)

    @staticmethod
    def _canvas_transform(width, height, pose_anchors, subject_anchors, transforms, pad_factor):
        # Convert inclusive pixel-center boxes to outer edges before fitting.
        boxes = [np.asarray(p[1]).reshape(2, 2) + [[-0.5], [0.5]]
                 for p in pose_anchors if p is not None]
        for i, (scale, dx, dy) in transforms.items():
            box = np.asarray(subject_anchors[i][1]).reshape(2, 2) + [[-0.5], [0.5]]
            boxes.append(box * scale + [dx, dy])

        lo = np.min([box[0] for box in boxes], axis=0)
        hi = np.max([box[1] for box in boxes], axis=0)
        span = hi - lo
        total_padding = pad_factor * min(span)
        fit = min(width / (span[0] + total_padding), height / (span[1] + total_padding))
        center = (lo + hi) / 2
        dx, dy = (np.array([width, height]) - 1) / 2 - fit * center
        return fit, dx, dy

    @staticmethod
    def _warp(subject, subject_mask, transform, width, height, interpolation):
        """Subject placed on a width x height canvas of its edge color."""
        scale, offset_x, offset_y = transform
        matrix = np.array([[scale, 0.0, offset_x], [0.0, scale, offset_y]], dtype=np.float32)
        edge_color = AlignSubjectPoseNode._edge_color(subject)
        warped = cv2.warpAffine(
            subject, matrix, (width, height), flags=interpolation,
            borderMode=cv2.BORDER_CONSTANT, borderValue=tuple(float(x) for x in edge_color),
        )
        warped_mask = cv2.warpAffine(
            subject_mask.astype(np.float32), matrix, (width, height), flags=interpolation,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
        )
        alpha = np.clip(warped_mask[..., None], 0.0, 1.0)
        aligned = np.broadcast_to(edge_color, warped.shape) * (1.0 - alpha) + warped * alpha
        return aligned.clip(0.0, 1.0).astype(np.float32)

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

        pose_h, pose_w = pose_imgs.shape[1:3]
        width, height = self._wan_dimensions(width, height) if format == "wan" else (pose_w, pose_h)

        subjects = list(subject_imgs.detach().float().cpu().numpy())
        poses = list(pose_imgs.detach().float().cpu().numpy())
        batch_size = max(len(subjects), len(poses))

        blank = [not self._pose_mask(pose).any() for pose in poses]
        if all(blank):
            raise ValueError("Align Subject & Pose: every pose frame is blank (no skeleton or character found)")
        detector = load_detector()
        pose_anchors = [
            None if empty
            else self._skeleton_anchors(pose) if self._is_skeleton(pose)
            else self._character_anchors(pose, detector)
            for pose, empty in zip(poses, blank)
        ]
        subject_anchors = [self._character_anchors(subject, detector) for subject in subjects]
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

        interpolation = {
            "nearest-exact": cv2.INTER_NEAREST,
            "bilinear": cv2.INTER_LINEAR,
            "bicubic": cv2.INTER_CUBIC,
            "area": cv2.INTER_AREA,
            "lanczos": cv2.INTER_LANCZOS4,
        }[upscale_method]
        fit, dx, dy = self._canvas_transform(
            width, height, pose_anchors, subject_anchors, transforms, pad_factor
        )
        aligned = []
        for i, subject in enumerate(subjects):
            scale, tx, ty = transforms[i]
            transform = (fit * scale, fit * tx + dx, fit * ty + dy)
            aligned.append(self._warp(subject, subject_anchors[i][3], transform, width, height, interpolation))

        if (width, height) == (pose_w, pose_h) and (fit, dx, dy) == (1, 0, 0):
            pose_output = pose_imgs
        else:
            matrix = np.array([[fit, 0, dx], [0, fit, dy]], dtype=np.float64)
            pose_output = torch.empty((len(poses), height, width, pose_imgs.shape[-1]), dtype=torch.float32)
            for i, pose in enumerate(poses):
                frame = cv2.warpAffine(
                    pose, matrix, (width, height), flags=interpolation,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=tuple(map(float, self._edge_color(pose))),
                )
                pose_output[i] = torch.from_numpy(frame.clip(0, 1))
        scale = fit * float(np.mean([transform[0] for transform in transforms.values()]))
        return torch.from_numpy(np.stack(aligned)), pose_output, scale, width, height
