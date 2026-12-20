from __future__ import annotations

import cv2
import numpy as np
import torch
from nodes import MAX_RESOLUTION


class AlignSubjectPoseNode:
    """Align each subject's face and feet to the original pose canvas.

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

    @classmethod
    def _subject_face_anchor(cls, image: np.ndarray, box) -> tuple[float, float]:
        hsv = cv2.cvtColor((image * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        hue, saturation, value = cv2.split(hsv)
        # Purple/lilac skin is a useful cue for the illustrated subject used
        # by this workflow. The fallback keeps the node usable for other art.
        purple = ((hue > 125) & (hue < 170) & (saturation > 50) & (value > 60)).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(purple, 8)
        x0, y0, x1, y1 = box
        body_height = y1 - y0 + 1
        candidates = []
        for index in range(1, count):
            x, y, width, height, area = stats[index]
            if (
                y0 <= y < y0 + 0.45 * body_height
                and 0.017 * body_height <= width <= 0.08 * body_height
                and 0.0003 * body_height**2 <= area <= 0.006 * body_height**2
            ):
                candidates.append((area, index))
        if candidates:
            _, index = min(candidates, key=lambda item: (stats[item[1], cv2.CC_STAT_TOP], -item[0]))
            y0 = stats[index, cv2.CC_STAT_TOP]
            y1 = y0 + stats[index, cv2.CC_STAT_HEIGHT] * 0.55
            ys, xs = np.where(labels == index)
            keep = ys <= y1
            return float(xs[keep].mean()), float(ys[keep].mean())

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
    def _edge_color(image: np.ndarray) -> np.ndarray:
        border = np.concatenate(
            [image[0], image[-1], image[:, 0], image[:, -1]], axis=0
        )
        return np.median(border, axis=0).astype(np.float32)

    @classmethod
    def _subject_anchors(cls, subject: np.ndarray):
        """Face coordinates, visible box, and foreground mask of the subject."""
        mask = cls._foreground_mask(subject)
        box = cls._bbox(mask)
        face_x, face_y = cls._subject_face_anchor(subject, box)
        return face_x, face_y, box, mask

    @classmethod
    def _silhouette_anchors(cls, mask: np.ndarray, box):
        """Head position from the outline alone, for comparing two characters.

        Skin-color detection can land on the face in one image and on a raised fist in
        the other, which wrecks the scale. The same measurement on both cannot disagree
        that way. The head is centered under the top of the outline, whichever way the
        character faces and however far the limbs reach.
        """
        _, y0, _, y1 = box
        height = y1 - y0 + 1
        _, xs = np.where(mask[y0 : y0 + max(1, round(height * 0.18))])
        return float(xs.mean()), y0 + (y1 - y0) * 0.18, box

    @classmethod
    def _pose_anchors(cls, pose: np.ndarray):
        """Head coordinates and visible box of the skeleton or character."""
        if not cls._is_skeleton(pose):
            mask = cls._foreground_mask(pose)
            return cls._silhouette_anchors(mask, cls._bbox(mask))
        face_x, face_y = cls._pose_face_anchor(pose)
        return face_x, face_y, cls._bbox(cls._pose_mask(pose))

    @staticmethod
    def _transform(subject_anchors, pose_anchors) -> tuple[float, float, float]:
        """Match the face-to-bottom span, independent of hat or limb width."""
        s_face_x, s_face_y, (_, _, _, subject_bottom) = subject_anchors[:3]
        p_face_x, p_face_y, (_, _, _, pose_bottom) = pose_anchors
        if subject_bottom <= s_face_y or pose_bottom <= p_face_y:
            raise ValueError("Align Subject & Pose needs visible body content below each face")
        scale = (pose_bottom - p_face_y) / (subject_bottom - s_face_y)
        return scale, p_face_x - scale * s_face_x, p_face_y - scale * s_face_y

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
        boxes = [np.asarray(p[2]).reshape(2, 2) + [[-0.5], [0.5]]
                 for p in pose_anchors if p is not None]
        for i, (scale, dx, dy) in transforms.items():
            box = np.asarray(subject_anchors[i][2]).reshape(2, 2) + [[-0.5], [0.5]]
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

        pose_anchors = [
            self._pose_anchors(pose) if self._pose_mask(pose).any() else None for pose in poses
        ]
        if all(a is None for a in pose_anchors):
            raise ValueError("Align Subject & Pose: every pose frame is blank (no skeleton or character found)")
        subject_anchors = [self._subject_anchors(subject) for subject in subjects]
        pairs = [(i % len(subjects), i % len(poses)) for i in range(batch_size)]

        # A character pose is compared outline to outline, a skeleton face to face.
        skeleton = [self._is_skeleton(pose) for pose in poses]
        silhouettes = [self._silhouette_anchors(a[3], a[2]) for a in subject_anchors]

        def match(s, p):
            return self._transform((subject_anchors if skeleton[p] else silhouettes)[s], pose_anchors[p])

        transforms = {}
        for s_index in sorted({s for s, _ in pairs}):
            candidates = [
                match(s_index, p)
                for s, p in pairs if s == s_index and pose_anchors[p] is not None
            ] or [  # this subject only meets blank frames: use every skeleton frame
                match(s_index, p) for p, a in enumerate(pose_anchors) if a is not None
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
