"""Body measurements for characters (pose detector) and skeleton renders (limb colors)."""
from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

# RTMPose-l, Halpe 26 keypoints (Apache 2.0). Handles stylized characters well.
MODEL_NAME = "rtmpose-l-halpe26-384x288.onnx"
MODEL_SHA256 = "8c55b463b44072d68c890e495f670163ced979c4049ed2c599a7f0077670879c"
MODEL_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmpose-l_simcc-body7_pt-body7-halpe26_700e-384x288-734182ce_20230605.zip"
)
INPUT_W, INPUT_H = 288, 384
MIN_SCORE = 0.3

HEAD = (0, 1, 2, 3, 4)  # nose, eyes, ears
SHOULDERS, HIPS, KNEES, ANKLES = (5, 6), (11, 12), (13, 14), (15, 16)

# OpenCV hue of (torso, thigh, shin) on each side of the body.
SKELETON_PALETTES = (
    ((39, 60, 70), (120, 130, 140)),  # SCAIL / NLF cylinders
    ((60, 70, 80), (90, 100, 110)),  # OpenPose / DWPose sticks
)


@dataclass
class Body:
    """Bone lengths in pixels (torso, thigh, shin) and the centers of the head and torso."""

    bones: dict[str, float] = field(default_factory=dict)
    head: tuple[float, float] | None = None
    torso: tuple[float, float] | None = None


def scale_between(source: Body, target: Body) -> float | None:
    """How much to resize source so its body is as large as target's.

    Bones keep their length when the body crouches or jumps, unlike total height.
    Only bones found in both are compared; one bone alone is too little evidence.
    """
    shared = source.bones.keys() & target.bones.keys()
    if len(shared) < 2:
        return None
    return sum(target.bones[b] for b in shared) / sum(source.bones[b] for b in shared)


def _model_path() -> Path:
    import folder_paths

    return Path(folder_paths.models_dir) / "detection" / MODEL_NAME


def _download(path: Path) -> None:
    import requests

    log.info("[Align Subject & Pose] downloading %s (first use only)", MODEL_NAME)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        archive, model = Path(tmp) / "model.zip", Path(tmp) / MODEL_NAME
        with requests.get(MODEL_URL, stream=True, timeout=30) as response:
            response.raise_for_status()
            with open(archive, "wb") as out:
                for chunk in response.iter_content(1 << 20):
                    out.write(chunk)
        digest = hashlib.sha256()
        with zipfile.ZipFile(archive) as z:
            member = next(n for n in z.namelist() if n.endswith("end2end.onnx"))
            with z.open(member) as src, open(model, "wb") as out:
                while chunk := src.read(1 << 20):
                    digest.update(chunk)
                    out.write(chunk)
        if digest.hexdigest() != MODEL_SHA256:
            raise ValueError("downloaded pose model does not match its expected checksum")
        os.replace(model, path)


def load_detector():
    """Detector session, or None (with a warning) when it cannot be loaded."""
    try:
        import onnxruntime as ort

        path = _model_path()
        if not path.exists():
            _download(path)
        options = ort.SessionOptions()
        options.log_severity_level = 3
        # CPU keeps VRAM free for the models around this node.
        return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    except Exception as error:
        log.warning("[Align Subject & Pose] pose detector unavailable, using outlines instead: %s", error)
        return None


def detect(session, image: np.ndarray, box) -> tuple[np.ndarray, np.ndarray]:
    """26 (x, y) joints and their scores for the character inside box (inclusive x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    k = 1.25 * max((x1 - x0 + 1) / INPUT_W, (y1 - y0 + 1) / INPUT_H)
    matrix = np.float32([[1 / k, 0, INPUT_W / 2 - cx / k], [0, 1 / k, INPUT_H / 2 - cy / k]])
    crop = cv2.warpAffine(np.ascontiguousarray(image[..., :3], dtype=np.float32), matrix, (INPUT_W, INPUT_H)) * 255
    crop = (crop - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
    tensor = crop.transpose(2, 0, 1)[None].astype(np.float32)
    x, y = session.run(None, {session.get_inputs()[0].name: tensor})[:2]
    points = np.stack([x[0].argmax(1), y[0].argmax(1)], 1) / 2
    return (points - [INPUT_W / 2, INPUT_H / 2]) * k + [cx, cy], np.minimum(x[0].max(1), y[0].max(1))


def character_body(session, image: np.ndarray, box) -> Body:
    points, scores = detect(session, image, box)
    seen = scores >= MIN_SCORE
    bones: dict[str, float] = {}

    def add(name, a, b):
        bones[name] = max(bones.get(name, 0.0), float(np.linalg.norm(a - b)))

    # A limb pointing at the camera looks short, so the longer side is the better measure.
    for hip, knee, ankle in zip(HIPS, KNEES, ANKLES):
        if seen[list(SHOULDERS)].all() and seen[hip]:
            add("torso", points[list(SHOULDERS)].mean(0), points[hip])
        if seen[hip] and seen[knee]:
            add("thigh", points[hip], points[knee])
        if seen[knee] and seen[ankle]:
            add("shin", points[knee], points[ankle])
    def center(joints):
        found = [points[i] for i in joints if seen[i]]
        return np.mean(found, axis=0) if found else None

    head, shoulders, hips = center(HEAD), center(SHOULDERS), center(HIPS)
    torso = None if shoulders is None or hips is None else (shoulders + hips) / 2
    return Body(bones, _point(head), _point(torso))


def _point(xy) -> tuple[float, float] | None:
    return None if xy is None else (float(xy[0]), float(xy[1]))


def _bone(hsv, body_mask, hue):
    """End points of the limb drawn in this hue, upper end first."""
    hues = hsv[..., 0].astype(np.int16)
    mask = body_mask & (np.abs(hues - hue) <= 2) & (hsv[..., 1] > 110) & (hsv[..., 2] > 60)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if count < 2:
        return None
    # An arm can split a limb into large parts; specks of the same hue belong to the face.
    areas = stats[1:, cv2.CC_STAT_AREA]
    ys, xs = np.where(np.isin(labels, 1 + np.flatnonzero(areas >= 0.15 * areas.max())))
    if len(xs) < 30:
        return None
    points = np.stack([xs, ys], 1).astype(np.float64)
    center = points.mean(0)
    axis = np.linalg.eigh(np.cov((points - center).T))[1][:, -1]
    low, high = np.percentile((points - center) @ axis, [0.5, 99.5])
    return center + low * axis, center + high * axis


def _chain(a, b):
    """Gap between the closest ends of two limbs, relative to their size."""
    gap = min(np.linalg.norm(p - q) for p in a for q in b)
    return gap / max(np.linalg.norm(a[0] - a[1]), np.linalg.norm(b[0] - b[1]), 1.0)


def skeleton_body(image: np.ndarray) -> Body:
    """Bone lengths and torso center of a skeleton render; empty when the limb colors are not recognized."""
    rgb = (image[..., :3] * 255).clip(0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((hsv[..., 2] > 20).astype(np.uint8), 8)
    if count < 2:
        return Body()
    body_mask = labels == 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())  # leaves out face and hands

    best: dict[str, float] = {}
    best_torso = None
    for palette in SKELETON_PALETTES:
        bones: dict[str, float] = {}
        torsos = []
        for side in palette:
            torso, thigh, shin = (_bone(hsv, body_mask, hue) for hue in side)
            # The palettes share hues, so only accept limbs that join up like a leg.
            if thigh is None or shin is None or _chain(thigh, shin) > 0.2:
                continue
            if torso is not None and _chain(torso, thigh) > 0.2:
                continue
            for name, ends in (("torso", torso), ("thigh", thigh), ("shin", shin)):
                if ends is not None:
                    bones[name] = max(bones.get(name, 0.0), float(np.linalg.norm(ends[0] - ends[1])))
            if torso is not None:
                torsos.append((torso[0] + torso[1]) / 2)
        if (len(bones), sum(bones.values())) > (len(best), sum(best.values())):
            best = bones
            best_torso = np.mean(torsos, axis=0) if torsos else None
    return Body(best, torso=_point(best_torso))
