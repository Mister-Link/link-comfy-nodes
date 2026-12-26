"""Rough masks of the subject. CorridorKey needs one next to each frame to know what to keep."""
from __future__ import annotations

from functools import cache

import cv2
import numpy as np

from ...utils.images import corner_pixels

# For each screen color: its RGB channel, and its range of hue, saturation and value in OpenCV
SCREENS = {
    "Green": (1, (35, 40, 40), (85, 255, 255)),
    "Blue": (2, (100, 40, 40), (130, 255, 255)),
}
MASK_MODES = ("Hybrid (auto)", "AI (BiRefNet)", "Fast (classical)")


def _color_mask(pixels: np.ndarray, screen_color: str) -> np.ndarray | None:
    """Mask everything without the screen's color, or None if the corners don't show a screen."""
    channel, low, high = SCREENS[screen_color]
    corner = np.median(corner_pixels(pixels), axis=0) / 255
    if corner[channel] <= np.delete(corner, channel).max() + 0.05:
        return None
    screen = cv2.inRange(cv2.cvtColor(pixels, cv2.COLOR_RGB2HSV), low, high)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    subject = cv2.morphologyEx(cv2.bitwise_not(screen), cv2.MORPH_CLOSE, kernel)
    return cv2.GaussianBlur(subject, (5, 5), 0).astype(np.float32) / 255


def _is_clear(mask: np.ndarray) -> bool:
    """Whether most of the mask is plainly subject or screen, not something in between."""
    return np.minimum(mask, 1 - mask).mean() <= 0.15


@cache
def _birefnet():
    import onnxruntime
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        "onnx-community/BiRefNet_lite-ONNX",
        "onnx/model.onnx",
        revision="de15b22ba131738a16dff04aab8bdf8dc32e3ac1",
    )
    available = onnxruntime.get_available_providers()
    wanted = ("CUDAExecutionProvider", "CPUExecutionProvider")
    return onnxruntime.InferenceSession(path, providers=[p for p in wanted if p in available])


def _ai_mask(pixels: np.ndarray) -> np.ndarray:
    """Mask what BiRefNet considers the subject."""
    session = _birefnet()
    height, width = pixels.shape[:2]
    model_input = session.get_inputs()[0]
    image = cv2.resize(pixels, model_input.shape[:1:-1]).astype(np.float32) / 255
    image = (image - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
    logits = session.run(None, {model_input.name: image.transpose(2, 0, 1)[None]})[-1][0, 0]
    probability = 1 / (1 + np.exp(-logits))
    return (cv2.resize(probability, (width, height)) > 0.04).astype(np.float32)


def subject_mask(frame: np.ndarray, screen_color: str, mode: str) -> np.ndarray:
    """Return a (height, width) mask of the subject in an RGB frame, both from 0 to 1."""
    pixels = (frame.clip(0, 1) * 255).astype(np.uint8)
    if mode == "AI (BiRefNet)":
        return _ai_mask(pixels)
    mask = _color_mask(pixels, screen_color)
    if mode == "Fast (classical)":
        if mask is None:
            raise RuntimeError(
                f"The corners of a frame are not {screen_color.lower()}, so 'Fast (classical)' "
                "can't find the screen. Try 'Hybrid (auto)' or 'AI (BiRefNet)'."
            )
        return mask
    return mask if mask is not None and _is_clear(mask) else _ai_mask(pixels)
