"""The Text to Motion node: generate a motion, preview it, and save it as FBX.

Loading this module must not download or start anything. Whatever a model needs is set up
by the first run that selects it.
"""
from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from aiohttp import web
from server import PromptServer

from . import hybrid_mamomask, kimodo
from .motion import MODELS_DIR, Motion

# Models and the name of the animation in their FBX files. NLF Studio recognizes Kimodo and
# CAR-T2M files by it, so don't change those. It knows HybridMaMoMask files by their metadata.
FBX_STACK_NAMES = {
    "Kimodo": "Kimodo_Motion",
    "HybridMaMoMask": "MotionStreamer",
    "CAR-T2M": "CAR-T2M_Motion",
    "MotionStreamer": "MotionStreamer",
}
FBX_EXPORTER = Path(__file__).with_name("fbx_export.py")

# The rigged character that motions are exported on, except those of HybridMaMoMask
TEMPLATE_REPO = "tencent/HY-Motion-1.0"
TEMPLATE_REVISION = "620dd559f8d964aac2f82f1204fe6a35ad8ad14d"
TEMPLATE_FILE = "assets/wooden_models/boy_Rigging_smplx_tex.fbx"
TEMPLATE_DIR = MODELS_DIR / "text_to_motion"

RESULT_LIFETIME = 60 * 60  # seconds during which a result can be saved as FBX


@dataclass
class _Result:
    created: float
    model_type: str
    motion: Motion
    filename_prefix: str

    @property
    def is_expired(self) -> bool:
        return time.time() - self.created > RESULT_LIFETIME


_results: dict[str, _Result] = {}


def _remember(result: _Result) -> str:
    """Keep a result for the Save FBX button and return the token to ask for it."""
    for token in [token for token, old in _results.items() if old.is_expired]:
        del _results[token]
    token = uuid.uuid4().hex
    _results[token] = result
    return token


def _ensure_template() -> Path:
    path = TEMPLATE_DIR / TEMPLATE_FILE
    if not path.exists():
        from huggingface_hub import hf_hub_download

        print(f"[Text to Motion] Downloading the FBX template from {TEMPLATE_REPO}", flush=True)
        hf_hub_download(
            TEMPLATE_REPO, TEMPLATE_FILE, revision=TEMPLATE_REVISION, local_dir=TEMPLATE_DIR
        )
    return path


def _export_fbx(result: _Result) -> bytes:
    motion = result.motion
    arrays = {"fps": motion.fps, "positions": motion.positions, "parents": motion.parents}
    template = []
    if motion.rotations is not None:
        arrays["rotations"] = motion.rotations
        arrays["root_positions"] = motion.root_positions
        template = [str(_ensure_template())]

    with tempfile.TemporaryDirectory(prefix="t2m_fbx_") as folder:
        motion_path, fbx_path = Path(folder) / "motion.npz", Path(folder) / "motion.fbx"
        np.savez(motion_path, **arrays)
        stack_name = FBX_STACK_NAMES[result.model_type]
        command = [sys.executable, str(FBX_EXPORTER), str(motion_path), str(fbx_path), stack_name]
        if subprocess.run(command + template, timeout=180).returncode != 0:
            raise RuntimeError("FBX export failed (see the ComfyUI log)")
        return fbx_path.read_bytes()


def _fbx_filename(prefix: str, tz_offset: float | None) -> str:
    """Return a name like motion-dec-22-2026-21-15-32.fbx.

    tz_offset is the browser's Date.getTimezoneOffset(), so that the name has the user's
    local time even if the server runs on UTC.
    """
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", prefix).strip("_")[:48] or "motion"
    local = time.localtime() if tz_offset is None else time.gmtime(time.time() - tz_offset * 60)
    return f"{stem}-{time.strftime('%b-%d-%Y-%H-%M-%S', local).lower()}.fbx"


@PromptServer.instance.routes.post("/text_to_motion/export_fbx")
async def export_fbx(request: web.Request) -> web.Response:
    body = await request.json()
    token, tz_offset = body.get("token"), body.get("tz_offset")
    if not token:
        return web.json_response({"error": "Missing Text to Motion export token."}, status=400)
    result = _results.get(token)
    if result is None or result.is_expired:
        message = "This Text to Motion result has expired. Run the node again."
        return web.json_response({"error": message}, status=404)
    if not isinstance(tz_offset, (int, float)) or abs(tz_offset) > 24 * 60:
        tz_offset = None
    try:
        data = await asyncio.to_thread(_export_fbx, result)
    except Exception as error:
        traceback.print_exc()
        return web.json_response({"error": str(error)}, status=500)
    filename = _fbx_filename(result.filename_prefix, tz_offset)
    return web.Response(
        body=data,
        content_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _preview(motion: Motion) -> str:
    frames, joints, _ = motion.positions.shape
    return json.dumps(
        {
            "xyz": motion.positions.reshape(-1).tolist(),
            "num_frames": frames,
            "num_joints": joints,
            "fps": float(motion.fps),
            "text": motion.text,
            "bones": [(p, joint) for joint, p in enumerate(motion.parents) if p >= 0],
        }
    )


class TextToMotionT2M:
    """Generate a motion from text with one of four models, preview it and save it as FBX."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_type": (list(FBX_STACK_NAMES), {"default": "Kimodo"}),
                "text": ("STRING", {"multiline": True, "default": "A person walks forward."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0x7FFFFFFF}),
                "filename_prefix": ("STRING", {"default": "motion"}),
            },
            "optional": {
                # Kimodo and MotionStreamer
                "duration": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 10.0, "step": 0.5}),
                "path_shape": (kimodo.PATH_SHAPES, {"default": "none",
                                "tooltip": "Optional root path on the ground. none = model decides."}),
                "path_length": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "text_guidance": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 6.0, "step": 0.1}),

                # HybridMaMoMask. MotionStreamer has cond_scale and temperature too.
                "duration_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 9.8, "step": 0.2,
                                                   "tooltip": "0 uses HybridMaMoMask's length estimator."}),
                "timesteps": ("INT", {"default": 18, "min": 1, "max": 64}),
                "cond_scale": ("FLOAT", {"default": 4.0, "min": 0.1, "max": 20.0, "step": 0.1}),
                "res_cond_scale": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 20.0, "step": 0.1}),
                "temperature": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05}),
                "topk_filter_thres": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01}),
                "gsample": ("BOOLEAN", {"default": False}),

                # CAR-T2M
                "car_path_shape": (["static", "straight", "left", "right", "s_curve", "zigzag"],
                                    {"default": "straight"}),
                "car_path_length": ("FLOAT", {"default": 6.0, "min": 1.0, "max": 12.0, "step": 0.5}),
                "path_amplitude": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 4.0, "step": 0.25}),

                # MotionStreamer
                "negative_text": ("STRING", {"default": "",
                                   "tooltip": "What the motion should not look like. Optional."}),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "generate"
    CATEGORY = "Motion/T2M"
    OUTPUT_NODE = True

    def generate(
        self,
        model_type,
        text,
        seed,
        filename_prefix,
        duration=5.0,
        path_shape="none",
        path_length=3.0,
        text_guidance=3.0,
        duration_seconds=0.0,
        timesteps=18,
        cond_scale=4.0,
        res_cond_scale=5.0,
        temperature=1.0,
        topk_filter_thres=0.9,
        gsample=False,
        car_path_shape="straight",
        car_path_length=6.0,
        path_amplitude=1.5,
        negative_text="",
    ):
        if model_type == "Kimodo":
            _ensure_template()  # now, so that Save FBX doesn't have to wait for it
            motion = kimodo.generate_motion(
                text, seed, duration, path_shape, path_length, text_guidance
            )
        elif model_type == "HybridMaMoMask":
            motion = hybrid_mamomask.generate_motion(
                text,
                seed,
                duration_seconds,
                timesteps,
                cond_scale,
                res_cond_scale,
                temperature,
                topk_filter_thres,
                gsample,
            )
        elif model_type == "CAR-T2M":
            from . import car_t2m  # imports CLIP, so only when needed

            _ensure_template()
            motion = car_t2m.generate_motion(
                text, seed, car_path_shape, car_path_length, path_amplitude, temperature
            )
        elif model_type == "MotionStreamer":
            from . import motionstreamer  # imports transformers, so only when needed

            _ensure_template()
            motion = motionstreamer.generate_motion(
                text, negative_text, seed, duration, cond_scale, temperature
            )
        else:
            raise ValueError(f"Unknown Text to Motion model type: {model_type}")

        token = _remember(_Result(time.time(), model_type, motion, filename_prefix))
        return {"ui": {"motion_data": [_preview(motion)], "t2m_export_token": [token]}}
