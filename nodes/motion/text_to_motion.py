"""All-in-one Text to Motion node: generate, preview and export for every backend.

Importing this module must stay free of setup. Weights, the FBX template and the
Kimodo worker are fetched or started only by a run that selects a model needing them.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import hybrid_mamomask, kimodo_nodes
from .kimodo_nodes import _MODELS_DIR, _t2m_filename

try:
    from aiohttp import web
    from server import PromptServer
except ImportError:  # pragma: no cover - outside ComfyUI
    web = None
    PromptServer = None


MODEL_TYPES = ["Kimodo", "HybridMaMoMask", "CAR-T2M"]
# SOMA-30 joint order (Kimodo, CAR-T2M) -> SMPL-22 order of the FBX template.
SOMA30_FOR_SMPL22 = [
    0, 22, 26, 1, 23, 27, 2, 24, 28, 3, 25, 29,
    4, 10, 16, 6, 11, 17, 12, 18, 13, 19,
]
FBX_WORKER = Path(__file__).resolve().parent / "kimodo_fbx_worker.py"
# nlf_studio identifies a renamed FBX's source by these names; keep them stable.
FBX_STACK_NAMES = {"Kimodo": "Kimodo_Motion", "CAR-T2M": "CAR-T2M_Motion"}

# Rigged character that Kimodo and CAR-T2M motions are exported onto.
FBX_TEMPLATE_REPO = "tencent/HY-Motion-1.0"
FBX_TEMPLATE_REVISION = "620dd559f8d964aac2f82f1204fe6a35ad8ad14d"
FBX_TEMPLATE_FILE = "assets/wooden_models/boy_Rigging_smplx_tex.fbx"
FBX_TEMPLATE_DIR = _MODELS_DIR / "text_to_motion"

_T2M_EXPORTS = {}
_T2M_EXPORTS_LOCK = threading.Lock()
_T2M_EXPORT_TTL = 60 * 60


@dataclass
class TextToMotionData:
    backend: str
    motion: object


def _preview_json(motion) -> dict:
    return {
        "xyz": np.asarray(motion.xyz, dtype=np.float32).reshape(-1).tolist(),
        "num_frames": int(motion.xyz.shape[0]),
        "num_joints": int(motion.xyz.shape[1]),
        "fps": float(motion.fps),
        "text": motion.text,
        "bones": getattr(motion, "bones", hybrid_mamomask._BONES_22),
    }


def _ensure_fbx_template() -> Path:
    path = FBX_TEMPLATE_DIR / FBX_TEMPLATE_FILE
    if not path.exists():
        from huggingface_hub import hf_hub_download

        print(f"[Text to Motion] Downloading the FBX template from {FBX_TEMPLATE_REPO}", flush=True)
        hf_hub_download(
            FBX_TEMPLATE_REPO, FBX_TEMPLATE_FILE, revision=FBX_TEMPLATE_REVISION, local_dir=str(FBX_TEMPLATE_DIR)
        )
    return path


def _write_soma_fbx(motion, stack_name: str, output_path: Path) -> None:
    """Export a SOMA-30 motion in a short-lived process: the FBX SDK can segfault at exit."""
    template_path = _ensure_fbx_template()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="t2m_fbx_") as work_dir:
        motion_path = Path(work_dir) / "motion.npz"
        np.savez(
            motion_path,
            rotations=np.asarray(motion.global_rot_mats, dtype=np.float32)[:, SOMA30_FOR_SMPL22],
            translations=np.asarray(motion.root_positions, dtype=np.float32),
            fps=np.asarray([float(motion.fps)], dtype=np.float32),
        )
        worker = subprocess.run(
            [sys.executable, str(FBX_WORKER), str(motion_path), str(output_path), stack_name, str(template_path)],
            capture_output=True,
            text=True,
            timeout=180,
        )
    if worker.stdout:
        print(worker.stdout.rstrip(), flush=True)
    if worker.stderr:
        print(worker.stderr.rstrip(), file=sys.stderr, flush=True)
    if worker.returncode != 0 or not output_path.exists() or output_path.stat().st_size < 1024:
        raise RuntimeError(f"FBX export failed: {output_path}")


def _write_hybrid_fbx(motion, output_path: Path) -> None:

    exporter = hybrid_mamomask._load_module_from_path(
        "text_to_motion_hybrid_mamomask_fbx_export", hybrid_mamomask._LOCAL_FBX_LIB
    )
    rot_matrices, _root_trans = hybrid_mamomask._get_rot_matrices_from_motion(
        motion.motion_263_denorm, hybrid_mamomask.MODELS_DIR
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok = exporter.write_fbx_from_positions(
        template_fbx_path="",  # unused: this exporter builds its own skeleton
        xyz=motion.xyz,
        save_path=str(output_path),
        fps=float(motion.fps),
        scale=100.0,
        rot_matrices=rot_matrices,
        source_name="HybridMaMoMask",
        source_key="HYBRID_MAMOMASK",
    )
    if not ok or not output_path.exists() or output_path.stat().st_size < 1024:
        raise RuntimeError(f"FBX export failed: {output_path}")

    for sidecar in (Path(str(output_path) + ".png"), output_path.parent / (output_path.stem + ".fbm")):
        if sidecar.is_dir():
            shutil.rmtree(sidecar, ignore_errors=True)
        elif sidecar.exists():
            sidecar.unlink()


def _remember_motion(data: TextToMotionData, filename_prefix: str) -> str:
    token = uuid.uuid4().hex
    now = time.time()
    with _T2M_EXPORTS_LOCK:
        stale = [key for key, (created, _, _) in _T2M_EXPORTS.items()
                 if now - created > _T2M_EXPORT_TTL]
        for key in stale:
            _T2M_EXPORTS.pop(key, None)
        _T2M_EXPORTS[token] = (now, data, filename_prefix)
    return token


def _get_motion(token: str):
    with _T2M_EXPORTS_LOCK:
        entry = _T2M_EXPORTS.get(token)
    if not entry or time.time() - entry[0] > _T2M_EXPORT_TTL:
        return None
    return entry[1], entry[2]


def _export_bytes(token: str, tz_offset: float | None = None):
    entry = _get_motion(token)
    if entry is None:
        raise KeyError("This Text to Motion result has expired. Run the node again.")
    data, filename_prefix = entry
    filename = _t2m_filename(filename_prefix, tz_offset)
    temp_dir = Path(tempfile.mkdtemp(prefix="text_to_motion_download_"))
    output_path = temp_dir / filename
    try:
        if data.backend in FBX_STACK_NAMES:
            _write_soma_fbx(data.motion, FBX_STACK_NAMES[data.backend], output_path)
        elif data.backend == "HybridMaMoMask":
            _write_hybrid_fbx(data.motion, output_path)
        else:
            raise RuntimeError(f"Unknown Text to Motion backend: {data.backend}")
        return filename, output_path.read_bytes()
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


class TextToMotionT2M:
    """Merged T2M generator, preview, and on-demand FBX export."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_type": (MODEL_TYPES, {"default": "Kimodo"}),
                "text": ("STRING", {"multiline": True, "default": "A person walks forward."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0x7FFFFFFF}),
                "filename_prefix": ("STRING", {"default": "motion"}),
            },
            "optional": {
                # Kimodo controls.
                "duration": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 10.0, "step": 0.5}),
                "path_shape": (kimodo_nodes.PATH_SHAPES, {"default": "none",
                                "tooltip": "Optional root path on the ground. none = model decides."}),
                "path_length": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "text_guidance": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 6.0, "step": 0.1}),

                # HybridMaMoMask controls.
                "duration_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 9.8, "step": 0.2,
                                                   "tooltip": "0 uses HybridMaMoMask's length estimator."}),
                "timesteps": ("INT", {"default": 18, "min": 1, "max": 64}),
                "cond_scale": ("FLOAT", {"default": 4.0, "min": 0.1, "max": 20.0, "step": 0.1}),
                "res_cond_scale": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 20.0, "step": 0.1}),
                "temperature": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05}),
                "topk_filter_thres": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01}),
                "gsample": ("BOOLEAN", {"default": False}),

                # CAR-T2M controls.
                "car_path_shape": (["static", "straight", "left", "right", "s_curve", "zigzag"],
                                    {"default": "straight"}),
                "car_path_length": ("FLOAT", {"default": 6.0, "min": 1.0, "max": 12.0, "step": 0.5}),
                "path_amplitude": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 4.0, "step": 0.25}),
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
    ):
        model_type = str(model_type)
        if model_type in FBX_STACK_NAMES:
            _ensure_fbx_template()  # now, so Save FBX is instant later
        if model_type == "Kimodo":
            motion = kimodo_nodes.generate_motion(
                text, duration, path_shape, path_length, seed, text_guidance
            )
            data = TextToMotionData(model_type, motion)
        elif model_type == "HybridMaMoMask":
            motion = hybrid_mamomask.generate_motion(
                text,
                seed,
                duration_seconds=duration_seconds,
                timesteps=timesteps,
                cond_scale=cond_scale,
                res_cond_scale=res_cond_scale,
                temperature=temperature,
                topk_filter_thres=topk_filter_thres,
                gsample=gsample,
            )
            data = TextToMotionData(model_type, motion)
        elif model_type == "CAR-T2M":
            from . import car_t2m  # imports CLIP; only pay for it when used

            motion = car_t2m.generate_motion(
                text,
                car_path_shape,
                car_path_length,
                path_amplitude,
                seed,
                temperature,
            )
            data = TextToMotionData(model_type, motion)
        else:
            raise ValueError(f"Unknown Text to Motion model type: {model_type}")

        token = _remember_motion(data, filename_prefix)
        return {
            "ui": {
                "motion_data": [json.dumps(_preview_json(data.motion))],
                "t2m_export_token": [token],
            },
            "result": (),
        }


if PromptServer is not None and web is not None:
    @PromptServer.instance.routes.post("/text_to_motion/export_fbx")
    async def text_to_motion_export_fbx(request):
        try:
            body = await request.json()
            token = str(body.get("token", ""))
            if not token:
                return web.json_response({"error": "Missing Text to Motion export token."}, status=400)
            tz_offset = body.get("tz_offset")
            if not isinstance(tz_offset, (int, float)) or abs(tz_offset) > 24 * 60:
                tz_offset = None
            filename, data = await asyncio.to_thread(_export_bytes, token, tz_offset)
            return web.Response(
                body=data,
                content_type="application/octet-stream",
                headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )
        except KeyError as exc:
            return web.json_response({"error": str(exc)}, status=404)
        except Exception as exc:
            print(f"[Text to Motion] On-demand FBX export failed: {exc}", file=sys.stderr, flush=True)
            return web.json_response({"error": str(exc)}, status=500)
