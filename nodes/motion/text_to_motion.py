"""Experimental all-in-one Text to Motion node.

The node keeps the Generate/Preview/Export workflow in one place while leaving
the existing model-specific nodes untouched.  HybridMaMoMask still accepts its
existing loader output as an optional model input; CAR-T2M is loaded lazily from
the separately installed ComfyUI-CAR-T2M custom node.
"""

from __future__ import annotations

import asyncio
import importlib.util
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

from . import hybrid_mamomask
from .hybrid_mamomask import HybridMaMoMaskGenerate
from .kimodo_nodes import (
    KimodoGenerate,
    _t2m_filename,
    _write_fbx as _write_kimodo_fbx,
)

try:
    from aiohttp import web
    from server import PromptServer
except ImportError:  # pragma: no cover - outside ComfyUI
    web = None
    PromptServer = None


MODEL_TYPES = ["Kimodo", "HybridMaMoMask", "CAR-T2M"]
CAR_SOMA30_FOR_SMPL22 = [
    0, 22, 26, 1, 23, 27, 2, 24, 28, 3, 25, 29,
    4, 10, 16, 6, 11, 17, 12, 18, 13, 19,
]
CAR_NODE_PATH = Path(__file__).resolve().parents[3] / "ComfyUI-CAR-T2M" / "car_t2m_node.py"

_CAR_MODULE = None
_T2M_EXPORTS = {}
_T2M_EXPORTS_LOCK = threading.Lock()
_T2M_EXPORT_TTL = 60 * 60


@dataclass
class TextToMotionData:
    backend: str
    motion: object
    model: object = None


def _load_car_module():
    global _CAR_MODULE
    if _CAR_MODULE is not None:
        return _CAR_MODULE
    if not CAR_NODE_PATH.exists():
        raise RuntimeError(
            "CAR-T2M is not installed. Expected "
            f"{CAR_NODE_PATH}."
        )
    spec = importlib.util.spec_from_file_location("link_text_to_motion_car_t2m", CAR_NODE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load CAR-T2M from {CAR_NODE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _CAR_MODULE = module
    return module


def _preview_json(motion) -> dict:
    return {
        "xyz": np.asarray(motion.xyz, dtype=np.float32).reshape(-1).tolist(),
        "num_frames": int(motion.xyz.shape[0]),
        "num_joints": int(motion.xyz.shape[1]),
        "fps": float(motion.fps),
        "text": motion.text,
        "bones": motion.bones,
    }


def _write_worker_fbx(worker_path: Path, rotations: np.ndarray, translations: np.ndarray,
                      fps: float, output_path: Path, prefix: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=prefix) as work_dir:
        motion_path = Path(work_dir) / "motion.npz"
        np.savez(
            motion_path,
            rotations=np.asarray(rotations, dtype=np.float32),
            translations=np.asarray(translations, dtype=np.float32),
            fps=np.asarray([float(fps)], dtype=np.float32),
        )
        worker = subprocess.run(
            [sys.executable, str(worker_path), str(motion_path), str(output_path)],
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


def _write_car_fbx(motion, output_path: Path) -> None:
    car_module = _load_car_module()
    rotations = np.asarray(motion.global_rot_mats, dtype=np.float32)[:, CAR_SOMA30_FOR_SMPL22]
    _write_worker_fbx(
        car_module.ROOT / "fbx_worker.py",
        rotations,
        motion.root_positions,
        motion.fps,
        output_path,
        "car_t2m_fbx_",
    )


def _write_hybrid_fbx(motion, model, output_path: Path) -> None:
    if not hybrid_mamomask._LOCAL_FBX_LIB.exists() or not hybrid_mamomask._LOCAL_TEMPLATE_FBX.exists():
        raise RuntimeError("HybridMaMoMask FBX export assets were not found in link-comfy-nodes.")
    if model is None:
        raise RuntimeError("Connect a HybridMaMoMask Loader to the model input first.")

    exporter = hybrid_mamomask._load_module_from_path(
        "text_to_motion_hybrid_mamomask_fbx_export", hybrid_mamomask._LOCAL_FBX_LIB
    )
    rot_matrices, _root_trans = hybrid_mamomask._get_rot_matrices_from_motion(
        motion.motion_263_denorm, model.repo_root
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok = exporter.write_fbx_from_positions(
        template_fbx_path=str(hybrid_mamomask._LOCAL_TEMPLATE_FBX),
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
        if data.backend == "Kimodo":
            _write_kimodo_fbx(data.motion, output_path)
        elif data.backend == "HybridMaMoMask":
            _write_hybrid_fbx(data.motion, data.model, output_path)
        elif data.backend == "CAR-T2M":
            _write_car_fbx(data.motion, output_path)
        else:
            raise RuntimeError(f"Unknown Text to Motion backend: {data.backend}")
        return filename, output_path.read_bytes()
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


class TextToMotionT2M:
    """Experimental merged T2M generator, preview, and on-demand FBX export."""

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
                # HybridMaMoMask's existing Generate node requires its Loader output.
                "model": ("HYBRID_MAMOMASK_MODEL",),

                # Kimodo Generate controls.
                "duration": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 10.0, "step": 0.5}),
                "path_shape": (KimodoGenerate.INPUT_TYPES()["required"]["path_shape"]),
                "path_length": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "text_guidance": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 6.0, "step": 0.1}),

                # HybridMaMoMask Generate controls.
                "duration_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 9.8, "step": 0.2,
                                                   "tooltip": "0 uses HybridMaMoMask's length estimator."}),
                "timesteps": ("INT", {"default": 18, "min": 1, "max": 64}),
                "cond_scale": ("FLOAT", {"default": 4.0, "min": 0.1, "max": 20.0, "step": 0.1}),
                "res_cond_scale": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 20.0, "step": 0.1}),
                "temperature": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05}),
                "topk_filter_thres": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01}),
                "gsample": ("BOOLEAN", {"default": False}),

                # CAR-T2M Generate controls.
                "car_path_shape": (["static", "straight", "left", "right", "s_curve", "zigzag"],
                                    {"default": "straight"}),
                "car_path_length": ("FLOAT", {"default": 6.0, "min": 1.0, "max": 12.0, "step": 0.5}),
                "path_amplitude": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 4.0, "step": 0.25}),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "generate"
    CATEGORY = "Motion/T2M/Experimental"
    OUTPUT_NODE = True

    def generate(
        self,
        model_type,
        text,
        seed,
        filename_prefix,
        model=None,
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
        if model_type == "Kimodo":
            motion = KimodoGenerate().generate(
                text, duration, path_shape, path_length, seed, text_guidance
            )[0]
            data = TextToMotionData(model_type, motion)
        elif model_type == "HybridMaMoMask":
            if model is None:
                raise RuntimeError("Connect a HybridMaMoMask Loader to the model input first.")
            motion = HybridMaMoMaskGenerate().generate(
                model,
                text,
                seed,
                duration_seconds,
                timesteps,
                cond_scale,
                res_cond_scale,
                temperature,
                topk_filter_thres,
                gsample,
            )[0]
            data = TextToMotionData(model_type, motion, model)
        elif model_type == "CAR-T2M":
            car_module = _load_car_module()
            motion = car_module.CART2MTestGenerate().generate(
                text,
                car_path_shape,
                car_path_length,
                path_amplitude,
                seed,
                temperature,
            )[0]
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
