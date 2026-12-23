"""Kimodo (NVIDIA kinematic motion diffusion) nodes for ComfyUI.

Generation runs in a persistent worker process (kimodo_worker.py) that keeps the
model loaded and exits by itself after an idle period (KIMODO_IDLE_SECONDS,
default 900) to free VRAM.

Worker Python: KIMODO_PYTHON if set, else ~/kimodo-venv/bin/python if it exists
(the ai box: separate venv on transformers 5.1.0, Kimodo's own pin), else
ComfyUI's interpreter. The vast image installs kimodo into ComfyUI's venv with
--no-deps; it runs on transformers 4.57.

Models download on the first Kimodo Generate, not at install time (~16 GB):
  models/kimodo/text_encoders/ (ungated Llama mirror, no HF login needed):
    NousResearch/Meta-Llama-3-8B-Instruct
    McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp   (adapter_config.json
        base_model_name_or_path is rewritten to the local Nous path; the
        original is kept as adapter_config.orig.json)
    McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised
  nvidia/Kimodo-SOMA-RP-v1.2 goes to the HF cache.
"""

from __future__ import annotations

import json
import os
import re
import asyncio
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

try:
    import folder_paths
except ImportError:  # pragma: no cover - outside ComfyUI
    folder_paths = None

try:
    from aiohttp import web
    from server import PromptServer
except ImportError:  # pragma: no cover - outside ComfyUI
    web = None
    PromptServer = None

ROOT = Path(__file__).resolve().parent
MODEL_NAME = "Kimodo-SOMA-RP-v1.2"


def _kimodo_python() -> str:
    if os.environ.get("KIMODO_PYTHON"):
        return os.environ["KIMODO_PYTHON"]
    venv = Path.home() / "kimodo-venv" / "bin" / "python"
    return str(venv) if venv.exists() else sys.executable


KIMODO_PYTHON = _kimodo_python()
_MODELS_DIR = Path(folder_paths.models_dir) if folder_paths else ROOT.parents[3] / "models"
TEXT_ENCODERS_DIR = os.environ.get("KIMODO_TEXT_ENCODERS_DIR", str(_MODELS_DIR / "kimodo" / "text_encoders"))
CHECKPOINT_REPO = "nvidia/" + MODEL_NAME
NOUS_REPO = "NousResearch/Meta-Llama-3-8B-Instruct"
MNTP_REPO = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp"
SUPERVISED_REPO = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised"
PATH_SHAPES = ["none", "static", "straight", "left", "right", "s_curve", "zigzag"]

# SOMA-30 joint order (kimodo somaskel30) -> SMPL-22 order of the FBX template.
SOMA30_FOR_SMPL22 = [0, 22, 26, 1, 23, 27, 2, 24, 28, 3, 25, 29, 4, 10, 16, 6, 11, 17, 12, 18, 13, 19]


@dataclass
class KimodoMotionData:
    text: str
    seed: int
    fps: float
    xyz: np.ndarray  # [T, 30, 3] joint positions, metres, Y-up
    bones: list
    root_positions: np.ndarray  # [T, 3]
    global_rot_mats: np.ndarray  # [T, 30, 3, 3]
    foot_contacts: np.ndarray


def _repo_complete(path: Path) -> bool:
    index = path / "model.safetensors.index.json"
    if index.exists():
        shards = set(json.loads(index.read_text())["weight_map"].values())
        return all((path / s).exists() for s in shards)
    return (path / "adapter_config.json").exists() and (path / "adapter_model.safetensors").exists()


_models_lock = threading.Lock()


def ensure_models() -> None:
    """Download Kimodo's models on first use; a no-op (no network) once present."""
    with _models_lock:
        from huggingface_hub import snapshot_download

        enc = Path(TEXT_ENCODERS_DIR)
        for repo in (NOUS_REPO, MNTP_REPO, SUPERVISED_REPO):
            dest = enc / repo
            if _repo_complete(dest):
                continue
            print(f"[Kimodo] downloading {repo} -> {dest} (first use)", flush=True)
            # original/ holds a second, .pth copy of the Llama weights.
            snapshot_download(repo, local_dir=str(dest), ignore_patterns=["original/*"])
            if not _repo_complete(dest):
                raise RuntimeError(f"Kimodo text encoder download incomplete: {dest}")

        # The mntp adapter names the gated meta-llama repo as its base; point it at
        # the local ungated mirror.
        cfg = enc / MNTP_REPO / "adapter_config.json"
        data = json.loads(cfg.read_text())
        nous = str(enc / NOUS_REPO)
        if data.get("base_model_name_or_path") != nous:
            orig = cfg.with_name("adapter_config.orig.json")
            if not orig.exists():
                orig.write_text(cfg.read_text())
            data["base_model_name_or_path"] = nous
            cfg.write_text(json.dumps(data, indent=2))

        try:
            snapshot_download(CHECKPOINT_REPO, local_files_only=True)
        except Exception:
            print(f"[Kimodo] downloading {CHECKPOINT_REPO} (first use)", flush=True)
            snapshot_download(CHECKPOINT_REPO)


class _Worker:
    """One long-lived Kimodo process, restarted on demand."""

    def __init__(self):
        self.proc: subprocess.Popen | None = None
        self.lock = threading.Lock()

    def _start(self):
        if not Path(KIMODO_PYTHON).exists():
            raise RuntimeError(f"Kimodo venv python not found at {KIMODO_PYTHON} (set KIMODO_PYTHON)")
        env = dict(os.environ)
        env.setdefault("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
        env["TEXT_ENCODERS_DIR"] = TEXT_ENCODERS_DIR
        env["TEXT_ENCODER_MODE"] = "local"
        env["LOCAL_CACHE"] = "True"
        env.pop("PYTHONPATH", None)
        self.proc = subprocess.Popen(
            [KIMODO_PYTHON, "-I", "-u", str(ROOT / "kimodo_worker.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,  # inherit: worker logs land in the ComfyUI log
            text=True,
            env=env,
            cwd=str(ROOT),
        )
        hello = self.proc.stdout.readline()
        if not hello:
            raise RuntimeError("Kimodo worker failed to start (see ComfyUI log)")

    def request(self, payload: dict) -> dict:
        with self.lock:
            for attempt in range(2):
                if self.proc is None or self.proc.poll() is not None:
                    self._start()
                try:
                    self.proc.stdin.write(json.dumps(payload) + "\n")
                    self.proc.stdin.flush()
                    line = self.proc.stdout.readline()
                except (BrokenPipeError, OSError):
                    line = ""
                if line:
                    return json.loads(line)
                # The worker exited (idle timeout race or crash): retry once.
                self.proc = None
            raise RuntimeError("Kimodo worker died during generation (see ComfyUI log)")


_WORKER = _Worker()


def _path(shape: str, length: float, amplitude: float):
    """(frame_fraction, x, z) root waypoints; Kimodo faces +Z at frame 0."""
    if shape == "none":
        return []
    t = np.linspace(0.0, 1.0, 5)
    amp = float(amplitude)
    z = float(length) * t
    if shape == "static":
        x = np.zeros_like(t)
        z = np.zeros_like(t)
    elif shape == "straight":
        x = np.zeros_like(t)
    elif shape == "left":
        x = amp * t * t  # +X is the character's left when facing +Z
    elif shape == "right":
        x = -amp * t * t
    elif shape == "s_curve":
        x = amp * (0.5 * (np.tanh(4.0 * (t - 0.5)) + 1.0))
    elif shape == "zigzag":
        x = amp * np.array([0.0, 1.0, -1.0, 1.0, 0.0])
    else:
        raise ValueError(f"Unknown path shape: {shape}")
    return [[float(f), float(xi), float(zi)] for f, xi, zi in zip(t, x, z)]


def _safe_stem(text: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip()).strip("_")
    return (stem or "motion")[:48]


def _fbx_filename(prefix: str, seed: int) -> str:
    return (f"{_safe_stem(prefix)}_{int(seed)}_"
            f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.fbx")


def _t2m_filename(prefix: str, tz_offset: float | None = None) -> str:
    """e.g. motion-dec-22-2026-21-15-32.fbx

    tz_offset is the browser's Date.getTimezoneOffset() (minutes behind UTC), so
    the name uses the user's local time even when the server runs on UTC.
    """
    when = time.localtime() if tz_offset is None else time.gmtime(time.time() - tz_offset * 60)
    return f"{_safe_stem(prefix)}-{time.strftime('%b-%d-%Y-%H-%M-%S', when).lower()}.fbx"


def _write_fbx(motion: KimodoMotionData, output_path: Path) -> None:
    """Write one FBX through the isolated SDK worker."""
    rot_matrices = motion.global_rot_mats[:, SOMA30_FOR_SMPL22]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # FBX SDK can segfault at interpreter shutdown: run it in a short-lived process.
    with tempfile.TemporaryDirectory(prefix="kimodo_fbx_") as work_dir:
        motion_path = Path(work_dir) / "motion.npz"
        np.savez(
            motion_path,
            rotations=np.asarray(rot_matrices, dtype=np.float32),
            translations=np.asarray(motion.root_positions, dtype=np.float32),
            fps=np.asarray([float(motion.fps)], dtype=np.float32),
        )
        worker = subprocess.run(
            [sys.executable, str(ROOT / "kimodo_fbx_worker.py"), str(motion_path), str(output_path)],
            capture_output=True, text=True, timeout=180,
        )

    if worker.stdout:
        print(worker.stdout.rstrip(), flush=True)
    if worker.stderr:
        print(worker.stderr.rstrip(), file=sys.stderr, flush=True)
    if worker.returncode != 0 or not output_path.exists() or output_path.stat().st_size < 1024:
        raise RuntimeError(f"FBX export failed: {output_path}")


_T2M_EXPORTS = {}
_T2M_EXPORTS_LOCK = threading.Lock()
_T2M_EXPORT_TTL = 60 * 60


def _remember_t2m_motion(motion: KimodoMotionData, filename_prefix: str) -> str:
    token = uuid.uuid4().hex
    now = time.time()
    with _T2M_EXPORTS_LOCK:
        stale = [key for key, (created, _, _) in _T2M_EXPORTS.items()
                 if now - created > _T2M_EXPORT_TTL]
        for key in stale:
            _T2M_EXPORTS.pop(key, None)
        _T2M_EXPORTS[token] = (now, motion, filename_prefix)
    return token


def _get_t2m_motion(token: str):
    with _T2M_EXPORTS_LOCK:
        entry = _T2M_EXPORTS.get(token)
    if not entry or time.time() - entry[0] > _T2M_EXPORT_TTL:
        return None
    return entry[1], entry[2]


def _export_t2m_bytes(token: str, tz_offset: float | None = None):
    entry = _get_t2m_motion(token)
    if entry is None:
        raise KeyError("This Kimodo T2M result has expired. Run the node again.")
    motion, filename_prefix = entry
    filename = _t2m_filename(filename_prefix, tz_offset)
    temp_dir = Path(tempfile.mkdtemp(prefix="kimodo_t2m_download_"))
    output_path = temp_dir / filename
    try:
        _write_fbx(motion, output_path)
        return filename, output_path.read_bytes()
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _motion_preview_json(motion: KimodoMotionData) -> dict:
    return {
        "xyz": np.round(motion.xyz, 4).reshape(-1).tolist(),
        "num_frames": int(motion.xyz.shape[0]),
        "num_joints": int(motion.xyz.shape[1]),
        "fps": float(motion.fps),
        "text": motion.text,
        "bones": motion.bones,
    }


class KimodoGenerate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "default": "A person walks forward."}),
                "duration": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 10.0, "step": 0.5,
                                       "tooltip": "Seconds (30 fps)."}),
                "path_shape": (PATH_SHAPES, {"default": "none",
                                             "tooltip": "Optional root path on the ground. none = model decides."}),
                "path_length": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 20.0, "step": 0.1,
                                          "tooltip": "Metres travelled along the path (curves bend 35% of this sideways)."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF}),
                "text_guidance": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 6.0, "step": 0.1,
                                            "tooltip": "How hard it pushes toward the prompt. Lower = calmer, "
                                                       "less exaggerated motion; higher = more literal/stylised."}),
            }
        }

    RETURN_TYPES = ("KIMODO_MOTION",)
    RETURN_NAMES = ("motion",)
    FUNCTION = "generate"
    CATEGORY = "Motion/Kimodo"

    def generate(self, text, duration, path_shape, path_length, seed, text_guidance):
        out_dir = Path(tempfile.mkdtemp(prefix="kimodo_"))
        out_path = out_dir / "motion.npz"
        ensure_models()
        t0 = time.time()
        resp = _WORKER.request({
            "model": MODEL_NAME,
            "prompt": text.strip(),
            "duration": float(duration),
            "seed": int(seed),
            "steps": 100,
            "cfg_text": float(text_guidance),
            "cfg_constraint": 2.0,
            "postprocess": True,
            "waypoints": _path(path_shape, path_length, 0.35 * float(path_length)),
            "out": str(out_path),
        })
        if not resp.get("ok"):
            raise RuntimeError(f"Kimodo generation failed: {resp.get('error')}")
        with np.load(out_path) as d:
            data = {k: d[k] for k in d.files}
        try:
            out_path.unlink()
            out_dir.rmdir()
        except OSError:
            pass
        parents = data["parents"].tolist()
        print(f"[Kimodo] {resp['frames']} frames in {time.time() - t0:.1f}s: {text.strip()[:60]!r}", flush=True)
        return (
            KimodoMotionData(
                text=text.strip(),
                seed=int(seed),
                fps=float(data["fps"][0]),
                xyz=data["posed_joints"].astype(np.float32),
                bones=[(int(p), int(c)) for c, p in enumerate(parents) if p >= 0],
                root_positions=data["root_positions"].astype(np.float32),
                global_rot_mats=data["global_rot_mats"].astype(np.float32),
                foot_contacts=data["foot_contacts"],
            ),
        )


class KimodoPreviewAnimation:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"motion": ("KIMODO_MOTION",)}}

    RETURN_TYPES = ()
    FUNCTION = "preview"
    CATEGORY = "Motion/Kimodo"
    OUTPUT_NODE = True

    def preview(self, motion: KimodoMotionData):
        motion_json = _motion_preview_json(motion)
        return {"ui": {"motion_data": [json.dumps(motion_json)]}, "result": ()}


class KimodoExportFBX:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "motion": ("KIMODO_MOTION",),
                "filename_prefix": ("STRING", {"default": "kimodo_motion"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("fbx_path",)
    FUNCTION = "export"
    CATEGORY = "Motion/Kimodo"
    OUTPUT_NODE = True

    def export(self, motion: KimodoMotionData, filename_prefix: str):
        out_root = Path(folder_paths.get_output_directory()) if folder_paths else ROOT / "output"
        output_dir = out_root / "kimodo"
        filename = _fbx_filename(filename_prefix, motion.seed)
        output_path = output_dir / filename
        _write_fbx(motion, output_path)
        relative = output_path.relative_to(out_root)
        href = f"/view?filename={relative.name}&subfolder={relative.parent.as_posix()}&type=output"
        print(f"[Kimodo] Wrote FBX {output_path}", flush=True)
        return {
            "ui": {"text": [f'<a href="{href}" download="{filename}">Download: {filename}</a>']},
            "result": (str(output_path),),
        }


class KimodoT2M:
    """Experimental all-in-one Kimodo text-to-motion node."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "default": "A person walks forward."}),
                "duration": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 10.0, "step": 0.5,
                                         "tooltip": "Seconds (30 fps)."}),
                "path_shape": (PATH_SHAPES, {"default": "none",
                                              "tooltip": "Optional root path on the ground. none = model decides."}),
                "path_length": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 20.0, "step": 0.1,
                                            "tooltip": "Metres travelled along the path."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF}),
                "text_guidance": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 6.0, "step": 0.1,
                                              "tooltip": "How hard it pushes toward the prompt."}),
                "filename_prefix": ("STRING", {"default": "motion"}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "generate"
    CATEGORY = "Motion/Kimodo/Experimental"
    OUTPUT_NODE = True

    def generate(self, text, duration, path_shape, path_length, seed, text_guidance, filename_prefix):
        motion = KimodoGenerate().generate(
            text, duration, path_shape, path_length, seed, text_guidance
        )[0]
        token = _remember_t2m_motion(motion, filename_prefix)
        return {
            "ui": {
                "motion_data": [json.dumps(_motion_preview_json(motion))],
                "t2m_export_token": [token],
            },
            "result": (),
        }


if PromptServer is not None and web is not None:
    @PromptServer.instance.routes.post("/kimodo_t2m/export_fbx")
    async def kimodo_t2m_export_fbx(request):
        try:
            body = await request.json()
            token = str(body.get("token", ""))
            if not token:
                return web.json_response({"error": "Missing Kimodo T2M export token."}, status=400)
            tz_offset = body.get("tz_offset")
            if not isinstance(tz_offset, (int, float)) or abs(tz_offset) > 24 * 60:
                tz_offset = None
            filename, data = await asyncio.to_thread(_export_t2m_bytes, token, tz_offset)
            return web.Response(
                body=data,
                content_type="application/octet-stream",
                headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )
        except KeyError as exc:
            return web.json_response({"error": str(exc)}, status=404)
        except Exception as exc:
            print(f"[Kimodo T2M] On-demand FBX export failed: {exc}", file=sys.stderr, flush=True)
            return web.json_response({"error": str(exc)}, status=500)
