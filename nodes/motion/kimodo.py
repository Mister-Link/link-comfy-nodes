"""Kimodo (NVIDIA's kinematic motion diffusion model) for Text to Motion.

Generation runs in kimodo_worker.py, a separate process that keeps the model loaded and
exits after KIMODO_IDLE_SECONDS (default 900) without work to free its VRAM.

The worker uses the Python in KIMODO_PYTHON if that is set, else ~/kimodo-venv if it exists
(the ai box, with the transformers 5.1.0 that Kimodo pins), else ComfyUI's own (the vast
image, where Kimodo is installed with --no-deps and runs on transformers 4.57).

The first generation downloads about 16 GB: the text encoders to models/kimodo/text_encoders
and Kimodo itself to the Hugging Face cache.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from .motion import MODELS_DIR, SMPL_FROM_SOMA, Motion, waypoints, without_fingertips

CHECKPOINT_REPO = "nvidia/Kimodo-SOMA-RP-v1.2"
# An ungated copy of Meta's Llama 3, so no Hugging Face login is needed
LLAMA_REPO = "NousResearch/Meta-Llama-3-8B-Instruct"
MNTP_REPO = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp"
SUPERVISED_REPO = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised"
TEXT_ENCODERS_DIR = Path(
    os.environ.get("KIMODO_TEXT_ENCODERS_DIR", MODELS_DIR / "kimodo" / "text_encoders")
)

WORKER = Path(__file__).with_name("kimodo_worker.py")
VENV_PYTHON = Path.home() / "kimodo-venv" / "bin" / "python"
KIMODO_PYTHON = os.environ.get("KIMODO_PYTHON") or str(
    VENV_PYTHON if VENV_PYTHON.exists() else sys.executable
)

PATH_SHAPES = ["none", "static", "straight", "left", "right", "s_curve", "zigzag"]

_worker: subprocess.Popen | None = None


def _is_complete(folder: Path) -> bool:
    index = folder / "model.safetensors.index.json"
    if index.exists():
        shards = json.loads(index.read_text())["weight_map"].values()
        return all((folder / shard).exists() for shard in shards)
    files = ("adapter_config.json", "adapter_model.safetensors")
    return all((folder / file).exists() for file in files)


def _ensure_models() -> None:
    """Download whatever is missing. Doesn't touch the network if everything is there."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    for repo in (LLAMA_REPO, MNTP_REPO, SUPERVISED_REPO):
        folder = TEXT_ENCODERS_DIR / repo
        if _is_complete(folder):
            continue
        print(f"[Kimodo] Downloading {repo} to {folder} (first use only)", flush=True)
        # original/ holds a second copy of the Llama weights.
        snapshot_download(repo, local_dir=folder, ignore_patterns=["original/*"])
        if not _is_complete(folder):
            raise RuntimeError(f"Kimodo text encoder download incomplete: {folder}")

    # The adapter names Meta's gated repo as its base model. Point it to our copy.
    config_path = TEXT_ENCODERS_DIR / MNTP_REPO / "adapter_config.json"
    config = json.loads(config_path.read_text())
    llama = str(TEXT_ENCODERS_DIR / LLAMA_REPO)
    if config.get("base_model_name_or_path") != llama:
        backup = config_path.with_name("adapter_config.orig.json")
        if not backup.exists():
            backup.write_text(config_path.read_text())
        config["base_model_name_or_path"] = llama
        config_path.write_text(json.dumps(config, indent=2))

    try:
        snapshot_download(CHECKPOINT_REPO, local_files_only=True)
    except LocalEntryNotFoundError:
        print(f"[Kimodo] Downloading {CHECKPOINT_REPO} (first use only)", flush=True)
        snapshot_download(CHECKPOINT_REPO)


def _start_worker() -> subprocess.Popen:
    # stderr is inherited, so the worker's messages end up in the ComfyUI log.
    worker = subprocess.Popen(
        [KIMODO_PYTHON, "-I", "-u", str(WORKER)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env={
            **os.environ,
            "TEXT_ENCODERS_DIR": str(TEXT_ENCODERS_DIR),
            "TEXT_ENCODER_MODE": "local",
            "LOCAL_CACHE": "True",
        },
    )
    if not worker.stdout.readline():  # it sends one line once it is ready
        raise RuntimeError("The Kimodo worker failed to start (see the ComfyUI log)")
    return worker


def _ask_worker(request: dict) -> dict:
    """Send a request and wait for the reply, starting the worker if it isn't running."""
    global _worker
    # If the worker reaches its idle limit just as the request is sent, a new one gets it.
    for _ in range(2):
        if _worker is None or _worker.poll() is not None:
            _worker = _start_worker()
        try:
            _worker.stdin.write(json.dumps(request) + "\n")
            _worker.stdin.flush()
            reply = _worker.stdout.readline()
        except OSError:
            reply = ""
        if reply:
            return json.loads(reply)
        _worker = None
    raise RuntimeError("The Kimodo worker died during generation (see the ComfyUI log)")


def generate_motion(
    text: str,
    seed: int,
    duration: float,
    path_shape: str,
    path_length: float,
    text_guidance: float,
) -> Motion:
    text = text.strip()
    path = []
    if path_shape != "none":
        # Kimodo starts out facing +z, so the character's left is +x.
        x, z = waypoints(path_shape, path_length, 0.35 * path_length)
        path = np.stack([x, z], axis=1).tolist()
    _ensure_models()

    started = time.time()
    with tempfile.TemporaryDirectory(prefix="kimodo_") as folder:
        output_path = Path(folder) / "motion.npz"
        reply = _ask_worker(
            {
                "checkpoint": CHECKPOINT_REPO.split("/")[1],
                "text": text,
                "seed": seed,
                "duration": duration,
                "text_guidance": text_guidance,
                "path": path,
                "output_path": str(output_path),
            }
        )
        if "error" in reply:
            raise RuntimeError(f"Kimodo generation failed: {reply['error']}")
        with np.load(output_path) as arrays:
            positions, parents = without_fingertips(
                arrays["positions"], arrays["parents"].tolist()
            )
            motion = Motion(
                text=text,
                fps=reply["fps"],
                positions=positions,
                parents=parents,
                rotations=arrays["rotations"][:, SMPL_FROM_SOMA],
                root_positions=arrays["root_positions"],
            )
    frames, seconds = len(motion.positions), time.time() - started
    print(f"[Kimodo] {frames} frames in {seconds:.1f}s: {text[:60]!r}", flush=True)
    return motion
