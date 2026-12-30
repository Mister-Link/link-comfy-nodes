"""CAR-T2M for Text to Motion.

The other files here are the inference part of the MIT-licensed Space
https://huggingface.co/spaces/mpilligua/CAR-T2M. kimodo/ holds the skeleton and motion
representation it uses from NVIDIA Kimodo (Apache-2.0, see its LICENSE).
"""
from __future__ import annotations

import math
from functools import cache

import comfy.model_management as model_management
import numpy as np
import torch

from ..motion import MODELS_DIR, SMPL_FROM_SOMA, Motion, waypoints, without_fingertips
from . import joints, motion

WEIGHTS_REPO = "mpilligua/CAR-T2M-constraints"
WEIGHTS_REVISION = "1e243c3e9c1334f0812d385500e8968c13946471"
WEIGHTS_DIR = MODELS_DIR / "car_t2m_test"
BODY_WEIGHTS = WEIGHTS_DIR / "body" / "net_last.pth"
VQ_WEIGHTS = WEIGHTS_DIR / "vq" / "net_best_fid.pth"
CONTROLLER_WEIGHTS = WEIGHTS_DIR / "ctrl" / "ctrl_best.pth"
STATS_DIR = WEIGHTS_DIR / "stats"
REQUIRED_FILES = (
    BODY_WEIGHTS,
    VQ_WEIGHTS,
    CONTROLLER_WEIGHTS,
    STATS_DIR / "Mean.npy",
    STATS_DIR / "Std.npy",
    STATS_DIR / "ActiveDims.npy",
    STATS_DIR / "ConstFill.npy",
)

FPS = 30.0
FRAMES = 200


def _ensure_weights() -> None:
    if all(path.exists() for path in REQUIRED_FILES):
        return
    from huggingface_hub import snapshot_download

    print(f"[CAR-T2M] Downloading {WEIGHTS_REPO} to {WEIGHTS_DIR} (first use only)", flush=True)
    snapshot_download(
        WEIGHTS_REPO,
        revision=WEIGHTS_REVISION,
        local_dir=WEIGHTS_DIR,
        allow_patterns=["body/*", "vq/*", "ctrl/*", "stats/*"],
    )


@cache
def _load_models() -> motion.DecoupledAssets:
    _ensure_weights()
    device = model_management.get_torch_device()
    print(f"[CAR-T2M] Loading models on {device}", flush=True)
    return motion.load_assets(
        body_ckpt=BODY_WEIGHTS,
        vq_ckpt=VQ_WEIGHTS,
        ctrl_ckpt=CONTROLLER_WEIGHTS,
        stats_dir=STATS_DIR,
        device=device,
    )


def generate_motion(
    text: str,
    seed: int,
    path_shape: str,
    path_length: float,
    path_amplitude: float,
    temperature: float,
) -> Motion:
    text = text.strip()
    if not text:
        raise RuntimeError("CAR-T2M text prompt is required.")
    x, z = waypoints(path_shape, path_length, path_amplitude)
    if path_shape in ("left", "right"):
        x = -x  # the model's left is -x
    frames = np.linspace(0, FRAMES - 1, len(x)).round().astype(int)
    path = list(zip(frames, np.stack([x, z], axis=1).astype(np.float32), strict=True))

    models = _load_models()
    torch.manual_seed(seed)
    np.random.seed(seed)
    text_feature = motion.encode_prompt(models, text)
    root_path, heading = motion.controller_path(models, text_feature, path, FRAMES)
    token_count = math.ceil(FRAMES / models.unit_length)
    tokens = motion.sample_body_tokens(
        models, text_feature, token_count, temperature=temperature
    )
    body = motion.decode_body_tokens(models, tokens)
    features = motion.recompose_with_controller(models, body, root_path, heading)

    positions, parents, pose = joints.feats369_to_joints(features)
    positions, parents = without_fingertips(positions, parents.tolist())
    # The rotations come in body space; turn them the way the positions already are.
    to_world = joints.heading_rotations(pose["global_root_heading"].astype(np.float32))
    return Motion(
        text=text,
        fps=FPS,
        positions=positions,
        parents=parents,
        rotations=np.einsum(
            "tij,tqjk->tqik", to_world, pose["global_rot_mats"][:, SMPL_FROM_SOMA]
        ),
        root_positions=pose["root_positions"],
    )
