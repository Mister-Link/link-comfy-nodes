"""CAR-T2M backend for Text to Motion (T2M).

Inference subset of https://huggingface.co/spaces/mpilligua/CAR-T2M (MIT), formerly
the separate ComfyUI-CAR-T2M repo. kimodo/ holds the skeleton and motion
representation code CAR-T2M needs from NVIDIA Kimodo (Apache-2.0, see its LICENSE).
Weights download to models/car_t2m_test/ on first use.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import joints, motion

try:
    import folder_paths
except Exception:
    folder_paths = None


ROOT = Path(__file__).resolve().parent
ASSETS_DIR = (
    Path(folder_paths.models_dir) / "car_t2m_test"
    if folder_paths is not None
    else ROOT / "models"
)
ASSETS_DIR = ASSETS_DIR.resolve()
HF_REPO_ID = "mpilligua/CAR-T2M-constraints"
FPS = 30.0
TOTAL_FRAMES = 200

BODY_REL = "body/net_last.pth"
VQ_REL = "vq/net_best_fid.pth"
CTRL_REL = "ctrl/ctrl_best.pth"
STATS_REL = "stats"

_ASSETS = None


@dataclass
class CART2MMotionData:
    text: str
    seed: int
    fps: float
    feats369: np.ndarray
    xyz: np.ndarray
    bones: list[tuple[int, int]]
    root_positions: np.ndarray
    global_rot_mats: np.ndarray


def _ensure_assets() -> Path:
    targets = [
        BODY_REL,
        VQ_REL,
        CTRL_REL,
        f"{STATS_REL}/Mean.npy",
        f"{STATS_REL}/Std.npy",
        f"{STATS_REL}/ActiveDims.npy",
        f"{STATS_REL}/ConstFill.npy",
    ]
    missing = [name for name in targets if not (ASSETS_DIR / name).exists()]
    if not missing:
        return ASSETS_DIR

    from huggingface_hub import snapshot_download

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    print(
        f"[CAR-T2M] Downloading {len(missing)} asset groups from "
        f"{HF_REPO_ID} into {ASSETS_DIR}",
        flush=True,
    )
    snapshot_download(
        repo_id=HF_REPO_ID,
        repo_type="model",
        local_dir=str(ASSETS_DIR),
        allow_patterns=["body/*", "vq/*", "ctrl/*", "stats/*"],
    )
    remaining = [name for name in targets if not (ASSETS_DIR / name).exists()]
    if remaining:
        raise RuntimeError(f"CAR-T2M asset download is incomplete: {remaining}")
    return ASSETS_DIR


def _init_assets():
    global _ASSETS
    if _ASSETS is not None:
        return _ASSETS

    root = _ensure_assets()
    try:
        import comfy.model_management as model_management

        device = model_management.get_torch_device()
    except Exception:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[CAR-T2M] Loading body, VQ, and controller on {device}", flush=True)
    _ASSETS = motion.load_assets(
        body_ckpt=root / BODY_REL,
        vq_ckpt=root / VQ_REL,
        ctrl_ckpt=root / CTRL_REL,
        stats_dir=root / STATS_REL,
        device=device,
    )
    print(
        f"[CAR-T2M] Ready: block_size={_ASSETS.block_size}, "
        f"num_vq={_ASSETS.num_vq}, unit_length={_ASSETS.unit_length}",
        flush=True,
    )
    return _ASSETS


def _path(shape: str, length: float, amplitude: float):
    """Return Space-compatible (frame, x, z) waypoints."""
    t = np.linspace(0.0, 1.0, 5)
    amp = float(amplitude)
    z = float(length) * t
    if shape == "static":
        # Keep every constraint at the origin so the controller has no
        # translational path to follow. This is useful for idle-like prompts.
        x = np.zeros_like(t)
        z = np.zeros_like(t)
    elif shape == "straight":
        x = np.zeros_like(t)
    elif shape == "left":
        x = -amp * t * t
    elif shape == "right":
        x = amp * t * t
    elif shape == "s_curve":
        x = amp * (0.5 * (np.tanh(4.0 * (t - 0.5)) + 1.0))
    elif shape == "zigzag":
        x = amp * np.array([0.0, 1.0, -1.0, 1.0, 0.0], dtype=np.float32)
    else:
        raise ValueError(f"Unknown CAR-T2M path shape: {shape}")
    return [
        (int(round(i / (len(t) - 1) * (TOTAL_FRAMES - 1))), float(xi), float(zi))
        for i, (xi, zi) in enumerate(zip(x, z))
    ]


def _heading_corrected_rotations(rendered: dict) -> np.ndarray:
    """Rotate canonical joint orientations to the same heading as the preview."""
    rotations = np.asarray(rendered["global_rot_mats"], dtype=np.float32)
    heading = np.asarray(rendered.get("global_root_heading"), dtype=np.float32)
    if heading.ndim != 2 or heading.shape[1] != 2:
        return rotations
    theta = np.arctan2(heading[:, 1], heading[:, 0]) + joints.HEADING_OFFSET
    c, s = np.cos(theta), np.sin(theta)
    world = np.zeros((rotations.shape[0], 3, 3), dtype=np.float32)
    world[:, 0, 0] = c
    world[:, 0, 2] = -s
    world[:, 1, 1] = 1.0
    world[:, 2, 0] = s
    world[:, 2, 2] = c
    return np.einsum("tij,tqjk->tqik", world, rotations).astype(np.float32)


def generate_motion(text, path_shape, path_length, path_amplitude, seed, temperature=1.0) -> CART2MMotionData:
    text = str(text).strip()
    if not text:
        raise RuntimeError("CAR-T2M text prompt is required.")

    assets = _init_assets()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if assets.device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    waypoints = _path(path_shape, path_length, path_amplitude)
    points = [
        (frame, np.array([x, z], dtype=np.float32))
        for frame, x, z in waypoints
    ]

    with torch.no_grad():
        text_feature = motion.encode_prompt(assets, text)
        path_xz, heading = motion.controller_path(
            assets, text_feature, points, TOTAL_FRAMES
        )
        total_tokens = int(math.ceil(TOTAL_FRAMES / assets.unit_length))
        tokens = motion.sample_body_tokens(
            assets, text_feature, total_tokens, temperature=float(temperature)
        )
        body310 = motion.decode_body_tokens(assets, tokens)
        feats369 = motion.recompose_with_controller(
            assets, body310, path_xz, heading
        )

    xyz, parents, rendered = joints.feats369_to_joints(feats369)
    bones = [(int(parent), int(child)) for child, parent in enumerate(parents) if parent >= 0]
    return CART2MMotionData(
        text=text,
        seed=int(seed),
        fps=FPS,
        feats369=feats369,
        xyz=xyz,
        bones=bones,
        root_positions=np.asarray(rendered["root_positions"], dtype=np.float32),
        global_rot_mats=_heading_corrected_rotations(rendered),
    )
