"""MotionStreamer for Text to Motion.

The first run downloads about 11 GB to models/motionstreamer, most of it the text encoder.
"""
from __future__ import annotations

from functools import cache, lru_cache
from pathlib import Path

import comfy.model_management as model_management
import numpy as np
import torch
from comfy.model_patcher import ModelPatcher
from comfy.utils import ProgressBar
from safetensors.torch import load_file
from torch.nn import functional as F
from transformers import AutoTokenizer, T5EncoderModel

from ..motion import MODELS_DIR, SMPL_PARENTS, Motion
from .model import FRAMES_PER_LATENT, TEXT_SIZE, MotionStreamer

MODEL_DIR = MODELS_DIR / "motionstreamer"
GENERATOR_WEIGHTS = MODEL_DIR / "Experiments" / "t2m_model" / "latest.pth"
DECODER_WEIGHTS = MODEL_DIR / "Causal_TAE" / "net_last.pth"
MEAN = MODEL_DIR / "mean_std" / "Mean.npy"
STD = MODEL_DIR / "mean_std" / "Std.npy"
TEXT_ENCODER_DIR = MODEL_DIR / "sentencet5-xxl"
TEXT_ENCODER_WEIGHTS = TEXT_ENCODER_DIR / "model.safetensors"
TEXT_PROJECTION_WEIGHTS = TEXT_ENCODER_DIR / "2_Dense" / "model.safetensors"

FPS = 30
JOINTS = 22
MAX_TEXT_TOKENS = 256


def _download(files: list[Path], repo: str, revision: str, folder: Path, **options) -> None:
    if all(file.exists() for file in files):
        return
    from huggingface_hub import snapshot_download

    print(f"[MotionStreamer] Downloading {repo} to {folder} (first use only)", flush=True)
    patterns = [str(file.relative_to(folder)) for file in files]
    snapshot_download(
        repo, revision=revision, local_dir=folder, allow_patterns=patterns, **options
    )


def _ready(patcher: ModelPatcher) -> torch.nn.Module:
    """Have ComfyUI move the model to its device. It moves it off when it needs the memory."""
    # ComfyUI can only split models that are built from its own layers.
    model_management.load_models_gpu([patcher], force_full_load=True)
    return patcher.model


class TextEncoder(torch.nn.Module):
    """sentence-t5-xxl: the mean of T5's output for each token, projected to TEXT_SIZE values."""

    def __init__(self):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(TEXT_ENCODER_DIR)
        self.t5 = T5EncoderModel.from_pretrained(TEXT_ENCODER_DIR, dtype="auto")
        self.projection = torch.nn.Linear(self.t5.config.d_model, TEXT_SIZE, bias=False)
        self.projection.weight.data = load_file(TEXT_PROJECTION_WEIGHTS)["linear.weight"].float()

    def forward(self, text: str) -> torch.Tensor:
        tokens = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=MAX_TEXT_TOKENS
        ).to(self.projection.weight.device)
        hidden = self.t5(**tokens).last_hidden_state[0]
        return F.normalize(self.projection(hidden.float().mean(dim=0)), dim=0)


@cache
def _load_text_encoder() -> ModelPatcher:
    names = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
    _download(
        [TEXT_ENCODER_WEIGHTS, TEXT_PROJECTION_WEIGHTS, *(TEXT_ENCODER_DIR / n for n in names)],
        "sentence-transformers/sentence-t5-xxl",
        "97f38f2f69860f732f602829da6df76ee5c4c0f9",
        TEXT_ENCODER_DIR,
    )
    print("[MotionStreamer] Loading the text encoder", flush=True)
    return ModelPatcher(
        TextEncoder().eval(),
        load_device=model_management.text_encoder_device(),
        offload_device=model_management.text_encoder_offload_device(),
    )


@lru_cache(maxsize=32)
def _encode(text: str) -> torch.Tensor:
    return _ready(_load_text_encoder())(text).cpu()


@cache
def _load_model() -> ModelPatcher:
    _download(
        [GENERATOR_WEIGHTS, DECODER_WEIGHTS],
        "lxxiao/MotionStreamer",
        "24631098fe096ab55c4d95a3af410397bb05109a",
        MODEL_DIR,
    )
    _download(
        [MEAN, STD],
        "lxxiao/272-dim-HumanML3D",
        "a8787eaac0b2247e26f1e58ef824cd8c0c3351fc",
        MODEL_DIR,
        repo_type="dataset",
    )
    print("[MotionStreamer] Loading the model", flush=True)
    with torch.device("meta"):  # the weights follow right away
        model = MotionStreamer()
    weights = torch.load(GENERATOR_WEIGHTS, map_location="cpu", weights_only=True)["trans"]
    weights = {name.removeprefix("module."): weight for name, weight in weights.items()}
    model.generator.load_state_dict(weights, assign=True)
    weights = torch.load(DECODER_WEIGHTS, map_location="cpu", weights_only=True)["net"]
    weights = {name.removeprefix("tae."): weight for name, weight in weights.items()}
    weights = {name: w for name, w in weights.items() if not name.startswith("encoder.")}
    model.decoder.load_state_dict(weights, assign=True)
    return ModelPatcher(
        model.eval(),
        load_device=model_management.get_torch_device(),
        offload_device=model_management.unet_offload_device(),
    )


def _rotation_matrices(values: np.ndarray) -> np.ndarray:
    """Turn (..., 6) values, the first two rows of a rotation, into (..., 3, 3) matrices."""

    def unit(vectors: np.ndarray) -> np.ndarray:
        return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True).clip(1e-12)

    first = unit(values[..., :3])
    second = values[..., 3:]
    second = unit(second - (first * second).sum(axis=-1, keepdims=True) * first)
    return np.stack([first, second, np.cross(first, second)], axis=-2)


def _decode_features(text: str, features: np.ndarray) -> Motion:
    """Read the 272 values per frame of github.com/Li-xingXiao/272-dim-Motion-Representation.

    Everything is relative to where the character stands and which way it faces:
      0-1      movement of the root since the last frame, x and z
      2-7      turn since the last frame
      8-73     joint positions
      74-139   joint velocities (not needed)
      140-271  joint rotations relative to the parent joint
    """
    turns = _rotation_matrices(features[:, 2:8])
    headings = [turns[0]]
    for turn in turns[1:]:
        headings.append(turn @ headings[-1])
    to_world = np.stack(headings).transpose(0, 2, 1)

    movement = np.zeros((len(features), 3))
    movement[:, [0, 2]] = features[:, :2]
    movement[1:] = np.einsum("tij,tj->ti", to_world[:-1], movement[1:])
    path = movement.cumsum(axis=0)

    positions = features[:, 8:74].reshape(-1, JOINTS, 3)
    root_height = positions[:, 0, 1]
    positions = np.einsum("tij,tqj->tqi", to_world, positions) + path[:, None]

    rotations = _rotation_matrices(features[:, 140:].reshape(-1, JOINTS, 6))
    rotations[:, 0] = to_world @ rotations[:, 0]
    return Motion(
        text=text,
        fps=FPS,
        positions=positions,
        parents=SMPL_PARENTS,
        rotations=rotations,
        root_positions=np.stack([path[:, 0], root_height, path[:, 2]], axis=1),
    )


def generate_motion(
    text: str,
    negative_text: str,
    seed: int,
    duration: float,
    guidance: float,
    temperature: float,
) -> Motion:
    text = text.strip()
    if not text:
        raise RuntimeError("MotionStreamer text prompt is required.")
    prompts = [_encode(text), _encode(negative_text.strip())]

    patcher = _load_model()
    model, device = _ready(patcher), patcher.load_device
    length = round(duration * FPS) // FRAMES_PER_LATENT
    progress = ProgressBar(length)
    prompts = [prompt.to(device) for prompt in prompts]
    for latents in model.generator.generate(*prompts, length, guidance, temperature, seed):
        progress.update(1)
    features = model.decoder(latents)[0].cpu().numpy()
    return _decode_features(text, features * np.load(STD) + np.load(MEAN))
