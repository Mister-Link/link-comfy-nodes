"""HybridMaMoMask for Text to Motion.

Both the code and the weights come from a Hugging Face Space, which is downloaded to
models/hybrid_mamomask on first use.
"""
from __future__ import annotations

import importlib
import sys
import types
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache

import comfy.model_management as model_management
import numpy as np
import torch
from torch.distributions.categorical import Categorical

from .motion import MODELS_DIR, Motion

SPACE_REPO = "Chetanaa/T2M"
SPACE_REVISION = "5e6d280cddedc63f7693939aecf2ebe51bf66d5f"
SPACE_DIR = MODELS_DIR / "hybrid_mamomask"
SPACE_PACKAGES = ("models", "utils", "common")

CHECKPOINTS = SPACE_DIR / "checkpoints" / "t2m"
VQ_NAME = "rvq_nq6_dc512_nc512_noshare_qdp0.2"
TRANSFORMER_NAME = "hybrid_mamomask_v1"
RESIDUAL_NAME = "res_transformer_v1"
LENGTH_NAME = "length_estimator"

REQUIRED_FILES = (
    SPACE_DIR / "models" / "mask_transformer" / "transformer.py",
    SPACE_DIR / "models" / "vq" / "model.py",
    SPACE_DIR / "common" / "quaternion.py",
    SPACE_DIR / "utils" / "motion_process.py",
    CHECKPOINTS / TRANSFORMER_NAME / "model" / "net_best_fid.tar",
    CHECKPOINTS / RESIDUAL_NAME / "model" / "net_best_fid.tar",
    CHECKPOINTS / LENGTH_NAME / "model" / "finest.tar",
    CHECKPOINTS / VQ_NAME / "model" / "net_best_fid.tar",
    CHECKPOINTS / VQ_NAME / "meta" / "mean.npy",
    CHECKPOINTS / VQ_NAME / "meta" / "std.npy",
)

FPS = 20
FRAMES_PER_TOKEN = 4
MAX_FRAMES = 196
CLIP_VERSION = "ViT-B/32"
CLIP_DIM = 512
# Parent of each of the 22 SMPL body joints
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]


@dataclass
class _Models:
    vq: torch.nn.Module
    transformer: torch.nn.Module
    residual: torch.nn.Module
    length: torch.nn.Module
    mean: np.ndarray
    std: np.ndarray

    def to(self, device: torch.device | str) -> None:
        for module in (self.vq, self.transformer, self.residual, self.length):
            module.to(device)


def _ensure_space() -> None:
    if all(path.exists() for path in REQUIRED_FILES):
        return
    from huggingface_hub import snapshot_download

    print(f"[HybridMaMoMask] Downloading {SPACE_REPO} to {SPACE_DIR} (first use only)", flush=True)
    snapshot_download(
        SPACE_REPO,
        repo_type="space",
        revision=SPACE_REVISION,
        local_dir=SPACE_DIR,
        allow_patterns=["common/*", "models/*", "utils/*", "checkpoints/t2m/*"],
    )


@contextmanager
def _space_imports():
    """Let the Space's code import its own top-level "models", "utils" and "common".

    ComfyUI has packages with such names too, so they are put back afterwards.
    """

    def loaded() -> list[str]:
        return [name for name in sys.modules if name.split(".")[0] in SPACE_PACKAGES]

    hidden = {name: sys.modules.pop(name) for name in loaded()}
    try:
        for name in SPACE_PACKAGES:
            package = types.ModuleType(name)
            package.__path__ = [str(SPACE_DIR / name)]
            sys.modules[name] = package
        yield
    finally:
        for name in loaded():
            del sys.modules[name]
        sys.modules.update(hidden)


def _read_weights(name: str, file: str = "net_best_fid.tar") -> dict:
    return torch.load(CHECKPOINTS / name / "model" / file, map_location="cpu")


@cache
def _load_models() -> _Models:
    _ensure_space()
    device = model_management.get_torch_device()
    print(f"[HybridMaMoMask] Loading models from {SPACE_DIR}", flush=True)
    with _space_imports():
        get_opt = importlib.import_module("utils.get_opt").get_opt
        vq_module = importlib.import_module("models.vq.model")
        transformers = importlib.import_module("models.mask_transformer.transformer")

        vq_options, options, residual_options = (
            get_opt(str(CHECKPOINTS / name / "opt.txt"), device=device)
            for name in (VQ_NAME, TRANSFORMER_NAME, RESIDUAL_NAME)
        )
        for transformer_options in (options, residual_options):
            transformer_options.num_tokens = vq_options.nb_code
            transformer_options.num_quantizers = vq_options.num_quantizers
        options.code_dim = vq_options.code_dim

        vq = vq_module.RVQVAE(
            vq_options,
            vq_options.dim_pose,
            vq_options.nb_code,
            vq_options.code_dim,
            vq_options.output_emb_width,
            vq_options.down_t,
            vq_options.stride_t,
            vq_options.width,
            vq_options.depth,
            vq_options.dilation_growth_rate,
            vq_options.vq_act,
            vq_options.vq_norm,
        )
        vq.load_state_dict(_read_weights(VQ_NAME)["net"])

        def transformer_settings(opt) -> dict:
            return {
                "code_dim": vq_options.code_dim,
                "cond_mode": "text",
                "latent_dim": opt.latent_dim,
                "ff_size": opt.ff_size,
                "num_layers": opt.n_layers,
                "num_heads": opt.n_heads,
                "dropout": opt.dropout,
                "clip_dim": CLIP_DIM,
                "cond_drop_prob": opt.cond_drop_prob,
                "clip_version": CLIP_VERSION,
                "opt": opt,
            }

        # Not strict, because the checkpoints leave out the CLIP weights.
        residual = transformers.ResidualTransformer(
            **transformer_settings(residual_options),
            shared_codebook=vq_options.shared_codebook,
            share_weight=residual_options.share_weight,
        )
        residual.load_state_dict(_read_weights(RESIDUAL_NAME)["res_transformer"], strict=False)
        transformer = transformers.MaskTransformer(**transformer_settings(options))
        transformer.load_state_dict(
            _read_weights(TRANSFORMER_NAME)["t2m_transformer"], strict=False
        )

        length = vq_module.LengthEstimator(CLIP_DIM, 50)
        length.load_state_dict(_read_weights(LENGTH_NAME, "finest.tar")["estimator"])

    return _Models(
        vq.eval(),
        transformer.eval(),
        residual.eval(),
        length.eval(),
        mean=np.load(CHECKPOINTS / VQ_NAME / "meta" / "mean.npy"),
        std=np.load(CHECKPOINTS / VQ_NAME / "meta" / "std.npy"),
    )


def generate_motion(
    text: str,
    seed: int,
    duration_seconds: float,
    timesteps: int,
    cond_scale: float,
    res_cond_scale: float,
    temperature: float,
    topk_filter_thres: float,
    gsample: bool,
) -> Motion:
    """Generate a motion. A duration of 0 lets the model choose the length."""
    text = text.strip()
    if not text:
        raise RuntimeError("Text prompt is required.")
    models = _load_models()
    device = model_management.get_torch_device()
    torch.manual_seed(seed)
    np.random.seed(seed)
    try:
        models.to(device)
        with _space_imports(), torch.no_grad():
            if duration_seconds > 0:
                frames = max(FRAMES_PER_TOKEN, min(int(duration_seconds * FPS), MAX_FRAMES))
                token_count = torch.tensor([frames // FRAMES_PER_TOKEN], device=device)
            else:
                logits = models.length(models.transformer.encode_text([text]))
                token_count = Categorical(logits=logits).sample()
            tokens = models.transformer.generate(
                [text],
                token_count,
                timesteps=timesteps,
                cond_scale=cond_scale,
                temperature=temperature,
                topk_filter_thres=topk_filter_thres,
                gsample=gsample,
            )
            tokens = models.residual.generate(
                tokens, [text], token_count, temperature=temperature, cond_scale=res_cond_scale
            )
            features = models.vq.forward_decoder(tokens)[0].cpu().numpy()
            features = (features * models.std + models.mean).astype(np.float32)
            features = features[: int(token_count) * FRAMES_PER_TOKEN]
            motion_process = importlib.import_module("utils.motion_process")
            positions = motion_process.recover_from_ric(torch.from_numpy(features), len(PARENTS))
    finally:
        models.to("cpu")
    return Motion(text=text, fps=FPS, positions=positions.numpy(), parents=PARENTS)
