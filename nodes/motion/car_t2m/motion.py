"""CAR-T2M motion-generation building blocks."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import clip

from . import gpt as gpt_model, vqvae
from .constraints_xz import XZConstraintList, collate_xz_constraints
from .controller import TrajController
from .kimodo.skeleton.registry import build_skeleton
from .velocity_utils import recompose_body_with_path, skeleton_parents_np


@dataclass
class DecoupledAssets:
    device: torch.device
    body_args: dict
    clip_model: torch.nn.Module
    gpt: torch.nn.Module
    vq: torch.nn.Module
    ctrl: torch.nn.Module
    mean: np.ndarray
    std: np.ndarray
    active: np.ndarray
    fill: np.ndarray
    parents: np.ndarray

    @property
    def unit_length(self) -> int:
        return 2 ** int(self.body_args["down_t"])

    @property
    def block_size(self) -> int:
        return int(self.body_args["block_size"])

    @property
    def num_vq(self) -> int:
        return int(self.body_args["nb_code"])


def _load_ckpt(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except TypeError:
        return torch.load(path, map_location="cpu", weights_only=False)


def _namespace_from_dict(d: dict) -> SimpleNamespace:
    return SimpleNamespace(**d)


def load_controller(ckpt_path: Path, device: torch.device):
    ckpt = _load_ckpt(ckpt_path)
    args = ckpt["args"]
    model = TrajController(
        W=args["W"],
        hidden=args["hidden"],
        layers=args["layers"],
        speed_max=args.get("speed_max", 0.12),
        turn_max_rad=math.radians(args.get("turn_max_deg", 12.0)),
        use_exhausted_flag=(args.get("post_constraint", "none") != "none"),
        use_caption=args.get("use_caption", False),
        arrive_r=args.get("wp_arrive_radius", 0.0),
        predict_yaw0=not args.get("no_yaw0_head", False),
        heading_abs=args.get("heading_abs", False),
    )

    # Be tolerant to old/new controller output-width differences.
    current = model.state_dict()
    for name, value in ckpt["model"].items():
        if name not in current:
            continue
        target = current[name]
        if target.shape == value.shape:
            target.copy_(value)
        else:
            slices = tuple(slice(0, min(a, b)) for a, b in zip(target.shape, value.shape))
            target[slices].copy_(value[slices])
    model.load_state_dict(current, strict=True)
    return model.to(device), args


def load_assets(
    body_ckpt: Path,
    vq_ckpt: Path,
    ctrl_ckpt: Path,
    stats_dir: Path,
    device: torch.device,
) -> DecoupledAssets:
    body_ck = _load_ckpt(body_ckpt)
    body_args = dict(body_ck["args"])

    clip_model, _ = clip.load("ViT-B/32", device=device, jit=False)
    clip.model.convert_weights(clip_model)
    clip_model.eval()

    gpt = gpt_model.Text2Motion_Transformer(
        num_vq=body_args["nb_code"],
        embed_dim=body_args["embed_dim_gpt"],
        clip_dim=body_args["clip_dim"],
        block_size=body_args["block_size"],
        num_layers=body_args["num_layers"],
        n_head=body_args["n_head_gpt"],
        drop_out_rate=body_args["drop_out_rate"],
        fc_rate=body_args["ff_rate"],
    )
    gpt.load_state_dict(body_ck["trans"], strict=True)
    gpt.eval().to(device)

    vq_ck = _load_ckpt(vq_ckpt)
    vq_args = _namespace_from_dict(vq_ck["args"])
    vq = vqvae.HumanVQVAE(
        vq_args,
        vq_args.nb_code,
        vq_args.code_dim,
        vq_args.output_emb_width,
        vq_args.down_t,
        vq_args.stride_t,
        vq_args.width,
        vq_args.depth,
        vq_args.dilation_growth_rate,
    )
    vq.load_state_dict(vq_ck["net"], strict=True)
    vq.eval().to(device)

    ctrl, _ = load_controller(str(ctrl_ckpt), device)
    ctrl.eval()

    return DecoupledAssets(
        device=device,
        body_args=body_args,
        clip_model=clip_model,
        gpt=gpt,
        vq=vq,
        ctrl=ctrl,
        mean=np.load(stats_dir / "Mean.npy").astype(np.float32),
        std=np.load(stats_dir / "Std.npy").astype(np.float32),
        active=np.load(stats_dir / "ActiveDims.npy"),
        fill=np.load(stats_dir / "ConstFill.npy"),
        parents=skeleton_parents_np(build_skeleton(30)),
    )


@torch.no_grad()
def encode_prompt(assets: DecoupledAssets, prompt: str) -> torch.Tensor:
    tokens = clip.tokenize([prompt], truncate=True).to(assets.device)
    return assets.clip_model.encode_text(tokens).float()


@torch.no_grad()
def sample_body_tokens(
    assets: DecoupledAssets,
    text_feature: torch.Tensor,
    total_tokens: int,
    *,
    prefix: torch.Tensor | None = None,
    temperature: float = 0.0,
) -> torch.Tensor:
    """Generate body GPT tokens with sliding-window context."""
    tokens = None if prefix is None else prefix.clone().to(assets.device)
    target_len = int(total_tokens)
    if target_len <= 0:
        raise ValueError("total_tokens must be positive")

    while tokens is None or tokens.shape[1] < target_len:
        if tokens is None:
            model_input = []
        elif tokens.shape[1] < assets.block_size:
            model_input = tokens
        else:
            model_input = tokens[:, -(assets.block_size - 1):]

        logits = assets.gpt.forward(model_input, text_feature)[:, -1, :].clone()
        logits[:, assets.num_vq] = float("-inf")  # never EOS

        if temperature <= 0:
            next_token = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        tokens = next_token if tokens is None else torch.cat(
            [tokens, next_token], dim=1,
        )

    return tokens


@torch.no_grad()
def decode_body_tokens(assets: DecoupledAssets, tokens: torch.Tensor) -> np.ndarray:
    safe_tokens = tokens.clamp(0, assets.num_vq - 1)
    feats310 = assets.vq.forward_decoder(safe_tokens).squeeze(0).cpu().numpy()
    return (feats310 * assets.std + assets.mean).astype(np.float32)


def _collate_xz(points, device: torch.device, T: int):
    if points:
        frames = np.array([int(f) for f, _ in points], dtype=np.int64)
        xz = np.stack([np.asarray(v, dtype=np.float32) for _, v in points], axis=0)
        keep = frames < T
        constraints = XZConstraintList(frames[keep], xz[keep])
        batch = collate_xz_constraints([constraints], device=device)
        return batch["frames"], batch["xz"], batch["key_padding_mask"]

    frames = torch.zeros(1, 1, dtype=torch.long, device=device)
    xz = torch.zeros(1, 1, 2, dtype=torch.float32, device=device)
    pad = torch.ones(1, 1, dtype=torch.bool, device=device)
    return frames, xz, pad


def _initial_heading(points, device: torch.device):
    if len(points) < 2:
        return None
    a = np.asarray(points[0][1], dtype=np.float32)
    b = np.asarray(points[1][1], dtype=np.float32)
    delta = b - a
    if float(np.linalg.norm(delta)) < 1e-6:
        return None
    return torch.tensor([math.atan2(float(delta[1]), float(delta[0]))], device=device)


@torch.no_grad()
def controller_path(
    assets: DecoupledAssets,
    text_feature: torch.Tensor,
    points,
    T: int,
):
    frames, xz, pad = _collate_xz(points, assets.device, T)
    padded_frame = 10 * T
    waypoint_frames = torch.where(pad, torch.full_like(frames, padded_frame), frames).long()
    gt0 = torch.zeros(frames.shape[0], T, 2, device=assets.device)

    P, aux = assets.ctrl.rollout(
        gt0,
        xz.float(),
        waypoint_frames,
        T,
        ss_gt_prob=0.0,
        cap_feat=text_feature,
        init_head=_initial_heading(points, assets.device),
        still_clamp=True,
    )
    path = P[0].cpu().numpy().astype(np.float32)
    head = aux["head"][0].cpu().numpy().astype(np.float32)
    return path, head


def recompose_with_controller(
    assets: DecoupledAssets,
    body310: np.ndarray,
    path_xz: np.ndarray,
    heading: np.ndarray,
) -> np.ndarray:
    T = min(body310.shape[0], path_xz.shape[0], heading.shape[0])
    return recompose_body_with_path(
        body310[:T],
        assets.active,
        assets.fill,
        assets.parents,
        path_xz[:T],
        heading=heading[:T],
    )
