"""The MotionStreamer networks, reduced to what generating a motion takes.

Based on https://github.com/zju3dv/MotionStreamer as of June 2026 (MIT, see LICENSE). The
attribute names are those of the published weights.
"""
from __future__ import annotations

import math
from collections.abc import Iterator
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

MAX_LATENTS = 78  # what the transformer was trained for
FRAMES_PER_LATENT = 4
FEATURES = 272  # values that describe one frame
LATENT_SIZE = 16
TEXT_SIZE = 768

WIDTH = 768
HEADS = 12
LAYERS = 12
MLP_WIDTH = 2048
DENOISER_WIDTH = 1792
DENOISER_LAYERS = 9
DENOISING_STEPS = 50
DECODER_WIDTH = 1024


class RMSNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(WIDTH))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-5)


def _add_positions(x: torch.Tensor) -> torch.Tensor:
    """Rotate each pair of values by an angle that grows with the position in the sequence."""
    length, size = x.shape[-2:]
    speeds = 10000.0 ** (-torch.arange(0, size, 2, device=x.device) / size)
    angles = torch.outer(torch.arange(length, device=x.device), speeds)
    pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    return torch.view_as_real(pairs * torch.polar(torch.ones_like(angles), angles)).flatten(-2)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.c_attn = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.c_proj = nn.Linear(WIDTH, WIDTH, bias=False)
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        query, key, value = (
            part.unflatten(-1, (HEADS, -1)).transpose(1, 2) for part in self.c_attn(x).chunk(3, -1)
        )
        query, key = (_add_positions(F.normalize(part, dim=-1)) for part in (query, key))
        x = F.scaled_dot_product_attention(
            query, key, value, is_causal=True, scale=self.scale.item()
        )
        return self.c_proj(x.transpose(1, 2).flatten(-2))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.c_fc1 = nn.Linear(WIDTH, MLP_WIDTH, bias=False)
        self.c_fc2 = nn.Linear(WIDTH, MLP_WIDTH, bias=False)
        self.c_proj = nn.Linear(MLP_WIDTH, WIDTH, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.silu(self.c_fc1(x)) * self.c_fc2(x))


class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.rms_1 = RMSNorm()
        self.attn = Attention()
        self.rms_2 = RMSNorm()
        self.mlp = MLP()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.rms_1(x))
        return x + self.mlp(self.rms_2(x))


class DenoiserBlock(nn.Module):
    def __init__(self):
        super().__init__()
        width = DENOISER_WIDTH
        self.in_ln = nn.LayerNorm(width, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 3 * width))

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.adaLN_modulation(condition).chunk(3, dim=-1)
        return x + gate * self.mlp(self.in_ln(x) * (1 + scale) + shift)


class DenoiserOutput(nn.Module):
    def __init__(self):
        super().__init__()
        width = DENOISER_WIDTH
        self.norm_final = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(width, LATENT_SIZE)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(condition).chunk(2, dim=-1)
        return self.linear(self.norm_final(x) * (1 + scale) + shift)


class Denoiser(nn.Module):
    """Predicts the noise in a latent."""

    STEP_SIZE = 256

    def __init__(self):
        super().__init__()
        width = DENOISER_WIDTH
        steps = self.STEP_SIZE
        step_mlp = nn.Sequential(nn.Linear(steps, width), nn.SiLU(), nn.Linear(width, width))
        self.time_embed = nn.ModuleDict({"mlp": step_mlp})
        self.cond_embed = nn.Linear(WIDTH, width)
        self.input_proj = nn.Linear(LATENT_SIZE, width)
        self.res_blocks = nn.ModuleList(DenoiserBlock() for _ in range(DENOISER_LAYERS))
        self.final_layer = DenoiserOutput()

    def forward(self, latent: torch.Tensor, step: int, condition: torch.Tensor) -> torch.Tensor:
        half = self.STEP_SIZE // 2
        powers = torch.arange(half, device=latent.device) / half
        angles = step * torch.exp(-math.log(10000) * powers)
        step_embedding = self.time_embed["mlp"](torch.cat([angles.cos(), angles.sin()]))
        condition = step_embedding + self.cond_embed(condition)
        x = self.input_proj(latent)
        for block in self.res_blocks:
            x = block(x, condition)
        return self.final_layer(x, condition)


class DenoisingStep(NamedTuple):
    """Factors that turn a noisy latent into the one of the step before."""

    clean_from_latent: float
    clean_from_noise: float
    next_from_clean: float
    next_from_latent: float
    added_noise: float


def _denoising_steps() -> list[DenoisingStep]:
    """DDPM with a cosine schedule, from the cleanest to the noisiest step."""

    def signal_at(time: float) -> float:
        return math.cos((time + 0.008) / 1.008 * math.pi / 2) ** 2

    steps = []
    signal = 1.0
    for step in range(DENOISING_STEPS):
        start, end = step / DENOISING_STEPS, (step + 1) / DENOISING_STEPS
        kept = max(signal_at(end) / signal_at(start), 0.001)
        previous_signal, signal = signal, signal * kept
        steps.append(
            DenoisingStep(
                clean_from_latent=math.sqrt(1 / signal),
                clean_from_noise=math.sqrt(1 / signal - 1),
                next_from_clean=(1 - kept) * math.sqrt(previous_signal) / (1 - signal),
                next_from_latent=(1 - previous_signal) * math.sqrt(kept) / (1 - signal),
                added_noise=math.sqrt((1 - kept) * (1 - previous_signal) / (1 - signal)),
            )
        )
    return steps


class LatentGenerator(nn.Module):
    """Writes a motion one latent at a time, each based on the text and the latents so far."""

    def __init__(self):
        super().__init__()
        self.transformer = nn.ModuleDict(
            {
                "wte": nn.Linear(LATENT_SIZE, WIDTH),
                "cond_embed": nn.Linear(TEXT_SIZE, WIDTH),
                "h": nn.ModuleList(TransformerBlock() for _ in range(LAYERS)),
                "ln_f": RMSNorm(),
            }
        )
        self.out_proj = nn.Linear(WIDTH, WIDTH)
        self.diff_loss = nn.ModuleDict({"net": Denoiser()})
        self.steps = _denoising_steps()

    def _conditions(self, prompts: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        """Return what the denoiser needs to know for the next latent, for each prompt."""
        latents = self.transformer["wte"](latents).expand(len(prompts), -1, -1)
        x = torch.cat([self.transformer["cond_embed"](prompts)[:, None], latents], dim=1)
        for block in self.transformer["h"]:
            x = block(x)
        return self.out_proj(self.transformer["ln_f"](x[:, -1]))

    def generate(
        self,
        text: torch.Tensor,
        negative_text: torch.Tensor,
        length: int,
        guidance: float,
        temperature: float,
        seed: int,
    ) -> Iterator[torch.Tensor]:
        """Yield the latents so far, (1, n, LATENT_SIZE), each time there is a new one."""
        # Noise from the CPU is the same whatever GPU the model runs on.
        random = torch.Generator().manual_seed(seed)

        def noise() -> torch.Tensor:
            return torch.randn(1, LATENT_SIZE, generator=random).to(text.device)

        prompts = torch.stack([text, negative_text])
        latents = text.new_zeros(1, 0, LATENT_SIZE)
        for _ in range(length):
            conditions = self._conditions(prompts, latents)
            latent = noise()
            for index, step in reversed(list(enumerate(self.steps))):
                wanted, unwanted = self.diff_loss["net"](latent.expand(2, -1), index, conditions)
                predicted_noise = unwanted + guidance * (wanted - unwanted)
                clean = step.clean_from_latent * latent - step.clean_from_noise * predicted_noise
                latent = step.next_from_clean * clean + step.next_from_latent * latent
                latent = latent + temperature * step.added_noise * noise()
            latents = torch.cat([latents, latent[None]], dim=1)
            yield latents


class CausalConv(nn.Module):
    """A convolution that only looks back, as the frames that follow don't exist yet."""

    def __init__(self, inputs: int, outputs: int):
        super().__init__()
        self.conv = nn.Conv1d(inputs, outputs, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (2, 0)))


class ResidualBlock(nn.Module):
    def __init__(self, dilation: int):
        super().__init__()
        self.conv1 = nn.Conv1d(DECODER_WIDTH, DECODER_WIDTH, 3, dilation=dilation)
        self.conv2 = nn.Conv1d(DECODER_WIDTH, DECODER_WIDTH, 1)
        self.padding = 2 * dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(F.relu(self.conv1(F.pad(F.relu(x), (self.padding, 0)))))


class ResidualStack(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(*(ResidualBlock(dilation) for dilation in (9, 3, 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class FrameDecoder(nn.Module):
    """Turns each latent into the features of FRAMES_PER_LATENT frames."""

    def __init__(self):
        super().__init__()
        width = DECODER_WIDTH

        def double_length() -> nn.Sequential:
            return nn.Sequential(
                ResidualStack(), nn.Upsample(scale_factor=2), CausalConv(width, width)
            )

        self.decode_proj = nn.Linear(LATENT_SIZE, width)
        layers = nn.Sequential(
            CausalConv(width, width),
            nn.ReLU(),
            double_length(),
            double_length(),
            CausalConv(width, width),
            nn.ReLU(),
            CausalConv(width, FEATURES),
        )
        self.decoder = nn.ModuleDict({"model": layers})

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        return self.decoder["model"](self.decode_proj(latents).mT).mT


class MotionStreamer(nn.Module):
    def __init__(self):
        super().__init__()
        self.generator = LatentGenerator()
        self.decoder = FrameDecoder()
