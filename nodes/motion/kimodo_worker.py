"""Generates motions with Kimodo in a process of its own. Started by kimodo.py.

Kimodo pins a transformers version that would break other ComfyUI nodes, and it holds about
17 GB of VRAM, mostly for its text encoder. This process may run in a separate venv, keeps
the model loaded between requests, and exits when idle to free the memory.

On a card with less memory, the text encoder is read from disk one layer at a time instead.
That takes 2 to 3 GB of VRAM in total and hardly any RAM, but some seconds for every new text.

Requests and replies are JSON objects on stdin and stdout, one per line.
"""
from __future__ import annotations

import json
import os
import select
import sys
import time
import traceback
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

IDLE_SECONDS = int(os.environ.get("KIMODO_IDLE_SECONDS", "900"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DENOISING_STEPS = 100
PATH_GUIDANCE = 2.0
VRAM_FOR_WHOLE_ENCODER = 20e9  # bytes


class _DiskWeights:
    """Llama's weights with the LLM2Vec adapters added, read from disk when asked for."""

    def __init__(self, llama: Path, adapters: list[Path]):
        from safetensors import safe_open

        shard_of = json.loads((llama / "model.safetensors.index.json").read_text())["weight_map"]
        # The files are memory-mapped, so opening them costs no memory.
        shards = {name: safe_open(llama / name, "pt") for name in set(shard_of.values())}
        self.files = {weight: shards[name] for weight, name in shard_of.items()}
        self.adapters = []
        for folder in adapters:
            config = json.loads((folder / "adapter_config.json").read_text())
            file = safe_open(folder / "adapter_model.safetensors", "pt")
            self.adapters.append((file, set(file.keys()), config["lora_alpha"] / config["r"]))

    def read(self, name: str) -> torch.Tensor:
        """Read a weight, e.g. "layers.0.mlp.up_proj", in the full precision Kimodo prefers."""
        key = f"model.{name}.weight"
        weight = self.files[key].get_tensor(key).to(DEVICE).float()
        for file, keys, scale in self.adapters:
            prefix = f"base_model.model.{name}"
            if f"{prefix}.lora_A.weight" in keys:
                down = file.get_tensor(f"{prefix}.lora_A.weight").to(DEVICE).float()
                up = file.get_tensor(f"{prefix}.lora_B.weight").to(DEVICE).float()
                weight.addmm_(up, down, alpha=scale)
        return weight


class _DiskEmbedding(torch.nn.Module):
    def __init__(self, weights: _DiskWeights):
        super().__init__()
        key = "model.embed_tokens.weight"
        self.table = weights.files[key].get_tensor(key)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.table[tokens.cpu()].to(tokens.device).float()


def _stream(module: torch.nn.Module, prefix: str, weights: _DiskWeights) -> None:
    """Make the module read its weights right before it runs and drop them right after."""
    owners = {
        name: owner for name, owner in module.named_modules() if "weight" in owner._parameters
    }

    def load(*_):
        for name, owner in owners.items():
            weight = weights.read(f"{prefix}.{name}" if name else prefix)
            owner.weight = torch.nn.Parameter(weight, requires_grad=False)

    def drop(*_):
        for owner in owners.values():
            owner.weight = torch.nn.Parameter(torch.empty(0), requires_grad=False)

    drop()
    module.register_forward_pre_hook(load)
    module.register_forward_hook(drop)


def streamed_text_encoder():
    """Build Kimodo's text encoder without loading it. Gives the same result as the original."""
    from kimodo.model.llm2vec import LLM2Vec
    from kimodo.model.llm2vec.models.bidirectional_llama import LlamaBiModel
    from kimodo.model.load_model import TEXT_ENCODER_PRESETS
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    preset = TEXT_ENCODER_PRESETS["llm2vec"]["kwargs"]
    folder = Path(os.environ["TEXT_ENCODERS_DIR"])
    adapters = [folder / preset[f"{kind}_model_name_or_path"] for kind in ("base", "peft")]
    # kimodo.py has pointed the adapter to our copy of Llama.
    adapter_config = json.loads((adapters[0] / "adapter_config.json").read_text())
    llama = Path(adapter_config["base_model_name_or_path"])

    config = AutoConfig.from_pretrained(adapters[0])
    config._attn_implementation = "sdpa"
    config._name_or_path = json.loads((adapters[0] / "config.json").read_text())["_name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(adapters[0])
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    weights = _DiskWeights(llama, adapters)
    with torch.device("meta"):  # don't allocate 32 GB
        model = LlamaBiModel(config)
    model.rotary_emb = LlamaRotaryEmbedding(config=config)
    model.embed_tokens = _DiskEmbedding(weights)
    for index, layer in enumerate(model.layers):
        _stream(layer, f"layers.{index}", weights)
    _stream(model.norm, "norm", weights)

    options_path = adapters[1] / "llm2vec_config.json"
    options = json.loads(options_path.read_text()) if options_path.exists() else {}
    encoder = LLM2Vec(model=model, tokenizer=tokenizer, **options).to(DEVICE).eval()

    @lru_cache(maxsize=64)  # so another seed for the same text doesn't read everything again
    def encode(text: str) -> torch.Tensor:
        started = time.time()
        with torch.no_grad():
            features = encoder.encode([text], batch_size=1, show_progress_bar=False, device=DEVICE)
        print(f"[Kimodo worker] Read the text in {time.time() - started:.1f}s")
        return torch.as_tensor(features).to(DEVICE)

    def encode_all(texts: list[str]) -> tuple[torch.Tensor, list[int]]:
        return torch.stack([encode(text) for text in texts]), [1] * len(texts)

    return encode_all


@lru_cache(maxsize=1)
def load_checkpoint(name: str):
    from kimodo import load_model

    started = time.time()
    print(f"[Kimodo worker] Loading {name} on {DEVICE}")
    fits = DEVICE == "cuda" and torch.cuda.mem_get_info()[1] >= VRAM_FOR_WHOLE_ENCODER
    text_encoder = None if fits else streamed_text_encoder()
    model = load_model(name, device=DEVICE, default_family="Kimodo", text_encoder=text_encoder)
    print(f"[Kimodo worker] Loaded in {time.time() - started:.1f}s")
    return model


def path_constraints(model, path: list, frame_count: int) -> list:
    """Make the character pass the (x, z) points of the path at evenly spaced frames."""
    from kimodo.constraints import Root2DConstraintSet

    if not path:
        return []
    last = frame_count - 1
    # A short motion can have several points in one frame; the last of them counts.
    points = {round(i / (len(path) - 1) * last): point for i, point in enumerate(path)}
    frames = torch.tensor(list(points))
    positions = torch.tensor(list(points.values()), dtype=torch.float32, device=DEVICE)
    return [Root2DConstraintSet(model.skeleton, frames, positions)]


def generate(request: dict) -> dict:
    from kimodo.skeleton.registry import build_skeleton
    from kimodo.tools import seed_everything

    model = load_checkpoint(request["checkpoint"])
    frame_count = max(8, round(request["duration"] * model.fps))
    constraints = path_constraints(model, request["path"], frame_count)
    seed_everything(request["seed"])
    with torch.no_grad():
        output = model(
            request["text"],
            frame_count,
            num_denoising_steps=DENOISING_STEPS,
            constraint_lst=constraints,
            cfg_weight=[request["text_guidance"], PATH_GUIDANCE],
            num_samples=1,
            return_numpy=True,
            post_processing=True,
            progress_bar=lambda steps, *_, **__: steps,
        )

    def first_sample(name: str) -> np.ndarray:
        values = np.asarray(output[name], dtype=np.float32)
        return values[0] if len(values) == 1 else values

    # Kimodo adds relaxed hands, which makes 77 joints. The FBX character has no fingers,
    # so keep the 30 joints of the body.
    body = build_skeleton(30)
    names = list(body.bone_order_names)
    parent_names = dict(body.bone_order_names_with_parents)
    positions, rotations = first_sample("posed_joints"), first_sample("global_rot_mats")
    if positions.shape[1] == len(body.somaskel77.bone_order_names):
        joints = body.get_skel_slice(body.somaskel77)
        positions, rotations = positions[:, joints], rotations[:, joints]
    elif positions.shape[1] != len(names):
        raise RuntimeError(f"Unexpected joint count from Kimodo: {positions.shape[1]}")

    np.savez(
        request["output_path"],
        positions=positions,
        rotations=rotations,
        root_positions=first_sample("root_positions"),
        parents=[names.index(parent_names[n]) if parent_names[n] else -1 for n in names],
    )
    return {"fps": float(model.fps)}


def main() -> None:
    # Kimodo prints to stdout too, so keep that apart from the replies.
    replies, sys.stdout = sys.stdout, sys.stderr

    def send(reply: dict) -> None:
        print(json.dumps(reply), file=replies, flush=True)

    send({"ready": True})
    while select.select([sys.stdin], [], [], IDLE_SECONDS)[0]:
        line = sys.stdin.readline()
        if not line:  # ComfyUI has exited
            return
        try:
            send(generate(json.loads(line)))
        except Exception as error:
            traceback.print_exc()
            send({"error": f"{type(error).__name__}: {error}"})
    print("[Kimodo worker] Idle, exiting to free VRAM")


if __name__ == "__main__":
    main()
