"""Generates motions with Kimodo in a process of its own. Started by kimodo.py.

Kimodo pins a transformers version that would break other ComfyUI nodes, and it holds about
17 GB of VRAM, mostly for its text encoder. This process may run in a separate venv, keeps
the model loaded between requests, and exits when idle to free the memory.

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

import numpy as np
import torch

IDLE_SECONDS = int(os.environ.get("KIMODO_IDLE_SECONDS", "900"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DENOISING_STEPS = 100
PATH_GUIDANCE = 2.0


@lru_cache(maxsize=1)
def load_checkpoint(name: str):
    from kimodo import load_model

    started = time.time()
    print(f"[Kimodo worker] Loading {name} on {DEVICE}")
    model = load_model(name, device=DEVICE, default_family="Kimodo")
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
