"""Kimodo generation worker.

Runs inside the separate Kimodo venv (kimodo pins transformers==5.1.0, which
would break other ComfyUI nodes). The ComfyUI node talks to this process over
stdin/stdout, one JSON object per line. The model stays loaded between
requests; the process exits by itself after KIMODO_IDLE_SECONDS of inactivity
to give the VRAM back (~17 GB, mostly the Llama-3-8B text encoder).
"""

from __future__ import annotations

import json
import os
import select
import sys
import time
import traceback

os.environ.setdefault("TEXT_ENCODER_MODE", "local")
os.environ.setdefault("LOCAL_CACHE", "True")

_OUT = sys.stdout
sys.stdout = sys.stderr  # library prints must not corrupt the JSON channel

import numpy as np  # noqa: E402
import torch  # noqa: E402

IDLE_SECONDS = int(os.environ.get("KIMODO_IDLE_SECONDS", "900"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_model = None
_model_name = None


def send(obj: dict) -> None:
    _OUT.write(json.dumps(obj) + "\n")
    _OUT.flush()


def get_model(name: str):
    global _model, _model_name
    if _model is not None and _model_name == name:
        return _model
    from kimodo import load_model

    _model = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    t0 = time.time()
    print(f"[Kimodo worker] loading {name} on {DEVICE}", flush=True)
    _model = load_model(name, device=DEVICE, default_family="Kimodo")
    _model_name = name
    print(f"[Kimodo worker] loaded in {time.time() - t0:.1f}s (fps={_model.fps})", flush=True)
    return _model


def _squeeze(v):
    v = np.asarray(v)
    return v[0] if v.ndim > 0 and v.shape[0] == 1 else v


def generate(req: dict) -> dict:
    from kimodo.constraints import Root2DConstraintSet
    from kimodo.skeleton.registry import build_skeleton
    from kimodo.tools import seed_everything

    model = get_model(req["model"])
    fps = float(model.fps)
    num_frames = max(8, int(round(float(req["duration"]) * fps)))

    constraints = []
    waypoints = req.get("waypoints") or []
    if waypoints:
        frames = sorted({min(num_frames - 1, int(round(f * (num_frames - 1)))) for f, _, _ in waypoints})
        by_frame = {min(num_frames - 1, int(round(f * (num_frames - 1)))): (x, z) for f, x, z in waypoints}
        constraints.append(
            Root2DConstraintSet(
                model.skeleton,
                torch.tensor(frames),
                torch.tensor([by_frame[f] for f in frames], dtype=torch.float32, device=DEVICE),
            )
        )

    seed_everything(int(req["seed"]))
    with torch.no_grad():
        out = model(
            req["prompt"],
            num_frames,
            num_denoising_steps=int(req["steps"]),
            constraint_lst=constraints,
            cfg_weight=[float(req["cfg_text"]), float(req["cfg_constraint"])],
            num_samples=1,
            return_numpy=True,
            post_processing=bool(req["postprocess"]),
            progress_bar=lambda it, *a, **k: it,
        )
    out = {k: _squeeze(v) for k, v in out.items() if hasattr(v, "shape")}

    # Reduce to the 30-joint SOMA body (drops finger joints): this is the
    # model's native skeleton and the one the FBX rig mapping expects.
    # The model returns the 77-joint SOMA skeleton (relaxed hands added); pick
    # the 30 body joints by name.
    skel30 = build_skeleton(30)
    n_out = int(out["posed_joints"].shape[-2])
    if n_out == len(skel30.bone_order_names):
        idx = list(range(n_out))
    elif n_out == len(skel30.somaskel77.bone_order_names):
        idx = skel30.get_skel_slice(skel30.somaskel77)
    else:
        raise RuntimeError(f"Unexpected joint count from Kimodo: {n_out}")
    names = list(skel30.bone_order_names)
    parent_names = dict(skel30.bone_order_names_with_parents)
    parents = [names.index(parent_names[n]) if parent_names[n] else -1 for n in names]

    path = req["out"]
    np.savez(
        path,
        posed_joints=out["posed_joints"][:, idx].astype(np.float32),
        global_rot_mats=out["global_rot_mats"][:, idx].astype(np.float32),
        root_positions=out["root_positions"].astype(np.float32),
        foot_contacts=out.get("foot_contacts", np.zeros((num_frames, 4))).astype(np.float32),
        parents=np.asarray(parents, dtype=np.int64),
        fps=np.asarray([fps], dtype=np.float32),
    )
    return {"ok": True, "path": path, "frames": num_frames, "fps": fps}


def main() -> int:
    send({"ready": True, "pid": os.getpid()})
    last = time.time()
    while True:
        remaining = IDLE_SECONDS - (time.time() - last)
        if remaining <= 0:
            print("[Kimodo worker] idle timeout, exiting to free VRAM", flush=True)
            return 0
        ready, _, _ = select.select([sys.stdin], [], [], remaining)
        if not ready:
            continue
        line = sys.stdin.readline()
        if not line:
            return 0
        line = line.strip()
        if not line:
            continue
        last = time.time()
        try:
            req = json.loads(line)
            if req.get("cmd") == "quit":
                send({"ok": True})
                return 0
            if req.get("cmd") == "ping":
                send({"ok": True, "loaded": _model_name})
                continue
            send(generate(req))
        except Exception as exc:  # report, keep serving
            traceback.print_exc()
            send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        last = time.time()


if __name__ == "__main__":
    sys.exit(main())
