"""Isolated FBX SDK worker for Kimodo and CAR-T2M motions."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def main() -> int:
    if len(sys.argv) != 4:
        print("usage: fbx_worker.py MOTION_NPZ OUTPUT_FBX STACK_NAME", file=sys.stderr)
        return 2

    motion_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2])
    with np.load(motion_path) as data:
        rotations = np.asarray(data["rotations"], dtype=np.float32)
        translations = np.asarray(data["translations"], dtype=np.float32)
        fps = float(data["fps"][0])

    exporter_path = ROOT / "lib" / "kimodo_fbx_export.py"
    spec = importlib.util.spec_from_file_location("kimodo_fbx_export_worker", exporter_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load FBX exporter: {exporter_path}")
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)

    ok = exporter.write_fbx_with_character(
        template_fbx_path=str(ROOT / "assets" / "boy_Rigging_smplx_tex.fbx"),
        rot_matrices=rotations,
        translations=translations,
        save_path=str(output_path),
        fps=fps,
        scale=100.0,
        stack_name=sys.argv[3],
    )
    if not ok:
        print(f"FBX export failed: {output_path}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    # Avoid FBX SDK finalizers at interpreter shutdown. This process has no
    # state to preserve after the file has been written.
    status = main()
    os._exit(status)
