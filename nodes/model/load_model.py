from __future__ import annotations

from contextlib import contextmanager

import torch

import comfy.model_base
import comfy.model_management as model_management
import comfy.sd
import comfy.utils
import folder_paths

FP8_OPTIONS = {
    "fp8_e4m3fn": {"dtype": torch.float8_e4m3fn},
    "fp8_e4m3fn_fast": {"dtype": torch.float8_e4m3fn, "fp8_optimizations": True},
    "fp8_e5m2": {"dtype": torch.float8_e5m2},
}


@contextmanager
def _keep_loaded_tensors():
    """Make ComfyUI use the loaded tensors as the model's weights instead of copying them.

    ComfyUI only does this itself when dynamic VRAM is on, and has no option for it.
    """
    original = comfy.model_base.BaseModel.load_model_weights

    def load_model_weights(self, sd, unet_prefix="", assign=False):
        # Quantized weights need ComfyUI's own conversion.
        assign = assign or self.model_config.quant_config is None
        return original(self, sd, unet_prefix, assign=assign)

    comfy.model_base.BaseModel.load_model_weights = load_model_weights
    try:
        yield
    finally:
        comfy.model_base.BaseModel.load_model_weights = original


def _resident_gpu() -> torch.device | None:
    """Return the GPU if models stay on it permanently (--highvram), else None."""
    device = model_management.get_torch_device()
    if model_management.is_device_cpu(device) or device != model_management.unet_offload_device():
        return None
    return device


def load_without_copy(model_path: str, disable_dynamic: bool = False):
    """Load a diffusion model in its native precision without a second copy of its weights."""
    model_options = {}
    is_safetensors = model_path.lower().endswith((".safetensors", ".sft"))
    gpu = _resident_gpu() if is_safetensors else None
    if gpu is not None:
        # The weights are read straight onto the GPU. Building the model "offloaded" on
        # the CPU stops ComfyUI from moving its empty weights there first.
        model_options["offload_device"] = torch.device("cpu")

    state_dict, metadata = comfy.utils.load_torch_file(
        model_path, device=gpu, return_metadata=True
    )
    with _keep_loaded_tensors():
        patcher = comfy.sd.load_diffusion_model_state_dict(
            state_dict,
            model_options=model_options,
            metadata=metadata,
            disable_dynamic=disable_dynamic,
        )
    if patcher is None:
        raise RuntimeError(f"ERROR: Could not detect model type of: {model_path}")

    if gpu is not None:
        patcher.offload_device = patcher.model.device = gpu
    # ComfyUI calls this to reload the model, e.g. for TorchCompileModel.
    patcher.cached_patcher_init = (load_without_copy, (model_path,))
    return patcher


class LoadModel:
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "loaders"
    DESCRIPTION = (
        "Loads a diffusion model with a zero-copy native-weight path. "
        "Explicit FP8 weight choices use ComfyUI's standard conversion path."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_name": (
                    folder_paths.get_filename_list("diffusion_models"),
                    {"tooltip": "The diffusion model to load."},
                ),
                "weight_dtype": (["default", *FP8_OPTIONS],),
            },
        }

    def load(self, model_name: str, weight_dtype: str):
        model_path = folder_paths.get_full_path_or_raise("diffusion_models", model_name)
        if weight_dtype == "default":
            return (load_without_copy(model_path),)
        options = dict(FP8_OPTIONS[weight_dtype])
        return (comfy.sd.load_diffusion_model(model_path, model_options=options),)
