"""ComfyUI entry point: lists the nodes and starts the bundled Model-Downloader."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from .nodes import (
    AddBackgroundColorNode,
    AlignFramesToRootNode,
    AlignSubjectPoseNode,
    AnimationMatchShadeColorNode,
    AspectToResolution,
    AutoCropperNode,
    BatchImageSave,
    ColorParserNode,
    CorridorKeyKeyer,
    CorridorKeyModelLoader,
    DropdownSelectNode,
    GetBackgroundColorNode,
    GlobalSeedNode,
    KSamplerAdvancedDual,
    LoadFolderFilteredNode,
    LoadFolderNode,
    LoadModel,
    MakeMaskShapeNode,
    MatchBackgroundNode,
    MatchColorsToReferenceNode,
    PixelArtStudioNode,
    ReplaceAlpha,
    SaveImageSequenceZip,
    ShiftPoseFramesNode,
    SnapToDivisible,
    SpriteScaleCalculatorNode,
    SpritesheetBuilderNode,
    StabilizeFramesNode,
    TextToMotionT2M,
    UnshiftPoseFramesNode,
    UpscalerTensorrtVramSafe,
    WANColorAnchor,
    WANInpaintAnchor,
    WANConnectFrames,
    WANFrameCalculatorNode,
    WANLoopBridge,
    WANUnconnectFrames,
    WANUnloopBridge,
)

NODE_CLASS_MAPPINGS = {
    "Load Folder": LoadFolderNode,
    "Load Folder by Type": LoadFolderFilteredNode,
    "Load Model": LoadModel,
    "Align Frames to Root": AlignFramesToRootNode,
    "Align Subject & Pose": AlignSubjectPoseNode,
    "Text to Motion (T2M)": TextToMotionT2M,
    "AspectToResolution": AspectToResolution,
    "Snap to Divisible": SnapToDivisible,
    "Hex or 24 Bit Color": ColorParserNode,
    "Get Background Color": GetBackgroundColorNode,
    "Add Background Color": AddBackgroundColorNode,
    "Match Colors to Reference": MatchColorsToReferenceNode,
    "Animation Match Shade & Color": AnimationMatchShadeColorNode,
    "Shift Pose Frames": ShiftPoseFramesNode,
    "WAN Frame Calculator": WANFrameCalculatorNode,
    "Global Seed": GlobalSeedNode,
    "KSampler Advanced (Dual Output)": KSamplerAdvancedDual,
    "Match Background": MatchBackgroundNode,
    "CKL_ModelLoader": CorridorKeyModelLoader,
    "CKL_Keyer": CorridorKeyKeyer,
    "Sprite Scale Calculator": SpriteScaleCalculatorNode,
    "Spritesheet Builder": SpritesheetBuilderNode,
    "Stabilize Frames": StabilizeFramesNode,
    "ReplaceAlpha": ReplaceAlpha,
    "Pixel Art Studio": PixelArtStudioNode,
    "BatchImageSave": BatchImageSave,
    "Dropdown Select": DropdownSelectNode,
    "Save To Zip": SaveImageSequenceZip,
    "Auto Cropper": AutoCropperNode,
    "Make Mask Shape": MakeMaskShapeNode,
    "Unshift Pose Frames": UnshiftPoseFramesNode,
    "Upscale (TensorRT)": UpscalerTensorrtVramSafe,
    "WAN Connect Frames": WANConnectFrames,
    "WAN Color Anchor": WANColorAnchor,
    "WAN Inpaint Anchor": WANInpaintAnchor,
    "WAN Loop Bridge": WANLoopBridge,
    "WAN Unloop Bridge": WANUnloopBridge,
    "WAN Unconnect Frames": WANUnconnectFrames,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Load Folder": "Load Folder",
    "Load Folder by Type": "Load Folder by Type",
    "Load Model": "Load Model",
    "Align Frames to Root": "Align Frames to Root",
    "Align Subject & Pose": "Align Subject & Pose",
    "Text to Motion (T2M)": "Text to Motion (T2M)",
    "AspectToResolution": "AspectToResolution",
    "Snap to Divisible": "Snap to Divisible",
    "Hex or 24 Bit Color": "Convert Color Format",
    "Get Background Color": "Get Background Color",
    "Add Background Color": "Add Background Color",
    "Match Colors to Reference": "Match Colors to Reference",
    "Animation Match Shade & Color": "Animation Match Shade & Color",
    "Shift Pose Frames": "Shift Pose Frames",
    "WAN Frame Calculator": "WAN Frame Calculator",
    "Global Seed": "Global Seed",
    "KSampler Advanced (Dual Output)": "KSampler Advanced (Dual Output)",
    "Sprite Scale Calculator": "Sprite Scale Calculator",
    "Spritesheet Builder": "Spritesheet Builder",
    "Stabilize Frames": "Stabilize Frames",
    "ReplaceAlpha": "Replace Alpha",
    "Pixel Art Studio": "Pixel Art Studio",
    "BatchImageSave": "Batch Image Save",
    "Dropdown Select": "Dropdown Select",
    "Save To Zip": "Save to ZIP",
    "Auto Cropper": "Auto Cropper",
    "Make Mask Shape": "Make Mask Shape",
    "Match Background": "Match Background",
    "CKL_ModelLoader": "CorridorKey (Luminia) Model Loader",
    "CKL_Keyer": "CorridorKey (Luminia) Keyer",
    "Unshift Pose Frames": "Unshift Pose Frames",
    "Upscale (TensorRT)": "Upscale (TensorRT)",
    "WAN Color Anchor": "WAN Color Anchor",
    "WAN Inpaint Anchor": "WAN Inpaint Anchor",
    "WAN Connect Frames": "WAN Connect Frames",
    "WAN Unconnect Frames": "WAN Unconnect Frames",
}

WEB_DIRECTORY = "./web"


def _load_model_downloader() -> None:
    # Its folder name has a dash, so a normal import doesn't work.
    path = Path(__file__).parent / "Model-Downloader" / "__init__.py"
    if not path.exists():
        return
    try:
        spec = spec_from_file_location("link_comfy_nodes.model_downloader", path)
        spec.loader.exec_module(module_from_spec(spec))
    except Exception as error:
        print(f"Failed to load Model-Downloader: {error}")


_load_model_downloader()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
