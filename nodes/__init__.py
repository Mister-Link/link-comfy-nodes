"""Node implementations grouped by domain."""

from .color import (
    AddBackgroundColorNode,
    AnimationMatchShadeColorNode,
    ColorParserNode,
    GetBackgroundColorNode,
    MatchColorsToReferenceNode,
)
from .corridorkey import CorridorKeyKeyer, CorridorKeyModelLoader
from .image import (
    AlignFramesToRootNode,
    AlignSubjectPoseNode,
    AutoCropperNode,
    LoadFolderFilteredNode,
    LoadFolderNode,
    MakeMaskShapeNode,
    MatchBackgroundNode,
    SpriteScaleCalculatorNode,
    SpritesheetBuilderNode,
    StabilizeFramesNode,
    UpscalerTensorrtVramSafe,
)
from .latent import AspectToResolution, SnapToDivisible
from .model import LoadModel
from .motion import TextToMotionT2M
from .pixel_art import PixelArtStudioNode
from .sampling import GlobalSeedNode, KSamplerAdvancedDual
from .save import BatchImageSave, SaveImageSequenceZip
from .text import DropdownSelectNode
from .video import ReplaceAlpha
from .wan import (
    ShiftPoseFramesNode,
    UnshiftPoseFramesNode,
    WANColorAnchor,
    WANInpaintAnchor,
    WANConnectFrames,
    WANFrameCalculatorNode,
    WANLoopBridge,
    WANUnconnectFrames,
    WANUnloopBridge,
)

__all__ = [
    "AddBackgroundColorNode",
    "AlignFramesToRootNode",
    "AlignSubjectPoseNode",
    "AnimationMatchShadeColorNode",
    "AspectToResolution",
    "AutoCropperNode",
    "BatchImageSave",
    "ColorParserNode",
    "CorridorKeyKeyer",
    "CorridorKeyModelLoader",
    "DropdownSelectNode",
    "GetBackgroundColorNode",
    "GlobalSeedNode",
    "KSamplerAdvancedDual",
    "LoadFolderFilteredNode",
    "LoadFolderNode",
    "LoadModel",
    "MakeMaskShapeNode",
    "MatchBackgroundNode",
    "MatchColorsToReferenceNode",
    "PixelArtStudioNode",
    "ReplaceAlpha",
    "SaveImageSequenceZip",
    "ShiftPoseFramesNode",
    "SnapToDivisible",
    "SpriteScaleCalculatorNode",
    "SpritesheetBuilderNode",
    "StabilizeFramesNode",
    "TextToMotionT2M",
    "UnshiftPoseFramesNode",
    "UpscalerTensorrtVramSafe",
    "WANColorAnchor",
    "WANInpaintAnchor",
    "WANConnectFrames",
    "WANFrameCalculatorNode",
    "WANLoopBridge",
    "WANUnconnectFrames",
    "WANUnloopBridge",
]
