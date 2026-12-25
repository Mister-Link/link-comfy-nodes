"""Node implementations grouped by domain."""

from .color import (
    ColorParserNode,
    AnimationMatchShadeColorNode,
    MatchColorsToReferenceNode,
)
from .image import (
    AlignFramesToRootNode,
    AlignSubjectPoseNode,
    AutoCropperNode,
    LoadFolderAnchorNode,
    LoadFolderFilteredNode,
    LoadFolderNode,
    MatchBackgroundNode,
    SpriteScaleCalculatorNode,
    SpritesheetBuilderNode,
    StabilizeFramesNode,
    UpscalerTensorrtVramSafe,
)
from .latent import AspectToResolution, SnapToDivisible
from .model import LoadModel
from .motion import (
    TextToMotionT2M,
)
from .pixel_art.studio import PixelArtStudioNode
from .sampling import KSamplerAdvancedDual
from .save import BatchImageSave, SaveImageSequenceZip
from .text import DropdownSelectNode
from .video import (
    ReplaceAlpha,
)
from .wan import (
    ShiftPoseFramesNode,
    UnshiftPoseFramesNode,
    WANFrameCalculatorNode,
    WANConnectFrames,
    WANLoopBridge,
    WANUnloopBridge,
    WANUnconnectFrames,
)

__all__ = [
    "AlignFramesToRootNode",
    "AlignSubjectPoseNode",
    "ShiftPoseFramesNode",
    "DropdownSelectNode",
    "AspectToResolution",
    "SnapToDivisible",
    "TextToMotionT2M",
    "AutoCropperNode",
    "BatchImageSave",
    "ColorParserNode",
    "KSamplerAdvancedDual",
    "LoadFolderAnchorNode",
    "MatchBackgroundNode",
    "LoadFolderFilteredNode",
    "LoadFolderNode",
    "LoadModel",
    "ReplaceAlpha",
    "SpriteScaleCalculatorNode",
    "SaveImageSequenceZip",
    "SpritesheetBuilderNode",
    "StabilizeFramesNode",
    "UpscalerTensorrtVramSafe",
    "UnshiftPoseFramesNode",
    "WANFrameCalculatorNode",
    "WANConnectFrames",
    "WANLoopBridge",
    "WANUnloopBridge",
    "WANUnconnectFrames",
]
