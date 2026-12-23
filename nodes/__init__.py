"""Node implementations grouped by domain."""

from .color import (
    ApplyPaletteNode,
    ColorParserNode,
    FarthestColorNode,
    AnimationMatchShadeColorNode,
    MatchColorsToReferenceNode,
)
from .image import (
    AddImageToBatchNode,
    AlignFramesToRootNode,
    AlignSubjectPoseNode,
    AutoCropperNode,
    CropByBBoxNode,
    ImagePixelateNode,
    ImageRotatorNode,
    LoadFolderAnchorNode,
    LoadFolderFilteredNode,
    LoadFolderNode,
    GetBackgroundColorNode,
    MatchBackgroundNode,
    ResizeImageAndMaskBySideNode,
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
from .pixel_art.node import ConvertToPixelArt
from .pixel_art.studio import PixelArtStudioNode
from .preview import (
    FastImagePreviewNode,
    ImageCompareNode,
    PreviewImageAlpha,
    SpritesheetPreviewNode,
)
from .sampling import KSamplerAdvancedDual
from .save import BatchImageSave, SaveFolderAsZip, SaveImageSequenceZip
from .text import AdvancedStringConcat, DropdownSelectNode, PreviewAsMarkdown, StringToListNode
from .video import (
    AverageMaskRegionSizeNode,
    ReplaceAlpha,
)
from .wan import (
    NativeWanPoseStrength,
    SCAILMaskedDecode,
    SCAILMaskedLatent,
    ShiftPoseFramesNode,
    ShiftImageBatchNode,
    UnshiftPoseFramesNode,
    WANFrameCalculatorNode,
    WANFramesToAddAndCut,
    WANConnectFrames,
    WANLoopFrames,
    WANUnloopFrames,
    WANLoopBridge,
    WANUnloopBridge,
    WANUnconnectFrames,
)

__all__ = [
    "AddImageToBatchNode",
    "AlignFramesToRootNode",
    "AlignSubjectPoseNode",
    "ApplyPaletteNode",
    "ShiftPoseFramesNode",
    "AdvancedStringConcat",
    "AverageMaskRegionSizeNode",
    "DropdownSelectNode",
    "AspectToResolution",
    "SnapToDivisible",
    "TextToMotionT2M",
    "AutoCropperNode",
    "BatchImageSave",
    "ColorParserNode",
    "ConvertToPixelArt",
    "CropByBBoxNode",
    "FarthestColorNode",
    "FastImagePreviewNode",
    "ImageCompareNode",
    "ImagePixelateNode",
    "ImageRotatorNode",
    "KSamplerAdvancedDual",
    "LoadFolderAnchorNode",
    "GetBackgroundColorNode",
    "MatchBackgroundNode",
    "LoadFolderFilteredNode",
    "LoadFolderNode",
    "LoadModel",
    "NativeWanPoseStrength",
    "SCAILMaskedDecode",
    "SCAILMaskedLatent",
    "PreviewAsMarkdown",
    "StringToListNode",
    "PreviewImageAlpha",
    "ReplaceAlpha",
    "ResizeImageAndMaskBySideNode",
    "SpriteScaleCalculatorNode",
    "SaveFolderAsZip",
    "SaveImageSequenceZip",
    "SpritesheetBuilderNode",
    "StabilizeFramesNode",
    "UpscalerTensorrtVramSafe",
    "SpritesheetPreviewNode",
    "ShiftImageBatchNode",
    "UnshiftPoseFramesNode",
    "WANFrameCalculatorNode",
    "WANFramesToAddAndCut",
    "WANConnectFrames",
    "WANLoopFrames",
    "WANUnloopFrames",
    "WANLoopBridge",
    "WANUnloopBridge",
    "WANUnconnectFrames",
]
