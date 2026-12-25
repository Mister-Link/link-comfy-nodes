"""Write a motion to an FBX file with Autodesk's FBX SDK.

Run as a script by text_to_motion.py. The SDK can crash while Python shuts down, so it must
not be loaded into ComfyUI itself.
"""
from __future__ import annotations

import os
import sys

import fbx
import numpy as np
from transforms3d.euler import mat2euler

METERS_TO_CM = 100.0

# The 22 SMPL body joints
JOINTS = (
    "Pelvis", "L_Hip", "R_Hip", "Spine1", "L_Knee", "R_Knee", "Spine2", "L_Ankle", "R_Ankle",
    "Spine3", "L_Foot", "R_Foot", "Neck", "L_Collar", "R_Collar", "Head", "L_Shoulder",
    "R_Shoulder", "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist",
)
# The child that each joint's bone points at
BONE_ENDS = (
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, None, None, 15, 16, 17, None, 18, 19, 20, 21, None, None,
)


def _unit(vector: np.ndarray, fallback: tuple[float, float, float]) -> np.ndarray:
    length = np.linalg.norm(vector)
    return vector / length if length > 1e-8 else np.array(fallback)


def _bone_axes(direction: np.ndarray, guide: np.ndarray) -> np.ndarray:
    """Return axes with y along the bone and x as close to the guide as possible."""
    y = _unit(direction, (0.0, 1.0, 0.0))
    side = guide - y * np.dot(guide, y)
    if np.linalg.norm(side) < 1e-6:  # the guide runs along the bone
        other = np.array([0.0, 0.0, 1.0] if abs(y[0]) > 0.9 else [1.0, 0.0, 0.0])
        side = other - y * np.dot(other, y)
    z = np.cross(side, y)
    z /= np.linalg.norm(z)
    return np.column_stack([np.cross(y, z), y, z])


def _joint_axes(positions: np.ndarray, parents: list[int]) -> list[np.ndarray]:
    """Derive the axes of every joint in one frame from the joint positions alone."""
    axes = []
    for joint, (parent, end) in enumerate(zip(parents, BONE_ENDS, strict=True)):
        if parent < 0:
            hips = positions[2] - positions[1]
            guide = _unit(np.cross(hips, positions[3] - positions[0]), (0.0, 0.0, 1.0))
        else:
            guide = axes[parent][:, 2]
        if end is None:
            direction = positions[joint] - positions[parent]
        else:
            direction = positions[end] - positions[joint]
        axes.append(_bone_axes(direction, guide))
    return axes


def _add_animation(scene, stack_name: str):
    stack = fbx.FbxAnimStack.Create(scene, stack_name)
    layer = fbx.FbxAnimLayer.Create(scene, "Base Layer")
    stack.AddMember(layer)
    return layer


def _animate(layer, channel, values: np.ndarray, fps: float) -> None:
    """Key a node's translation or rotation with an (x, y, z) value for every frame."""
    time = fbx.FbxTime()
    constant = fbx.FbxAnimCurveDef.EInterpolationType.eInterpolationConstant
    for axis, axis_values in zip("XYZ", values.T, strict=True):
        curve = channel.GetCurve(layer, axis, True)
        curve.KeyModifyBegin()
        for frame, value in enumerate(axis_values):
            time.SetSecondDouble(frame * (1.0 / fps))
            key = curve.KeyAdd(time)[0]
            curve.KeySetValue(key, float(value))
            curve.KeySetInterpolation(key, constant)
        curve.KeyModifyEnd()


def _to_degrees(rotations: np.ndarray) -> np.ndarray:
    # transforms3d fails on float32 input with numpy 2.
    return np.rad2deg([mat2euler(rotation, "sxyz") for rotation in rotations.astype(np.float64)])


def character_scene(manager, template_path: str, stack_name: str, motion) -> fbx.FbxScene:
    """Load the rigged character and replace its animation with the motion's rotations."""
    scene = fbx.FbxScene.Create(manager, "")
    importer = fbx.FbxImporter.Create(manager, "")
    if not importer.Initialize(template_path, -1, manager.GetIOSettings()):
        raise RuntimeError(f"FBX import failed: {importer.GetStatus().GetErrorString()}")
    importer.Import(scene)
    importer.Destroy()

    stacks = fbx.FbxCriteria.ObjectType(fbx.FbxAnimStack.ClassId)
    for index in reversed(range(scene.GetSrcObjectCount(stacks))):
        scene.GetSrcObject(stacks, index).Destroy()

    layer = _add_animation(scene, stack_name)
    fps = float(motion["fps"])
    for joint, name in enumerate(JOINTS):
        node = scene.FindNodeByName(name)
        _animate(layer, node.LclRotation, _to_degrees(motion["rotations"][:, joint]), fps)
    pelvis = scene.FindNodeByName("Pelvis").LclTranslation
    offset = np.array(list(pelvis.Get())[:3])
    _animate(layer, pelvis, motion["root_positions"] * METERS_TO_CM + offset, fps)
    return scene


def skeleton_scene(manager, stack_name: str, motion) -> fbx.FbxScene:
    """Build a bare skeleton whose bones run exactly between the motion's joint positions.

    On the rigged character, bones would keep the rig's own axes. That looks warped in
    Blender and NLF Studio, which draw the bones from the file's skeleton.
    """
    scene = fbx.FbxScene.Create(manager, "")
    # NLF Studio recognizes the model by this text, even if the file is renamed.
    info = fbx.FbxDocumentInfo.Create(manager, "NLF_Export_Metadata")
    info.mTitle = fbx.FbxString("HybridMaMoMask")
    info.mSubject = fbx.FbxString("NLF_SOURCE=HYBRID_MAMOMASK")
    info.mKeywords = fbx.FbxString("NLF;HybridMaMoMask;HYBRID_MAMOMASK")
    info.mComment = fbx.FbxString("NLF Studio source: HybridMaMoMask")
    scene.SetDocumentInfo(info)

    reference = fbx.FbxNode.Create(scene, "Reference")
    reference.SetNodeAttribute(fbx.FbxNull.Create(scene, "ReferenceNull"))
    scene.GetRootNode().AddChild(reference)

    fps, parents = float(motion["fps"]), motion["parents"].tolist()
    positions = motion["positions"].astype(np.float64) * METERS_TO_CM
    axes = np.array([_joint_axes(frame, parents) for frame in positions])
    layer = _add_animation(scene, stack_name)
    nodes = []
    for joint, (name, parent) in enumerate(zip(JOINTS, parents, strict=True)):
        bone = fbx.FbxSkeleton.Create(scene, name)
        bone.SetSkeletonType(fbx.FbxSkeleton.EType.eLimbNode)
        bone.Size.Set(1.0)
        node = fbx.FbxNode.Create(scene, name)
        node.SetNodeAttribute(bone)
        nodes.append(node)

        translations, rotations = positions[:, joint], axes[:, joint]
        if parent < 0:
            reference.AddChild(node)
        else:
            # FBX wants them relative to the parent.
            nodes[parent].AddChild(node)
            to_parent = axes[:, parent].transpose(0, 2, 1)
            offsets = translations - positions[:, parent]
            translations = (to_parent @ offsets[..., None])[..., 0]
            rotations = to_parent @ rotations
        degrees = _to_degrees(rotations)
        for channel, values in ((node.LclTranslation, translations), (node.LclRotation, degrees)):
            channel.Set(fbx.FbxDouble3(*values[0]))
            _animate(layer, channel, values, fps)
    return scene


def main(motion_path: str, output_path: str, stack_name: str, template_path: str = "") -> None:
    motion = np.load(motion_path)
    manager = fbx.FbxManager.Create()
    settings = fbx.FbxIOSettings.Create(manager, fbx.IOSROOT)
    manager.SetIOSettings(settings)

    if template_path:
        scene = character_scene(manager, template_path, stack_name, motion)
    else:
        scene = skeleton_scene(manager, stack_name, motion)
    time_mode = fbx.FbxTime.ConvertFrameRateToTimeMode(float(motion["fps"]))
    scene.GetGlobalSettings().SetTimeMode(time_mode)

    for option in (fbx.EXP_FBX_EMBEDDED, fbx.EXP_FBX_MATERIAL, fbx.EXP_FBX_TEXTURE):
        settings.SetBoolProp(option, True)
    exporter = fbx.FbxExporter.Create(manager, "")
    if not exporter.Initialize(output_path, -1, settings) or not exporter.Export(scene):
        raise RuntimeError(f"FBX export failed: {exporter.GetStatus().GetErrorString()}")
    exporter.Destroy()


if __name__ == "__main__":
    main(*sys.argv[1:])
    # Skip Python's shutdown, where the SDK can crash.
    os._exit(0)
