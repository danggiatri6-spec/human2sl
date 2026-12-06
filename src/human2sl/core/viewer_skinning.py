"""Reference implementation of the Second Life Viewer skin-joint pivot preparation.

This module mirrors the source-level preparation in LLAvatarJointMesh /
LLSkinJoint. It deliberately exposes pivot offsets separately from the final
render palette because Viewer palette ordering and shader upload are handled
by the mesh render-data traversal.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable

import numpy as np
from numpy.typing import NDArray

from human2sl.core.coordinate_engine import CoordinateSystem
from human2sl.core.skeleton_engine import BentoSkeleton
from human2sl.logging_config import ValidationError


@dataclass(frozen=True)
class ViewerSkinJointTransform:
    """One Viewer skin-joint entry before palette ordering / shader upload."""

    joint_name: str
    world_matrix: NDArray[np.float64]
    root_to_joint_skin_offset: NDArray[np.float64]
    root_to_parent_joint_skin_offset: NDArray[np.float64]
    pivot_corrected_matrix: NDArray[np.float64]
    base_skeleton_ancestor: str | None


def _total_skin_offset(skeleton: BentoSkeleton, bone_name: str) -> NDArray[np.float64]:
    """Equivalent to LLAvatarJointMesh::totalSkinOffset()."""
    result = np.zeros(3, dtype=np.float64)
    current = skeleton.bones[bone_name]
    while current is not None:
        if current.support == "base":
            result += np.asarray(current.pivot, dtype=np.float64)
        current = skeleton.bones[current.parent] if current.parent else None
    return result


def _base_skeleton_ancestor(skeleton: BentoSkeleton, bone_name: str) -> str | None:
    """Equivalent to getBaseSkeletonAncestor() used for parent skin offsets."""
    current = skeleton.bones[bone_name]
    ancestor_name = current.parent
    while ancestor_name is not None:
        ancestor = skeleton.bones[ancestor_name]
        if ancestor.parent is None or ancestor.support == "base":
            break
        ancestor_name = ancestor.parent
    return ancestor_name


def build_viewer_skin_joint_transforms(
    skeleton: BentoSkeleton,
    joint_names: Iterable[str],
) -> Dict[str, ViewerSkinJointTransform]:
    """Build Viewer-equivalent world/pivot transforms for named skin joints.

    Matrices use the project's column-vector convention (translation in [:3, 3]).
    The Viewer source rotates each pivot vector by the joint's 3x3 world rotation
    and then adds that vector to the joint matrix translation. This function
    mirrors that operation without guessing the mesh palette's render-data order.
    """
    if skeleton.coordinate_system != CoordinateSystem.SL_Z_UP:
        raise ValidationError("Viewer skin transforms require an SL_Z_UP skeleton.")
    skeleton.validate_hierarchy()
    skeleton.recompute_global_transforms()

    result: Dict[str, ViewerSkinJointTransform] = {}
    for name in joint_names:
        if name not in skeleton.bones:
            raise ValidationError(f"Skin joint '{name}' is missing from the skeleton.")
        bone = skeleton.bones[name]
        world = np.asarray(bone.global_transform, dtype=np.float64).copy()
        if world.shape != (4, 4) or not np.all(np.isfinite(world)):
            raise ValidationError(f"Bone '{name}' has an invalid world transform.")

        root_to_joint = -_total_skin_offset(skeleton, name)
        parent_ancestor = _base_skeleton_ancestor(skeleton, name)
        root_to_parent = (
            -_total_skin_offset(skeleton, parent_ancestor)
            if parent_ancestor is not None else np.zeros(3, dtype=np.float64)
        )

        corrected = world.copy()
        corrected[:3, 3] += world[:3, :3] @ root_to_joint
        result[name] = ViewerSkinJointTransform(
            joint_name=name,
            world_matrix=world,
            root_to_joint_skin_offset=root_to_joint,
            root_to_parent_joint_skin_offset=root_to_parent,
            pivot_corrected_matrix=corrected,
            base_skeleton_ancestor=parent_ancestor,
        )
    return result
