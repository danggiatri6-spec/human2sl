"""Second Life Viewer-compatible joint render-data and pivot palette ordering.

This models LLAvatarJointMesh::setupJoint and the pivot packing loop in
LLViewerJointMesh::uploadJointMatrices. It intentionally excludes camera/model
view transforms and GPU buffer transposition.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import NDArray

from human2sl.core.skeleton_engine import BentoSkeleton
from human2sl.core.viewer_skinning import _base_skeleton_ancestor, _total_skin_offset
from human2sl.logging_config import ValidationError


@dataclass(frozen=True)
class ViewerJointRenderEntry:
    """One entry in LLPolyMesh::mJointRenderData."""

    bone_name: str
    skin_joint_name: str | None


@dataclass(frozen=True)
class ViewerJointPalette:
    """CPU-side palette in the exact render-data traversal order."""

    entries: tuple[ViewerJointRenderEntry, ...]
    world_matrices: NDArray[np.float64]
    skin_offsets: NDArray[np.float64]
    pivot_rotated_matrices: NDArray[np.float64]


def _viewer_base_ancestor(skeleton: BentoSkeleton, joint_name: str) -> str:
    joint = skeleton.bones[joint_name]
    ancestor_name = joint.parent
    if ancestor_name is None:
        raise ValidationError(
            f"Skin joint '{joint_name}' has no parent; Viewer base ancestor is undefined."
        )
    while True:
        ancestor = skeleton.bones[ancestor_name]
        if ancestor.parent is None or ancestor.support == "base":
            return ancestor_name
        ancestor_name = ancestor.parent


def build_viewer_joint_palette(
    skeleton: BentoSkeleton,
    mesh_joint_names: Iterable[str],
    *,
    max_joints: int = 110,
) -> ViewerJointPalette:
    """Build Viewer render entries, pivot slots, and pivot-corrected matrices.

    Mesh joint names are treated as a set of requested influences. Viewer
    discovers their render entries by depth-first traversal of the avatar
    skeleton, inserting a base-skeleton ancestor entry when the previous
    render entry is not that ancestor. A null skin-joint entry resets the
    parent's pivot-upload state exactly as the Viewer upload loop does.
    """
    if max_joints <= 0:
        raise ValidationError("max_joints must be positive.")
    skeleton.validate_hierarchy()
    skeleton.recompute_global_transforms()

    requested = list(mesh_joint_names)
    if len(requested) != len(set(requested)):
        raise ValidationError("Mesh joint names contain duplicates.")
    missing = [name for name in requested if name not in skeleton.bones]
    if missing:
        raise ValidationError(f"Mesh references missing skeleton joints: {missing[:8]}")
    for name in requested:
        if skeleton.bones[name].parent is None:
            raise ValidationError(f"Root bone '{name}' cannot be a mesh skin joint.")

    requested_set = set(requested)
    entries: list[ViewerJointRenderEntry] = []
    # Mirrors setupJoint(): depth-first skeleton traversal, not mesh-name order.
    for bone in skeleton.traverse_preorder():
        if bone.name not in requested_set:
            continue
        ancestor_name = _viewer_base_ancestor(skeleton, bone.name)
        if not entries or entries[-1].bone_name != ancestor_name:
            entries.append(ViewerJointRenderEntry(ancestor_name, None))
        entries.append(ViewerJointRenderEntry(bone.name, bone.name))

    if not entries:
        raise ValidationError("No valid mesh skin joints were found.")
    if len(entries) > max_joints:
        raise ValidationError(
            f"Viewer joint palette requires {len(entries)} entries; limit is {max_joints}."
        )

    # Mirrors uploadJointMatrices(): a null entry clears last_pivot_uploaded.
    pivot_slots: list[NDArray[np.float64]] = []
    last_pivot_uploaded = False
    matrices: list[NDArray[np.float64]] = []
    for entry in entries:
        bone = skeleton.bones[entry.bone_name]
        world = np.asarray(bone.global_transform, dtype=np.float64).copy()
        if world.shape != (4, 4) or not np.all(np.isfinite(world)):
            raise ValidationError(f"Bone '{bone.name}' has an invalid world matrix.")
        matrices.append(world)

        if entry.skin_joint_name is None:
            last_pivot_uploaded = False
            continue

        if not last_pivot_uploaded:
            parent_ancestor = _viewer_base_ancestor(skeleton, entry.skin_joint_name)
            pivot_slots.append(-_total_skin_offset(skeleton, parent_ancestor))
        pivot_slots.append(-_total_skin_offset(skeleton, entry.skin_joint_name))
        last_pivot_uploaded = True

    if len(pivot_slots) != len(matrices):
        raise ValidationError(
            "Viewer pivot/matrix slot mismatch: "
            f"{len(pivot_slots)} pivots for {len(matrices)} render entries."
        )

    corrected = np.stack(matrices, axis=0)
    offsets = np.stack(pivot_slots, axis=0)
    for index in range(len(corrected)):
        corrected[index, :3, 3] += corrected[index, :3, :3] @ offsets[index]

    return ViewerJointPalette(
        entries=tuple(entries),
        world_matrices=np.stack(matrices, axis=0),
        skin_offsets=offsets,
        pivot_rotated_matrices=corrected,
    )
