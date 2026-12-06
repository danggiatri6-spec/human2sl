"""Second Life Viewer-compatible joint render-data and pivot palette ordering.

Models LLAvatarJointMesh::setupJoint and LLViewerJointMesh::uploadJointMatrices.
The 110 limit applies to skin joint names in the mesh object, not to helper
render entries inserted for parent-pivot transforms.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import NDArray

from human2sl.core.skeleton_engine import BentoSkeleton
from human2sl.core.viewer_skinning import _total_skin_offset
from human2sl.logging_config import ValidationError
from human2sl.specs.sl_spec import SL_MAX_JOINTS_PER_MESH_OBJECT


VIEWER_AVATAR_ROOT_ENTRY = "__viewer_avatar_root__"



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


def _viewer_base_ancestor(skeleton: BentoSkeleton, joint_name: str) -> str | None:
    """Return Viewer base ancestor; None denotes the Viewer-owned mRoot."""
    joint = skeleton.bones[joint_name]
    ancestor_name = joint.parent
    if ancestor_name is None:
        return None
    while True:
        ancestor = skeleton.bones[ancestor_name]
        if ancestor.parent is None or ancestor.support == "base":
            return ancestor_name
        ancestor_name = ancestor.parent


def build_viewer_joint_palette(
    skeleton: BentoSkeleton,
    mesh_joint_names: Iterable[str],
    *,
    max_skin_joints: int = SL_MAX_JOINTS_PER_MESH_OBJECT,
) -> ViewerJointPalette:
    """Build Viewer render entries, pivot slots, and pivot-corrected matrices.

    Viewer discovers render entries by depth-first avatar-skeleton traversal,
    inserting a base-skeleton ancestor when the previous entry is not that
    ancestor. Null skin-joint entries reset the pivot-upload state. The
    max_skin_joints guard applies to the source mesh's distinct joint names;
    helper ancestor render entries are not counted as skin joints.
    """
    if max_skin_joints <= 0:
        raise ValidationError("max_skin_joints must be positive.")
    skeleton.validate_hierarchy()
    skeleton.recompute_global_transforms()

    requested = list(mesh_joint_names)
    if len(requested) != len(set(requested)):
        raise ValidationError("Mesh joint names contain duplicates.")
    if len(requested) > max_skin_joints:
        raise ValidationError(
            f"Mesh uses {len(requested)} skin joints; limit is {max_skin_joints}."
        )
    missing = [name for name in requested if name not in skeleton.bones]
    if missing:
        raise ValidationError(f"Mesh references missing skeleton joints: {missing[:8]}")
    for name in requested:
        if skeleton.bones[name].parent is None:
            raise ValidationError(f"Root bone '{name}' cannot be a mesh skin joint.")

    requested_set = set(requested)
    entries: list[ViewerJointRenderEntry] = []
    for bone in skeleton.traverse_preorder():
        if bone.name not in requested_set:
            continue
        ancestor_name = _viewer_base_ancestor(skeleton, bone.name)
        render_ancestor = ancestor_name if ancestor_name is not None else VIEWER_AVATAR_ROOT_ENTRY
        if not entries or entries[-1].bone_name != render_ancestor:
            entries.append(ViewerJointRenderEntry(render_ancestor, None))
        entries.append(ViewerJointRenderEntry(bone.name, bone.name))

    if not entries:
        raise ValidationError("No valid mesh skin joints were found.")

    pivot_slots: list[NDArray[np.float64]] = []
    last_pivot_uploaded = False
    matrices: list[NDArray[np.float64]] = []
    for entry in entries:
        if entry.bone_name == VIEWER_AVATAR_ROOT_ENTRY:
            # LLAvatarAppearance owns an mRoot above the XML skeleton root.
            # It is not a Bento bone and has identity transform in avatar space.
            world = np.eye(4, dtype=np.float64)
        else:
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
            parent_offset = (
                np.zeros(3, dtype=np.float64)
                if parent_ancestor is None
                else -_total_skin_offset(skeleton, parent_ancestor)
            )
            pivot_slots.append(parent_offset)
        pivot_slots.append(-_total_skin_offset(skeleton, entry.skin_joint_name))
        last_pivot_uploaded = True

    if len(pivot_slots) != len(matrices):
        raise ValidationError(
            "Viewer pivot/matrix slot mismatch: "
            f"{len(pivot_slots)} pivots for {len(matrices)} render entries."
        )

    world_matrices = np.stack(matrices, axis=0)
    offsets = np.stack(pivot_slots, axis=0)
    corrected = world_matrices.copy()
    for index in range(len(corrected)):
        corrected[index, :3, 3] += corrected[index, :3, :3] @ offsets[index]

    return ViewerJointPalette(
        entries=tuple(entries),
        world_matrices=world_matrices,
        skin_offsets=offsets,
        pivot_rotated_matrices=corrected,
    )
