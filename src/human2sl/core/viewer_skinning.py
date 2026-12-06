"""Second Life classic avatar (LLM) skinning matrix reconstruction.

This ports the data flow of LLAvatarJointMesh/LLSkinJoint without importing
Viewer code. It keeps the LLM mesh-node transform separate from the joint palette.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray
from human2sl.core.models import MeshData
from human2sl.core.skeleton_engine import BentoBone, BentoSkeleton
from human2sl.logging_config import ValidationError


@dataclass(frozen=True)
class ViewerSkinningPaletteEntry:
    palette_index: int
    bone_name: str
    matrix: NDArray[np.float32]
    pivot_kind: str
    pivot_local: tuple[float, float, float]


def total_skin_offset(skeleton: BentoSkeleton, bone_name: str | None) -> NDArray[np.float64]:
    total = np.zeros(3, dtype=np.float64)
    current = skeleton.bones.get(bone_name) if bone_name else None
    while current is not None:
        if current.support == "base":
            total += np.asarray(current.pivot, dtype=np.float64)
        current = skeleton.bones.get(current.parent) if current.parent else None
    return total


def base_skeleton_ancestor(skeleton: BentoSkeleton, bone: BentoBone) -> BentoBone:
    ancestor = skeleton.bones.get(bone.parent) if bone.parent else None
    while ancestor is not None and ancestor.parent is not None and ancestor.support != "base":
        ancestor = skeleton.bones.get(ancestor.parent) if ancestor.parent else None
    return ancestor if ancestor is not None else bone


def _matrix_with_viewer_pivot(world: NDArray[np.float64], pivot: NDArray[np.float64]) -> NDArray[np.float32]:
    result = np.asarray(world, dtype=np.float64).copy()
    result[:3, 3] += result[:3, :3] @ np.asarray(pivot, dtype=np.float64)
    return result.astype(np.float32)


def build_classic_viewer_skinning_palette(
    skeleton: BentoSkeleton, skin_joint_names: list[str]
) -> list[ViewerSkinningPaletteEntry]:
    """Reconstruct classic LLM joint render entries and their pivot-corrected matrices."""
    skeleton.validate_hierarchy()
    skeleton.recompute_global_transforms()
    missing = sorted(set(skin_joint_names) - set(skeleton.bones))
    if missing:
        raise ValidationError(f"LLM skin palette references missing skeleton joints: {missing}")
    entries: list[ViewerSkinningPaletteEntry] = []
    for bone in skeleton.traverse_preorder():
        occurrences = sum(1 for name in skin_joint_names if name == bone.name)
        for _ in range(occurrences):
            ancestor = base_skeleton_ancestor(skeleton, bone)
            if not entries or entries[-1].bone_name != ancestor.name:
                parent_pivot = -total_skin_offset(skeleton, ancestor.name)
                entries.append(ViewerSkinningPaletteEntry(
                    palette_index=len(entries), bone_name=ancestor.name,
                    matrix=_matrix_with_viewer_pivot(
                        np.asarray(ancestor.global_transform, dtype=np.float64), parent_pivot
                    ),
                    pivot_kind="root_to_parent_joint_skin_offset",
                    pivot_local=tuple(float(v) for v in parent_pivot),
                ))
            child_pivot = -total_skin_offset(skeleton, bone.name)
            entries.append(ViewerSkinningPaletteEntry(
                palette_index=len(entries), bone_name=bone.name,
                matrix=_matrix_with_viewer_pivot(
                    np.asarray(bone.global_transform, dtype=np.float64), child_pivot
                ),
                pivot_kind="root_to_joint_skin_offset",
                pivot_local=tuple(float(v) for v in child_pivot),
            ))
    return entries


def transform_llm_mesh_positions(mesh: MeshData) -> NDArray[np.float32]:
    """Apply the mesh position/rotation/scale installed by Viewer setMesh()."""
    mesh.validate()
    positions = np.asarray(mesh.positions, dtype=np.float64)
    transform = np.asarray(mesh.object_transform, dtype=np.float64)
    return (positions @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)
