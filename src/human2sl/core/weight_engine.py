"""Weight Engine: SL Bento vertex weight calculation, normalization, and 4-influence enforcement."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from numpy.typing import NDArray

from human2sl.core.models import MeshData, WeightData
from human2sl.core.skeleton_engine import BentoSkeleton
from human2sl.core.skeleton_mapping import SkeletonMappingResult
from human2sl.logging_config import ValidationError
from human2sl.specs.sl_spec import SL_MAX_BONE_INFLUENCES, SL_MAX_JOINTS_PER_MESH_OBJECT


def normalize_weights(weights: WeightData) -> WeightData:
    """Normalize per-vertex bone weights so each vertex sums to 1.0."""
    w = weights.vertex_bone_weights.astype(np.float32, copy=True)
    sums = w.sum(axis=1, keepdims=True)
    safe_sums = np.where(sums > 1e-8, sums, 1.0)
    w = w / safe_sums
    return WeightData(
        bone_names=list(weights.bone_names),
        vertex_bone_indices=weights.vertex_bone_indices.copy(),
        vertex_bone_weights=w,
    )


def compute_bento_weights(
    mesh: MeshData,
    skeleton: BentoSkeleton,
    max_influences: int = SL_MAX_BONE_INFLUENCES,
    mapped_only: bool = True,
) -> WeightData:
    """Compute smooth inverse-distance skinning weights from mesh vertices to SL Bento bones."""
    mesh.validate()
    if max_influences < 1 or max_influences > SL_MAX_BONE_INFLUENCES:
        raise ValidationError(f"max_influences must be in [1, {SL_MAX_BONE_INFLUENCES}]")

    candidate_bones = [
        b
        for b in skeleton.traverse_preorder()
        if (not mapped_only or b.mapping_status != "unmappable")
    ]
    if not candidate_bones:
        candidate_bones = list(skeleton.bones.values())
    if not candidate_bones:
        raise ValidationError("Skeleton has no bones for weight calculation.")

    bone_names = [b.name for b in candidate_bones]
    # Use bone midpoint (head + 0.5 * end) or world_position for distance weighting
    bone_centers = np.array([b.world_position for b in candidate_bones], dtype=np.float32)  # (B, 3)

    v_pos = mesh.positions  # (V, 3)
    dists = np.linalg.norm(v_pos[:, None, :] - bone_centers[None, :, :], axis=2)  # (V, B)

    k = min(max_influences, len(bone_names))
    top_idx = np.argpartition(dists, k - 1, axis=1)[:, :k].astype(np.int32)
    top_dists = np.take_along_axis(dists, top_idx, axis=1)

    # Smooth Gaussian/inverse-distance falloff
    raw_w = 1.0 / np.maximum(top_dists ** 2, 1e-5)
    raw_w = raw_w / raw_w.sum(axis=1, keepdims=True)

    weights = WeightData(
        bone_names=bone_names,
        vertex_bone_indices=top_idx,
        vertex_bone_weights=raw_w.astype(np.float32),
    )
    validate_weights_for_sl(weights)
    return weights


def validate_weights_for_sl(weights: WeightData) -> None:
    """Verify per-vertex influence count <= SL_MAX_BONE_INFLUENCES and normalized sums."""
    if weights.vertex_bone_indices.ndim != 2 or weights.vertex_bone_weights.ndim != 2:
        raise ValidationError("Weight arrays must be 2D (V, K).")
    if weights.vertex_bone_indices.shape != weights.vertex_bone_weights.shape:
        raise ValidationError("vertex_bone_indices and vertex_bone_weights shapes must match.")

    if not weights.bone_names:
        raise ValidationError("Weight data has no bone names.")
    if len(set(weights.bone_names)) != len(weights.bone_names):
        raise ValidationError("Weight data contains duplicate bone names.")

    k = weights.vertex_bone_indices.shape[1]
    if k < 1:
        raise ValidationError("Each vertex must have at least one bone influence.")
    if k > SL_MAX_BONE_INFLUENCES:
        raise ValidationError(
            f"Vertex influence count {k} exceeds Second Life limit {SL_MAX_BONE_INFLUENCES}."
        )
    if not np.issubdtype(weights.vertex_bone_indices.dtype, np.integer):
        raise ValidationError("Bone influence indices must use an integer dtype.")
    if np.any(weights.vertex_bone_indices < 0) or np.any(weights.vertex_bone_indices >= len(weights.bone_names)):
        raise ValidationError("Bone influence index is outside the bone_names array.")
    if not np.all(np.isfinite(weights.vertex_bone_weights)):
        raise ValidationError("Bone weights contain NaN or infinite values.")
    if np.any(weights.vertex_bone_weights < 0.0):
        raise ValidationError("Bone weights cannot be negative.")

    sums = weights.vertex_bone_weights.sum(axis=1)
    if not np.allclose(sums, 1.0, atol=1e-3):
        raise ValidationError("Vertex weights are not normalized to 1.0.")


def compute_mapped_bento_weights(
    mesh: MeshData,
    mapping: SkeletonMappingResult,
    max_influences: int = SL_MAX_BONE_INFLUENCES,
) -> WeightData:
    """Compute target-space SL Bento weights using only successfully mapped bones.

    The input mesh must already be in SL coordinates and normalized to the SL
    target pose. This routine does not deform source geometry or transfer
    MakeHuman's original per-vertex weights.
    """
    if mapping.mapped_count <= 0:
        raise ValidationError("Cannot compute mapped Bento weights: mapping has no mapped bones.")
    if mapping.unmapped_count + mapping.mapped_count != mapping.sl_skeleton.bone_count:
        raise ValidationError("Skeleton mapping counts do not match target skeleton bone count.")
    return compute_bento_weights(
        mesh,
        mapping.sl_skeleton,
        max_influences=max_influences,
        mapped_only=True,
    )



def compact_weight_palette(
    weights: WeightData,
    max_joints: int = SL_MAX_JOINTS_PER_MESH_OBJECT,
    required_bone_names: Tuple[str, ...] = (),
) -> tuple[WeightData, Dict[int, int]]:
    """Compact positive influences and append explicitly required Viewer rig joints.

    The returned mapping maps original bone indices to compact palette indices.
    Used bones retain their original stable order; required-but-unused bones are
    appended in the supplied order. Zero-weight slots referencing removed bones
    are redirected to index 0. No positive influence is dropped or altered.
    Meshes exceeding max_joints are rejected, never truncated.
    """
    if weights.vertex_bone_weights.ndim == 2 and not np.any(weights.vertex_bone_weights > 0.0):
        raise ValidationError("Cannot compact an empty skin palette with no positive influences.")
    validate_weights_for_sl(weights)
    if max_joints < 1:
        raise ValidationError("max_joints must be positive.")

    used_indices = sorted({
        int(index)
        for index in weights.vertex_bone_indices[weights.vertex_bone_weights > 0.0]
    })
    if not used_indices:
        raise ValidationError("Cannot compact an empty skin palette with no positive influences.")
    if len(set(required_bone_names)) != len(required_bone_names) or any(not name for name in required_bone_names):
        raise ValidationError("Required Viewer bone names must be non-empty and unique.")

    compact_names = [weights.bone_names[index] for index in used_indices]
    for name in required_bone_names:
        if name not in compact_names:
            compact_names.append(name)
    if len(compact_names) > max_joints:
        raise ValidationError(
            f"Mesh palette needs {len(compact_names)} joints including required Viewer rig bones; "
            f"limit is {max_joints}. Split the mesh or revise the rig; weights were not truncated."
        )

    name_to_new = {name: index for index, name in enumerate(compact_names)}
    old_to_new = {old_index: name_to_new[weights.bone_names[old_index]] for old_index in used_indices}
    compact_indices = np.zeros_like(weights.vertex_bone_indices, dtype=np.int32)
    for old_index, bone_name in enumerate(weights.bone_names):
        if bone_name in name_to_new:
            compact_indices[weights.vertex_bone_indices == old_index] = name_to_new[bone_name]

    compact = WeightData(
        bone_names=compact_names,
        vertex_bone_indices=compact_indices,
        vertex_bone_weights=weights.vertex_bone_weights.copy(),
    )
    validate_weights_for_sl(compact)
    if len(compact.bone_names) != len(set(compact.bone_names)):
        raise ValidationError("Compacted palette contains duplicate joint names.")
    return compact, old_to_new
