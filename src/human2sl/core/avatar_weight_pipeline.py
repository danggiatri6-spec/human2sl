"""Provenance-preserving MakeHuman-to-Bento weight transfer for exported regions.

The exported region mesh retains source_vertex_indices through splitting and UV
relayout. When a matching MakeHuman .mhw file is supplied, this module uses that
exact vertex provenance to move sparse source weights onto the final exported
mesh, then resolves known source-bone fan-outs against Bento bind-space geometry.

No inverse-distance or synthetic weights are generated here. Missing source
weights and unresolved fan-outs remain visible in the returned diagnostics.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from human2sl.core.geometric_bento_weights import (
    GeometricBentoWeightResult,
    transfer_projected_weights_to_bento_geometrically,
)
from human2sl.core.models import MeshData
from human2sl.core.skeleton_engine import BentoSkeleton
from human2sl.core.skeleton_mapping import SkeletonMappingResult
from human2sl.core.weight_transfer import MakeHumanWeights
from human2sl.logging_config import ValidationError


# Surface-to-rig centerline tolerances calibrated from the pinned MakeHuman/SL
# reference meshes. Limbs retain the conservative 0.10 m default.
DEFAULT_FANOUT_DISTANCE_GATES_M = {
    "head": 0.13,
    "spine01": 0.30,
    "jaw": 0.20,
    "pelvis.L": 0.25,
    "pelvis.R": 0.25,
    "upperleg02.L": 0.30,
    "upperleg02.R": 0.30,
    "lowerleg02.L": 0.20,
    "lowerleg02.R": 0.20,
}


@dataclass
class RegionWeightTransferResult:
    """Final exported weights plus provenance and fan-out diagnostics."""

    resolution: GeometricBentoWeightResult
    source_vertex_count: int
    mapped_mesh_vertices: int
    unmapped_mesh_vertices: int
    source_weighted_mesh_vertices: int
    mesh_vertices_without_source_weight: int

    @property
    def weights(self):
        return self.resolution.weights


def remap_makehuman_weights_by_provenance(
    source_weights: MakeHumanWeights,
    target_mesh: MeshData,
) -> tuple[MakeHumanWeights, dict[str, int]]:
    """Remap original MHW vertex IDs onto a split/relayout mesh without guessing.

    target_mesh.source_vertex_indices must contain original source OBJ vertex
    indices. Every target vertex must have a unique, in-range provenance ID.
    """
    target_mesh.validate()
    if target_mesh.source_vertex_indices is None:
        raise ValidationError(
            "Cannot transfer MakeHuman weights: exported mesh has no source_vertex_indices provenance."
        )
    source_ids = np.asarray(target_mesh.source_vertex_indices, dtype=np.int64)
    if source_ids.shape != (target_mesh.vertex_count,):
        raise ValidationError("Mesh source_vertex_indices must contain one ID per exported vertex.")
    if np.any(source_ids < 0) or np.any(source_ids >= source_weights.vertex_count):
        raise ValidationError(
            "Exported mesh provenance contains source vertex IDs outside the MHW vertex domain."
        )
    if np.unique(source_ids).size != source_ids.size:
        raise ValidationError(
            "Exported mesh provenance contains duplicate source vertex IDs; refusing ambiguous weight assignment."
        )

    source_to_target = np.full(source_weights.vertex_count, -1, dtype=np.int32)
    source_to_target[source_ids] = np.arange(target_mesh.vertex_count, dtype=np.int32)
    groups: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    weighted_mesh_vertices = np.zeros(target_mesh.vertex_count, dtype=bool)
    source_assignment_count = 0

    for name, (indices_raw, values_raw) in source_weights.groups.items():
        indices = np.asarray(indices_raw, dtype=np.int64)
        values = np.asarray(values_raw, dtype=np.float32)
        if indices.ndim != 1 or values.shape != indices.shape:
            raise ValidationError(f"MakeHuman group '{name}' has inconsistent sparse arrays.")
        if np.any(indices < 0) or np.any(indices >= source_weights.vertex_count):
            raise ValidationError(f"MakeHuman group '{name}' references an out-of-range source vertex.")
        local = source_to_target[indices]
        keep = local >= 0
        local_indices = local[keep].astype(np.int32)
        local_values = values[keep].astype(np.float32)
        groups[name] = (local_indices, local_values)
        if local_indices.size:
            weighted_mesh_vertices[local_indices] = True
            source_assignment_count += int(local_indices.size)

    remapped = MakeHumanWeights(
        groups=groups,
        vertex_count=target_mesh.vertex_count,
        metadata=dict(source_weights.metadata),
    )
    report = {
        "source_vertex_count": int(source_weights.vertex_count),
        "mesh_vertex_count": int(target_mesh.vertex_count),
        "mapped_mesh_vertices": int(target_mesh.vertex_count),
        "unmapped_mesh_vertices": 0,
        "source_weighted_mesh_vertices": int(np.count_nonzero(weighted_mesh_vertices)),
        "mesh_vertices_without_source_weight": int(
            target_mesh.vertex_count - np.count_nonzero(weighted_mesh_vertices)
        ),
        "source_assignment_count": source_assignment_count,
    }
    return remapped, report


def transfer_region_weights_from_makehuman(
    source_weights: MakeHumanWeights,
    target_mesh: MeshData,
    mapping: SkeletonMappingResult,
    target_skeleton: BentoSkeleton,
    *,
    strict_fanout: bool = False,
    max_segment_distance_m: float = 0.10,
    distance_temperature_m: float = 0.012,
    min_dominant_probability: float = 0.60,
    max_segment_distance_by_group_m: dict[str, float] | None = None,
) -> RegionWeightTransferResult:
    """Transfer authentic MHW assignments to a final split/UV-relayout region.

    This is a same-source-topology transfer: source_vertex_indices is the
    authoritative correspondence, so weights stay attached to the exact
    original vertices even after head/body splitting and UV seam relayout.
    """
    remapped, provenance = remap_makehuman_weights_by_provenance(source_weights, target_mesh)
    resolution = transfer_projected_weights_to_bento_geometrically(
        remapped,
        target_mesh,
        mapping,
        target_skeleton,
        strict=strict_fanout,
        max_segment_distance_m=max_segment_distance_m,
        distance_temperature_m=distance_temperature_m,
        min_dominant_probability=min_dominant_probability,
        max_segment_distance_by_group_m=(
            DEFAULT_FANOUT_DISTANCE_GATES_M
            if max_segment_distance_by_group_m is None
            else max_segment_distance_by_group_m
        ),
    )
    return RegionWeightTransferResult(
        resolution=resolution,
        source_vertex_count=provenance["source_vertex_count"],
        mapped_mesh_vertices=provenance["mapped_mesh_vertices"],
        unmapped_mesh_vertices=provenance["unmapped_mesh_vertices"],
        source_weighted_mesh_vertices=provenance["source_weighted_mesh_vertices"],
        mesh_vertices_without_source_weight=provenance["mesh_vertices_without_source_weight"],
    )
