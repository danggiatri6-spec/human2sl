"""Audit SL Viewer joint bind metadata without guessing a skinning segment.

Viewer source distinguishes the skin offset (XML pivot) from the optional
end-point (diagnostic/display metadata). This module reports both independently
and deliberately does not turn end into a skinning influence segment.
"""
from __future__ import annotations

from typing import Any
import numpy as np
from human2sl.core.coordinate_engine import CoordinateSystem
from human2sl.core.models import MeshData
from human2sl.core.skeleton_engine import BentoSkeleton
from human2sl.core.viewer_skinning import build_classic_viewer_skinning_palette, transform_llm_mesh_positions
from human2sl.logging_config import ValidationError


def build_viewer_bind_space_audit(mesh: MeshData, skeleton: BentoSkeleton) -> dict[str, Any]:
    """Report mesh bounds, joint origins, XML pivots and cumulative Viewer skin offsets."""
    mesh.validate()
    if skeleton.coordinate_system != CoordinateSystem.SL_Z_UP:
        raise ValidationError("Viewer bind-space audit requires an SL_Z_UP skeleton.")
    skeleton.validate_hierarchy()
    skeleton.recompute_global_transforms()
    raw_positions = np.asarray(mesh.positions, dtype=np.float64)
    positions = np.asarray(transform_llm_mesh_positions(mesh), dtype=np.float64)
    if positions.size == 0 or not np.all(np.isfinite(positions)):
        raise ValidationError("Target mesh must contain finite vertex positions.")

    bones: dict[str, dict[str, Any]] = {}
    for bone in skeleton.traverse_preorder():
        chain = []
        current = bone
        while current is not None:
            if current.support == "base":
                chain.append(np.asarray(current.pivot, dtype=np.float64))
            current = skeleton.bones[current.parent] if current.parent else None
        cumulative = np.sum(chain, axis=0) if chain else np.zeros(3, dtype=np.float64)
        world = np.asarray(bone.global_transform, dtype=np.float64)
        bones[bone.name] = {
            "parent": bone.parent,
            "support": bone.support,
            "xml_pos_local": [float(v) for v in bone.bind_position],
            "pivot_skin_offset_local": [float(v) for v in bone.pivot],
            "cumulative_base_skin_offset_metadata": [float(v) for v in cumulative],
            "joint_world_origin": [float(v) for v in world[:3, 3]],
            "end_display_vector_local": [float(v) for v in bone.end],
            "end_is_used_as_skinning_segment": False,
        }

    mesh_min, mesh_max = raw_positions.min(axis=0), raw_positions.max(axis=0)
    node_min, node_max = positions.min(axis=0), positions.max(axis=0)
    origins = np.asarray([entry["joint_world_origin"] for entry in bones.values()])
    return {
        "schema_version": 1,
        "mesh": {
            "name": mesh.name, "vertex_count": mesh.vertex_count,
            "bounds_min": mesh_min.tolist(), "bounds_max": mesh_max.tolist(),
            "center": ((mesh_min + mesh_max) * 0.5).tolist(),
            "extent": (mesh_max - mesh_min).tolist(),
            "mesh_node_bounds_after_object_transform": {
                "bounds_min": node_min.tolist(), "bounds_max": node_max.tolist(),
                "extent": (node_max - node_min).tolist(),
            },
            "object_transform": np.asarray(mesh.object_transform, dtype=np.float64).tolist(),
            "legacy_packed_weight_count": int(mesh.legacy_skin_weights.size) if mesh.legacy_skin_weights is not None else 0,
            "skin_joint_names": list(mesh.skin_joint_names),
        },
        "skeleton": {
            "name": skeleton.name, "bone_count": skeleton.bone_count,
            "joint_origin_bounds_min": origins.min(axis=0).tolist(),
            "joint_origin_bounds_max": origins.max(axis=0).tolist(),
        },
        "bones": bones,
        "classic_viewer_skinning_palette": [
            {"palette_index": entry.palette_index, "bone_name": entry.bone_name,
             "pivot_kind": entry.pivot_kind, "pivot_local": list(entry.pivot_local),
             "matrix": entry.matrix.astype(np.float64).tolist()}
            for entry in build_classic_viewer_skinning_palette(skeleton, mesh.skin_joint_names)
        ],
        "interpretation": {
            "viewer_skin_offset_source": "avatar_skeleton.xml pivot",
            "viewer_end_semantics": "diagnostic/display endpoint only",
            "distance_gate_status": "not_calibrated",
            "mesh_transform_frame_status": "mesh_node_transform_not_reconciled_with_skeleton_world",
            "warning": "Do not use XML end vectors as skinning influence segments. "
                       "Cumulative skin offsets are metadata, not world positions.",
        },
    }
