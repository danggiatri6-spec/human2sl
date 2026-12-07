"""Geometry-aware resolution of one-MakeHuman-group to many-Bento-bone mappings.

This stage runs AFTER cross-topology projection onto the SL target mesh. It uses
actual target-mesh vertex positions and official Bento bind-space bone segments.
Ambiguous vertices are reported and, in strict mode, rejected rather than guessed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping
import numpy as np
from numpy.typing import NDArray

from human2sl.core.coordinate_engine import CoordinateSystem
from human2sl.core.models import MeshData, WeightData
from human2sl.core.skeleton_engine import BentoSkeleton
from human2sl.core.skeleton_mapping import SkeletonMappingResult
from human2sl.core.weight_transfer import MakeHumanWeights
from human2sl.logging_config import ValidationError
from human2sl.specs.sl_spec import SL_MAX_BONE_INFLUENCES


@dataclass(frozen=True)
class BoneSegment:
    name: str
    start: NDArray[np.float64]
    end: NDArray[np.float64]


@dataclass
class FanoutGroupReport:
    source_group: str
    target_bones: list[str]
    weighted_vertices: int
    resolved_vertices: int
    ambiguous_vertices: int
    out_of_range_vertices: int
    mean_dominant_probability: float
    min_dominant_probability: float
    nearest_distance_min_m: float = 0.0
    nearest_distance_median_m: float = 0.0
    nearest_distance_mean_m: float = 0.0
    nearest_distance_max_m: float = 0.0
    nearest_target_bone_counts: dict[str, int] = field(default_factory=dict)
    soft_assigned_vertices: int = 0
    max_segment_distance_m: float = 0.10


@dataclass
class GeometricFanoutReport:
    source_group_count: int
    fanout_group_count: int
    resolved_fanout_vertices: int
    ambiguous_fanout_vertices: int
    out_of_range_fanout_vertices: int
    vertices_without_any_mapped_weight: int
    vertices_root_fallback: int
    max_influences: int
    max_weight_sum_error: float
    groups: list[FanoutGroupReport] = field(default_factory=list)
    soft_assigned_fanout_vertices: int = 0


@dataclass
class GeometricBentoWeightResult:
    weights: WeightData
    report: GeometricFanoutReport
    unresolved: dict[str, NDArray[np.int32]]


def build_bento_bind_segments(skeleton: BentoSkeleton) -> dict[str, BoneSegment]:
    """Build world-space head-to-tail segments from official Bento bind transforms."""
    if skeleton.coordinate_system != CoordinateSystem.SL_Z_UP:
        raise ValidationError("Bento fanout resolution requires an SL_Z_UP target skeleton.")
    skeleton.validate_hierarchy()
    skeleton.recompute_global_transforms()
    segments: dict[str, BoneSegment] = {}
    for name, bone in skeleton.bones.items():
        matrix = np.asarray(bone.global_transform, dtype=np.float64)
        start = matrix[:3, 3].copy()
        end_local = np.asarray(bone.end, dtype=np.float64)
        end = start + matrix[:3, :3] @ end_local
        if not np.all(np.isfinite(start)) or not np.all(np.isfinite(end)):
            raise ValidationError(f"Bone '{name}' has non-finite bind-space endpoints.")
        segments[name] = BoneSegment(name=name, start=start, end=end)
    return segments


def _point_segment_distances(points: NDArray[np.float64], segment: BoneSegment) -> NDArray[np.float64]:
    direction = segment.end - segment.start
    length_sq = float(np.dot(direction, direction))
    if length_sq <= 1e-16:
        return np.linalg.norm(points - segment.start[None, :], axis=1)
    t = np.clip(((points - segment.start[None, :]) @ direction) / length_sq, 0.0, 1.0)
    closest = segment.start[None, :] + t[:, None] * direction[None, :]
    return np.linalg.norm(points - closest, axis=1)


def transfer_projected_weights_to_bento_geometrically(
    projected_source_weights: MakeHumanWeights,
    target_mesh: MeshData,
    mapping: SkeletonMappingResult,
    target_skeleton: BentoSkeleton,
    *,
    max_influences: int = SL_MAX_BONE_INFLUENCES,
    distance_temperature_m: float = 0.012,
    max_segment_distance_m: float = 0.10,
    min_dominant_probability: float = 0.60,
    strict: bool = True,
    root_bone: str = "mPelvis",
    max_segment_distance_by_group_m: Mapping[str, float] | None = None,
) -> GeometricBentoWeightResult:
    """Resolve source-group fanout with geometry-derived soft assignments.

    projected_source_weights must already use target_mesh vertex indices.
    Source groups are normalized using MakeHuman ADD semantics. Fanout shares
    are softmax(-point-to-segment-distance / temperature), accepted only when
    the nearest segment is close enough and its probability clears the
    confidence threshold. Strict mode rejects unresolved vertices.
    """
    target_mesh.validate()
    if projected_source_weights.vertex_count != target_mesh.vertex_count:
        raise ValidationError(
            "Projected weight vertex domain does not match target mesh: "
            f"{projected_source_weights.vertex_count} != {target_mesh.vertex_count}."
        )
    if max_influences < 1 or max_influences > SL_MAX_BONE_INFLUENCES:
        raise ValidationError(f"max_influences must be in [1, {SL_MAX_BONE_INFLUENCES}].")
    if root_bone not in target_skeleton.bones:
        raise ValidationError(f"Root fallback bone '{root_bone}' is absent.")
    if not np.isfinite(distance_temperature_m) or distance_temperature_m <= 0:
        raise ValidationError("distance_temperature_m must be positive and finite.")
    if not np.isfinite(max_segment_distance_m) or max_segment_distance_m <= 0:
        raise ValidationError("max_segment_distance_m must be positive and finite.")
    if not 0.5 < min_dominant_probability <= 1.0:
        raise ValidationError("min_dominant_probability must be in (0.5, 1.].")

    segments = build_bento_bind_segments(target_skeleton)
    source_to_targets: dict[str, list[str]] = {}
    for target_name, entry in mapping.entries.items():
        if entry.mapping_method == "unmappable":
            continue
        for source_name in entry.mh_source_bones:
            source_to_targets.setdefault(source_name, []).append(target_name)
    source_to_targets = {name: sorted(set(targets)) for name, targets in source_to_targets.items()}

    missing_targets = sorted({
        target for targets in source_to_targets.values() for target in targets
        if target not in segments
    })
    if missing_targets:
        raise ValidationError(f"Mapping references absent Bento bones: {missing_targets}")

    bone_names = sorted({target for targets in source_to_targets.values() for target in targets})
    if root_bone not in bone_names:
        bone_names.append(root_bone)
    bone_index = {name: i for i, name in enumerate(bone_names)}
    dense = np.zeros((target_mesh.vertex_count, len(bone_names)), dtype=np.float64)

    source_sum = np.zeros(target_mesh.vertex_count, dtype=np.float64)
    for indices, values in projected_source_weights.groups.values():
        if indices.size:
            if np.any(indices < 0) or np.any(indices >= target_mesh.vertex_count):
                raise ValidationError("Projected source weight has an out-of-range vertex index.")
            if not np.all(np.isfinite(values)) or np.any(values < 0.0):
                raise ValidationError("Projected weights must be finite and non-negative.")
            np.add.at(source_sum, indices, values.astype(np.float64))

    fanout_reports: list[FanoutGroupReport] = []
    unresolved: dict[str, NDArray[np.int32]] = {}
    total_resolved = total_ambiguous = total_out_of_range = total_soft_assigned = 0
    points = target_mesh.positions.astype(np.float64)

    for source_name, (indices, values) in projected_source_weights.groups.items():
        if indices.size == 0:
            continue
        targets = source_to_targets.get(source_name, [])
        if not targets:
            continue
        normalized = np.divide(
            values.astype(np.float64), source_sum[indices],
            out=np.zeros_like(values, dtype=np.float64),
            where=source_sum[indices] > 1e-12,
        )
        if len(targets) == 1:
            np.add.at(dense[:, bone_index[targets[0]]], indices, normalized)
            continue

        distances = np.column_stack([
            _point_segment_distances(points[indices], segments[target]) for target in targets
        ])
        nearest_order = np.argsort(distances, axis=1, kind="stable")
        nearest_distance = distances[np.arange(indices.size), nearest_order[:, 0]]
        logits = -distances / distance_temperature_m
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        dominant = probabilities[np.arange(indices.size), nearest_order[:, 0]]

        group_distance_gate = float(
            (max_segment_distance_by_group_m or {}).get(source_name, max_segment_distance_m)
        )
        if not np.isfinite(group_distance_gate) or group_distance_gate <= 0:
            raise ValidationError(
                f"Distance gate for source group '{source_name}' must be positive and finite."
            )
        in_range = nearest_distance <= group_distance_gate
        accepted = in_range & (dominant >= min_dominant_probability)
        ambiguous_mask = in_range & ~accepted
        out_mask = ~in_range

        # In diagnostic/non-strict mode, every in-range vertex receives a
        # softmax blend across its candidate bones. A low dominant probability
        # is an ambiguity to report, not a reason to discard all useful weights
        # and send the vertex to the avatar root. Strict mode still rejects it.
        if np.any(in_range):
            assigned_indices = indices[in_range]
            assigned_weights = normalized[in_range]
            assigned_probs = probabilities[in_range]
            for column, target in enumerate(targets):
                np.add.at(
                    dense[:, bone_index[target]], assigned_indices,
                    assigned_weights * assigned_probs[:, column],
                )

        rejected_indices = indices[ambiguous_mask | out_mask]
        if rejected_indices.size:
            unresolved[source_name] = rejected_indices.astype(np.int32)
        resolved_count = int(np.count_nonzero(accepted))
        ambiguous_count = int(np.count_nonzero(ambiguous_mask))
        out_count = int(np.count_nonzero(out_mask))
        soft_assigned_count = ambiguous_count
        total_resolved += resolved_count
        total_ambiguous += ambiguous_count
        total_out_of_range += out_count
        total_soft_assigned += soft_assigned_count
        accepted_dominant = dominant[accepted]
        fanout_reports.append(FanoutGroupReport(
            source_group=source_name,
            target_bones=targets,
            weighted_vertices=int(indices.size),
            resolved_vertices=resolved_count,
            ambiguous_vertices=ambiguous_count,
            out_of_range_vertices=out_count,
            mean_dominant_probability=float(np.mean(accepted_dominant)) if accepted_dominant.size else 0.0,
            min_dominant_probability=float(np.min(accepted_dominant)) if accepted_dominant.size else 0.0,
            nearest_distance_min_m=float(np.min(nearest_distance)),
            nearest_distance_median_m=float(np.median(nearest_distance)),
            nearest_distance_mean_m=float(np.mean(nearest_distance)),
            nearest_distance_max_m=float(np.max(nearest_distance)),
            nearest_target_bone_counts={
                targets[int(column)]: int(count)
                for column, count in enumerate(np.bincount(nearest_order[:, 0], minlength=len(targets)))
                if count
            },
            soft_assigned_vertices=soft_assigned_count,
            max_segment_distance_m=group_distance_gate,
        ))

    if strict and unresolved:
        details = {name: values[:12].tolist() for name, values in unresolved.items()}
        raise ValidationError(
            "Geometric Bento fanout has ambiguous or out-of-range vertices; "
            "refusing guessed weights. Rejected target vertex samples by source group: "
            f"{details}"
        )

    row_sums = dense.sum(axis=1)
    mapped = row_sums > 1e-12
    vertices_without_mapping = int(np.count_nonzero(~mapped))
    dense[~mapped, bone_index[root_bone]] = 1.0
    dense[mapped] /= row_sums[mapped, None]

    k = min(max_influences, dense.shape[1])
    top_indices = np.argpartition(dense, -k, axis=1)[:, -k:]
    top_weights = np.take_along_axis(dense, top_indices, axis=1)
    order = np.argsort(-top_weights, axis=1, kind="stable")
    top_indices = np.take_along_axis(top_indices, order, axis=1)
    top_weights = np.take_along_axis(top_weights, order, axis=1)
    sums = top_weights.sum(axis=1, keepdims=True)
    top_weights = np.divide(top_weights, sums, out=np.zeros_like(top_weights), where=sums > 1e-12)

    active = np.flatnonzero(np.any(top_weights > 0.0, axis=0))
    top_indices = top_indices[:, active]
    top_weights = top_weights[:, active]
    result = WeightData(
        bone_names=bone_names,
        vertex_bone_indices=top_indices.astype(np.int32),
        vertex_bone_weights=top_weights.astype(np.float32),
    )
    max_error = float(np.max(np.abs(top_weights.sum(axis=1) - 1.0))) if len(top_weights) else 0.0
    report = GeometricFanoutReport(
        source_group_count=len(projected_source_weights.groups),
        fanout_group_count=len(fanout_reports),
        resolved_fanout_vertices=total_resolved,
        ambiguous_fanout_vertices=total_ambiguous,
        out_of_range_fanout_vertices=total_out_of_range,
        vertices_without_any_mapped_weight=vertices_without_mapping,
        vertices_root_fallback=vertices_without_mapping,
        max_influences=int(result.vertex_bone_indices.shape[1]),
        max_weight_sum_error=max_error,
        groups=fanout_reports,
        soft_assigned_fanout_vertices=total_soft_assigned,
    )
    return GeometricBentoWeightResult(weights=result, report=report, unresolved=unresolved)
