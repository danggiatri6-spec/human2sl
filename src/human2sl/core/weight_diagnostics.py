"""Stable diagnostics and conservative bilateral audits for Bento skin weights.

This module intentionally reports rather than repairs. Mirror correspondence must
be supplied by a caller and is accepted only after geometric validation.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from human2sl.core.models import MeshData, WeightData
from human2sl.core.geometric_bento_weights import GeometricBentoWeightResult
from human2sl.logging_config import ValidationError


def _weight_matrix(weights: WeightData, vertex_count: int) -> np.ndarray:
    indices = np.asarray(weights.vertex_bone_indices)
    values = np.asarray(weights.vertex_bone_weights, dtype=np.float64)
    if indices.ndim != 2 or values.shape != indices.shape or indices.shape[0] != vertex_count:
        raise ValidationError("Weight arrays must be matching [vertex, influence] matrices.")
    if np.any(indices < 0) or np.any(indices >= len(weights.bone_names)):
        raise ValidationError("Weight data contains an invalid bone index.")
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValidationError("Weight values must be finite and non-negative.")
    dense = np.zeros((vertex_count, len(weights.bone_names)), dtype=np.float64)
    rows = np.repeat(np.arange(vertex_count), indices.shape[1])
    np.add.at(dense, (rows, indices.reshape(-1)), values.reshape(-1))
    return dense


def build_weight_diagnostic_report(
    result: GeometricBentoWeightResult, mesh: MeshData
) -> dict:
    """Create deterministic JSON-compatible diagnostics from a resolver result."""
    mesh.validate()
    dense = _weight_matrix(result.weights, mesh.vertex_count)
    row_sums = dense.sum(axis=1)
    influence_counts = np.count_nonzero(dense > 1e-8, axis=1)
    groups = []
    for group in sorted(result.report.groups, key=lambda item: item.source_group):
        unresolved = np.asarray(result.unresolved.get(group.source_group, []), dtype=np.int64)
        groups.append({
            **asdict(group),
            "unresolved_vertices": int(unresolved.size),
            "unresolved_vertex_indices": unresolved.tolist(),
        })
    return {
        "schema_version": 1,
        "mesh": {"name": mesh.name, "vertex_count": mesh.vertex_count},
        "summary": {
            **{key: value for key, value in asdict(result.report).items() if key != "groups"},
            "weight_sum_min": float(row_sums.min()) if row_sums.size else 0.0,
            "weight_sum_max": float(row_sums.max()) if row_sums.size else 0.0,
            "max_weight_sum_error_recomputed": float(np.max(np.abs(row_sums - 1.0))) if row_sums.size else 0.0,
            "influence_count_min": int(influence_counts.min()) if influence_counts.size else 0,
            "influence_count_max": int(influence_counts.max()) if influence_counts.size else 0,
            "vertices_over_four_influences": int(np.count_nonzero(influence_counts > 4)),
        },
        "fanout_groups": groups,
        "unresolved_vertex_indices": {
            name: np.asarray(indices, dtype=np.int64).tolist()
            for name, indices in sorted(result.unresolved.items())
        },
    }


def write_weight_diagnostic_report(report: Mapping, json_path: str | Path, markdown_path: str | Path) -> None:
    """Write stable, sorted JSON and a concise Markdown summary."""
    json_target = Path(json_path)
    markdown_target = Path(markdown_path)
    json_target.parent.mkdir(parents=True, exist_ok=True)
    markdown_target.parent.mkdir(parents=True, exist_ok=True)
    json_target.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = report["summary"]
    lines = [
        "# Bento Weight Diagnostic",
        "",
        f"- Mesh: {report['mesh']['name']}",
        f"- Vertices: {report['mesh']['vertex_count']}",
        f"- Fanout groups: {summary['fanout_group_count']}",
        f"- Resolved fanout vertices: {summary['resolved_fanout_vertices']}",
        f"- Ambiguous fanout vertices: {summary['ambiguous_fanout_vertices']}",
        f"- Soft-assigned ambiguous vertices: {summary['soft_assigned_fanout_vertices']}",
        f"- Out-of-range fanout vertices: {summary['out_of_range_fanout_vertices']}",
        f"- Root fallback vertices: {summary['vertices_root_fallback']}",
        f"- Maximum influences: {summary['max_influences']}",
        f"- Maximum weight-sum error: {summary['max_weight_sum_error_recomputed']:.8g}",
        "",
        "| Source group | Targets | Weighted | Resolved | Ambiguous | Soft assigned | Out of range | Unresolved | Distance gate (m) | Nearest median (m) | Nearest max (m) | Closest target counts | Mean dominant | Min dominant |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for group in report["fanout_groups"]:
        lines.append(
            f"| {group['source_group']} | {', '.join(group['target_bones'])} | "
            f"{group['weighted_vertices']} | {group['resolved_vertices']} | "
            f"{group['ambiguous_vertices']} | {group['soft_assigned_vertices']} | "
            f"{group['out_of_range_vertices']} | "
            f"{group['unresolved_vertices']} | {group['max_segment_distance_m']:.5f} | "
            f"{group['nearest_distance_median_m']:.5f} | {group['nearest_distance_max_m']:.5f} | "
            f"{group['nearest_target_bone_counts']} | "
            f"{group['mean_dominant_probability']:.5f} | {group['min_dominant_probability']:.5f} |"
        )
    markdown_target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def audit_bilateral_symmetry(
    mesh: MeshData,
    weights: WeightData,
    vertex_pairs: Iterable[tuple[int, int]],
    bone_pairs: Mapping[str, str],
    *,
    mirror_axis: int = 0,
    position_tolerance_m: float = 0.002,
    weight_tolerance: float = 0.05,
) -> dict:
    """Audit explicit left/right pairs; never infers or edits mirrored weights.

    Each vertex pair is (left_vertex, right_vertex). Bone pairs map left bone
    names to right bone names. Geometry must be mirrored across the selected
    axis within the stated tolerance before its weights are compared.
    """
    mesh.validate()
    if mirror_axis not in (0, 1, 2) or position_tolerance_m < 0 or weight_tolerance < 0:
        raise ValidationError("Invalid symmetry audit axis or tolerance.")
    dense = _weight_matrix(weights, mesh.vertex_count)
    bone_index = {name: index for index, name in enumerate(weights.bone_names)}
    missing_bones = sorted({name for pair in bone_pairs.items() for name in pair if name not in bone_index})
    if missing_bones:
        raise ValidationError(f"Symmetry bone pairs reference missing bones: {missing_bones}")
    pairs = [(int(left), int(right)) for left, right in vertex_pairs]
    if len(set(pairs)) != len(pairs) or any(left == right for left, right in pairs):
        raise ValidationError("Vertex pairs must be unique and must not pair a vertex with itself.")
    if any(min(left, right) < 0 or max(left, right) >= mesh.vertex_count for left, right in pairs):
        raise ValidationError("Symmetry vertex pair is outside the mesh vertex range.")
    if len({v for pair in pairs for v in pair}) != 2 * len(pairs):
        raise ValidationError("A vertex may occur in only one bilateral pair.")
    position_errors = []
    weight_errors = []
    rejected = []
    positions = np.asarray(mesh.positions, dtype=np.float64)
    for left, right in pairs:
        expected = positions[left].copy()
        expected[mirror_axis] *= -1.0
        position_error = float(np.linalg.norm(expected - positions[right]))
        position_errors.append(position_error)
        if position_error > position_tolerance_m:
            rejected.append({"left_vertex": left, "right_vertex": right, "position_error_m": position_error})
            continue
        for left_bone, right_bone in sorted(bone_pairs.items()):
            weight_errors.append(abs(float(dense[left, bone_index[left_bone]]) - float(dense[right, bone_index[right_bone]])))
    return {
        "vertex_pair_count": len(pairs),
        "geometrically_valid_pair_count": len(pairs) - len(rejected),
        "rejected_geometry_pair_count": len(rejected),
        "max_mirror_position_error_m": max(position_errors, default=0.0),
        "compared_bone_pair_count": len(bone_pairs),
        "weight_comparison_count": len(weight_errors),
        "mean_bilateral_weight_error": float(np.mean(weight_errors)) if weight_errors else 0.0,
        "max_bilateral_weight_error": max(weight_errors, default=0.0),
        "weight_mismatch_count": int(sum(error > weight_tolerance for error in weight_errors)),
        "rejected_pairs": rejected,
        "automatic_weight_changes": 0,
    }
