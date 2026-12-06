"""MakeHuman MHW vertex-weight parsing and conservative Bento transfer.

The parser implements the documented MakeHuman JSON weight format:
{"weights": {"bone.name": [[vertex_index, weight], ...]}}.

Ambiguous source-bone reuse is rejected unless the caller explicitly resolves it.
No geometric/inverse-distance weights are synthesized by this module.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from human2sl.core.models import WeightData
from human2sl.core.skeleton_mapping import SkeletonMappingResult
from human2sl.logging_config import ValidationError
from human2sl.specs.sl_spec import SL_MAX_BONE_INFLUENCES


@dataclass
class MakeHumanWeights:
    """Sparse source weights, one vertex-index/value array per source group."""

    groups: dict[str, tuple[NDArray[np.int32], NDArray[np.float32]]]
    vertex_count: int
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass
class WeightTransferReport:
    source_group_count: int
    source_assignment_count: int
    mapped_source_groups: list[str]
    unmapped_source_groups: list[str]
    ambiguous_source_groups: dict[str, list[str]]
    vertices_with_source_weights: int
    vertices_without_mapped_weights: int
    vertices_fallback_to_root: int
    max_influences: int
    source_weight_sum_max_error: float


def load_makehuman_weights(path: str | Path, vertex_count: int) -> MakeHumanWeights:
    """Load MakeHuman .mhw/.jsonw JSON weights with strict validation."""
    if vertex_count <= 0:
        raise ValidationError("vertex_count must be positive.")
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"Cannot read MakeHuman weight file '{path}': {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("weights"), dict):
        raise ValidationError("MakeHuman weight file must contain a 'weights' object.")

    groups: dict[str, tuple[NDArray[np.int32], NDArray[np.float32]]] = {}
    for raw_name, raw_pairs in payload["weights"].items():
        name = str(raw_name).strip()
        if not name:
            raise ValidationError("Weight group names cannot be empty.")
        if not isinstance(raw_pairs, list):
            raise ValidationError(f"Weight group '{name}' must be an array.")
        indices: list[int] = []
        values: list[float] = []
        seen: set[int] = set()
        for pair in raw_pairs:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValidationError(f"Weight group '{name}' contains a malformed [vertex, weight] pair.")
            idx_raw, value_raw = pair
            if isinstance(idx_raw, bool) or not isinstance(idx_raw, int):
                raise ValidationError(f"Weight group '{name}' has a non-integer vertex index.")
            idx = int(idx_raw)
            if isinstance(value_raw, bool):
                raise ValidationError(
                    f"Weight group '{name}' has a boolean weight value."
                )
            try:
                value = float(value_raw)
            except (TypeError, ValueError) as exc:
                raise ValidationError(
                    f"Weight group '{name}' has a non-numeric weight value."
                ) from exc
            if idx < 0 or idx >= vertex_count:
                raise ValidationError(f"Weight group '{name}' vertex index {idx} is outside [0, {vertex_count - 1}].")
            if not np.isfinite(value) or value < 0.0 or value > 1.0:
                raise ValidationError(f"Weight group '{name}' has invalid weight {value!r}; expected finite [0, 1].")
            if idx in seen:
                raise ValidationError(f"Weight group '{name}' repeats vertex index {idx}; combine duplicates explicitly.")
            seen.add(idx)
            if value > 0.0:
                indices.append(idx)
                values.append(value)
        groups[name] = (
            np.asarray(indices, dtype=np.int32),
            np.asarray(values, dtype=np.float32),
        )

    return MakeHumanWeights(groups=groups, vertex_count=vertex_count,
                            metadata={k: v for k, v in payload.items() if k != "weights"})


def transfer_makehuman_weights_to_bento(
    source: MakeHumanWeights,
    mapping: SkeletonMappingResult,
    *,
    root_bone: str = "mPelvis",
    max_influences: int = SL_MAX_BONE_INFLUENCES,
    source_to_target_overrides: Mapping[str, str] | None = None,
) -> tuple[WeightData, WeightTransferReport]:
    """Transfer real source weights through validated bone correspondences.

    A MakeHuman source group reused by multiple SL targets is ambiguous and
    causes a hard error unless source_to_target_overrides explicitly selects
    one target. Multi-source entries are supported. Unmapped weights are
    dropped and each vertex is renormalized; vertices with no surviving
    mapped influence receive full root weight. Top-K truncation is followed
    by renormalization.
    """
    if max_influences < 1 or max_influences > SL_MAX_BONE_INFLUENCES:
        raise ValidationError(f"max_influences must be in [1, {SL_MAX_BONE_INFLUENCES}].")
    if root_bone not in mapping.sl_skeleton.bones:
        raise ValidationError(f"Fallback root bone '{root_bone}' does not exist in the SL skeleton.")
    if source.vertex_count <= 0:
        raise ValidationError("Source weight vertex_count must be positive.")

    overrides = dict(source_to_target_overrides or {})
    target_sources: dict[str, list[str]] = {}
    for target_name, entry in mapping.entries.items():
        if entry.mapping_method == "unmappable":
            continue
        for source_name in entry.mh_source_bones:
            target_sources.setdefault(source_name, []).append(target_name)

    ambiguous = {
        source_name: sorted(set(targets))
        for source_name, targets in target_sources.items()
        if len(set(targets)) > 1 and source_name not in overrides
    }
    invalid_overrides = {
        source_name: target_name
        for source_name, target_name in overrides.items()
        if target_name not in mapping.sl_skeleton.bones
        or source_name not in source.groups
    }
    if invalid_overrides:
        raise ValidationError(f"Invalid source-to-target override(s): {invalid_overrides}")
    unrelated_overrides = {
        source_name: target_name
        for source_name, target_name in overrides.items()
        if source_name in target_sources
        and target_name not in set(target_sources[source_name])
    }
    if unrelated_overrides:
        raise ValidationError(
            "Source-to-target override(s) must select one of the mapping's declared "
            f"targets: {unrelated_overrides}"
        )
    if ambiguous:
        raise ValidationError(
            "Ambiguous MakeHuman source-bone reuse must be resolved explicitly; "
            f"provide source_to_target_overrides. Conflicts: {ambiguous}"
        )

    source_to_target: dict[str, str] = {}
    for source_name, targets in target_sources.items():
        if source_name in overrides:
            source_to_target[source_name] = overrides[source_name]
        elif len(set(targets)) == 1:
            source_to_target[source_name] = targets[0]

    # Normalize overlapping source groups per vertex before mapping, matching
    # MakeHuman's documented ADD-then-normalize semantics.
    source_sum = np.zeros(source.vertex_count, dtype=np.float64)
    for indices, values in source.groups.values():
        np.add.at(source_sum, indices, values.astype(np.float64))

    source_weighted_vertices = int(np.count_nonzero(source_sum > 1e-12))
    mapped_names = sorted(set(source_to_target.values()))
    if root_bone not in mapped_names:
        mapped_names.append(root_bone)
    bone_names = mapped_names
    bone_index = {name: i for i, name in enumerate(bone_names)}
    dense = np.zeros((source.vertex_count, len(bone_names)), dtype=np.float64)

    mapped_groups: list[str] = []
    unmapped_groups: list[str] = []
    assignment_count = 0
    for source_name, (indices, values) in source.groups.items():
        target_name = source_to_target.get(source_name)
        if target_name is None:
            unmapped_groups.append(source_name)
            continue
        mapped_groups.append(source_name)
        if indices.size == 0:
            continue
        denom = source_sum[indices]
        normalized = np.divide(values.astype(np.float64), denom,
                                out=np.zeros_like(values, dtype=np.float64),
                                where=denom > 1e-12)
        np.add.at(dense[:, bone_index[target_name]], indices, normalized)
        assignment_count += int(indices.size)

    row_sums = dense.sum(axis=1)
    has_mapped = row_sums > 1e-12
    no_mapped_count = int(np.count_nonzero(~has_mapped))
    dense[has_mapped] /= row_sums[has_mapped, None]
    dense[~has_mapped, bone_index[root_bone]] = 1.0

    # Keep strongest influences per vertex, then renormalize.
    k = min(max_influences, len(bone_names))
    top_idx = np.argpartition(dense, -k, axis=1)[:, -k:]
    top_values = np.take_along_axis(dense, top_idx, axis=1)
    order = np.argsort(-top_values, axis=1)
    top_idx = np.take_along_axis(top_idx, order, axis=1)
    top_values = np.take_along_axis(top_values, order, axis=1)
    sums = top_values.sum(axis=1, keepdims=True)
    top_values = np.divide(top_values, sums, out=np.zeros_like(top_values), where=sums > 1e-12)

    # Trim zero slots where the entire dataset has fewer than K active bones.
    active_cols = np.flatnonzero(np.any(top_values > 0, axis=0))
    if active_cols.size:
        top_idx = top_idx[:, active_cols]
        top_values = top_values[:, active_cols]

    result = WeightData(
        bone_names=bone_names,
        vertex_bone_indices=top_idx.astype(np.int32),
        vertex_bone_weights=top_values.astype(np.float32),
    )
    source_sum_error = float(
        np.max(np.abs(top_values.sum(axis=1) - 1.0))
    ) if top_values.shape[0] else 0.0
    report = WeightTransferReport(
        source_group_count=len(source.groups),
        source_assignment_count=assignment_count,
        mapped_source_groups=sorted(set(mapped_groups)),
        unmapped_source_groups=sorted(unmapped_groups),
        ambiguous_source_groups=ambiguous,
        vertices_with_source_weights=source_weighted_vertices,
        vertices_without_mapped_weights=no_mapped_count,
        vertices_fallback_to_root=no_mapped_count,
        max_influences=int(result.vertex_bone_indices.shape[1]),
        source_weight_sum_max_error=source_sum_error,
    )
    return result, report
