"""Weight Engine: vertex weight normalization and SL 4-influence validation."""

from __future__ import annotations

import numpy as np

from human2sl.core.models import WeightData
from human2sl.logging_config import ValidationError
from human2sl.specs.sl_spec import SL_MAX_BONE_INFLUENCES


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


def validate_weights_for_sl(weights: WeightData) -> None:
    """Verify per-vertex influence count <= SL_MAX_BONE_INFLUENCES and normalized sums."""
    if weights.vertex_bone_indices.ndim != 2 or weights.vertex_bone_weights.ndim != 2:
        raise ValidationError("Weight arrays must be 2D (V, K).")
    if weights.vertex_bone_indices.shape != weights.vertex_bone_weights.shape:
        raise ValidationError("vertex_bone_indices and vertex_bone_weights shapes must match.")

    k = weights.vertex_bone_indices.shape[1]
    if k > SL_MAX_BONE_INFLUENCES:
        raise ValidationError(
            f"Vertex influence count {k} exceeds Second Life limit {SL_MAX_BONE_INFLUENCES}."
        )

    sums = weights.vertex_bone_weights.sum(axis=1)
    if not np.allclose(sums, 1.0, atol=1e-3):
        raise ValidationError("Vertex weights are not normalized to 1.0.")
