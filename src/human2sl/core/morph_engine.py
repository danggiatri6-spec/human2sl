"""Morph Engine: morph target container and validation interface."""

from __future__ import annotations

from human2sl.core.models import MeshData, MorphTargetData
from human2sl.logging_config import ValidationError


def validate_morph_target(mesh: MeshData, morph: MorphTargetData) -> None:
    """Verify morph target delta array matches mesh vertex count."""
    if morph.vertex_deltas.shape != mesh.positions.shape:
        raise ValidationError(
            f"Morph '{morph.name}' shape {morph.vertex_deltas.shape} "
            f"does not match mesh shape {mesh.positions.shape}."
        )
