"""Morph Engine: MakeHuman .target parser, morph application, and validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from human2sl.core.mesh_engine import compute_vertex_normals
from human2sl.core.models import MeshData, MorphTargetData
from human2sl.logging_config import AssetLoadError, ValidationError


def load_target(path: str | Path, vertex_count: int) -> MorphTargetData:
    """Parse a MakeHuman .target file (<vertex_idx> <dx> <dy> <dz>) into MorphTargetData."""
    target_path = Path(path)
    if not target_path.is_file():
        raise AssetLoadError(f"TARGET file not found: {target_path}")
    if vertex_count <= 0:
        raise ValidationError(f"TARGET vertex_count must be positive, got {vertex_count}")

    deltas = np.zeros((vertex_count, 3), dtype=np.float32)
    seen_indices: set[int] = set()
    applied = 0

    for line_no, raw_line in enumerate(
        target_path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 4:
            raise AssetLoadError(
                f"Expected four columns (index dx dy dz) at {target_path}:{line_no}: {line}"
            )
        try:
            idx = int(parts[0])
            dx, dy, dz = float(parts[1]), float(parts[2]), float(parts[3])
        except ValueError as exc:
            raise AssetLoadError(f"Invalid target entry at {target_path}:{line_no}: {line}") from exc

        if idx < 0 or idx >= vertex_count:
            raise ValidationError(
                f"Target vertex index {idx} out of range [0, {vertex_count - 1}] in {target_path}"
            )
        if idx in seen_indices:
            raise AssetLoadError(f"Duplicate target vertex index {idx} at {target_path}:{line_no}")
        with np.errstate(over="ignore", invalid="ignore"):
            delta = np.asarray((dx, dy, dz), dtype=np.float32)
        if not np.isfinite(delta).all():
            raise AssetLoadError(f"Target delta is not representable as float32 at {target_path}:{line_no}: {line}")
        seen_indices.add(idx)
        deltas[idx] = delta
        applied += 1

    if applied == 0:
        raise AssetLoadError(f"TARGET file contains no vertex deltas: {target_path}")

    return MorphTargetData(name=target_path.stem, vertex_deltas=deltas, default_weight=1.0)


def apply_morph_target(
    mesh: MeshData,
    morph: MorphTargetData,
    weight: float = 1.0,
) -> MeshData:
    """Apply a MorphTargetData to MeshData positions and recompute vertex normals."""
    validate_morph_target(mesh, morph)
    if not np.isfinite(weight):
        raise ValidationError(f"Morph weight must be finite, got {weight}")
    with np.errstate(over="ignore", invalid="ignore"):
        weight32 = np.float32(weight)
    if not np.isfinite(weight32):
        raise ValidationError(f"Morph weight must be finite and representable as float32, got {weight}")
    with np.errstate(over="ignore", invalid="ignore"):
        new_pos = (mesh.positions + morph.vertex_deltas * weight32).astype(np.float32)
    if not np.isfinite(new_pos).all():
        raise ValidationError(f"Applying morph '{morph.name}' produced non-finite vertex positions.")
    deformed = MeshData(
        name=mesh.name,
        positions=new_pos,
        uvs=mesh.uvs,
        normals=mesh.normals,
        face_vertex_indices=mesh.face_vertex_indices,
        face_uv_indices=mesh.face_uv_indices,
        face_normal_indices=mesh.face_normal_indices,
        group_names=mesh.group_names,
        face_group_indices=mesh.face_group_indices,
        material_names=mesh.material_names,
        face_material_indices=mesh.face_material_indices,
        source_vertex_indices=mesh.source_vertex_indices,
        source_uv_indices=mesh.source_uv_indices,
    )
    return compute_vertex_normals(deformed)


def validate_morph_target(mesh: MeshData, morph: MorphTargetData) -> None:
    """Verify morph target delta array matches mesh vertex count."""
    if morph.vertex_deltas.shape != mesh.positions.shape:
        raise ValidationError(
            f"Morph '{morph.name}' shape {morph.vertex_deltas.shape} "
            f"does not match mesh shape {mesh.positions.shape}."
        )
    if not np.isfinite(morph.vertex_deltas).all():
        raise ValidationError(f"Morph '{morph.name}' contains non-finite vertex deltas.")
