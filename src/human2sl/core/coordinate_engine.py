"""Coordinate Engine: reversible coordinate system conversions and avatar orientation normalization."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Tuple

import numpy as np
from numpy.typing import NDArray

from human2sl.core.models import MeshData
from human2sl.logging_config import ValidationError


class CoordinateSystem(str, Enum):
    """Supported 3D coordinate systems."""

    MAKEHUMAN_Y_UP = "makehuman_y_up"  # +X left, +Y up, +Z forward, decimeters (~16.7 units tall)
    SL_Z_UP = "sl_z_up"                # +X forward, +Y left, +Z up, meters (~1.88 units tall)


@dataclass(frozen=True)
class Transform3D:
    """Reversible 3D similarity transform: p' = scale * (R @ p) + translation."""

    rotation: NDArray[np.float32]       # (3, 3) orthonormal basis change / rotation
    scale: float
    translation: NDArray[np.float32]    # (3,)
    source_system: CoordinateSystem
    target_system: CoordinateSystem

    def apply(self, points: NDArray[np.float32]) -> NDArray[np.float32]:
        """Apply forward transform to (N, 3) positions."""
        pts = np.asarray(points, dtype=np.float32)
        return (self.scale * (pts @ self.rotation.T) + self.translation).astype(np.float32)

    def apply_normals(self, normals: NDArray[np.float32]) -> NDArray[np.float32]:
        """Rotate and re-normalize (N, 3) normal vectors."""
        if normals.shape[0] == 0:
            return normals.copy()
        rot_n = (normals @ self.rotation.T).astype(np.float32)
        lengths = np.linalg.norm(rot_n, axis=1, keepdims=True)
        safe = np.where(lengths > 1e-8, lengths, 1.0)
        return (rot_n / safe).astype(np.float32)

    def inverse(self) -> Transform3D:
        """Return the exact inverse Transform3D."""
        if abs(self.scale) < 1e-12:
            raise ValidationError("Cannot invert Transform3D with zero scale.")
        r_inv = self.rotation.T.astype(np.float32)
        inv_scale = float(1.0 / self.scale)
        inv_trans = (-inv_scale * (self.translation @ r_inv.T)).astype(np.float32)
        return Transform3D(
            rotation=r_inv,
            scale=inv_scale,
            translation=inv_trans,
            source_system=self.target_system,
            target_system=self.source_system,
        )


def _basis_matrix(src: CoordinateSystem, dst: CoordinateSystem) -> Tuple[NDArray[np.float32], float]:
    """Return (3x3 rotation matrix, default unit scale) between coordinate systems."""
    if src == dst:
        return np.eye(3, dtype=np.float32), 1.0
    if src == CoordinateSystem.MAKEHUMAN_Y_UP and dst == CoordinateSystem.SL_Z_UP:
        # MH (x_left, y_up, z_fwd) -> SL (x_fwd = z, y_left = -x, z_up = y)
        # Note: det(R) = +1 (proper rotation, preserves handedness and face winding!)
        r = np.array(
            [
                [0.0, 0.0, 1.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
        # MakeHuman base.obj is in decimeters (1 unit = 0.1 m)
        return r, 0.1
    if src == CoordinateSystem.SL_Z_UP and dst == CoordinateSystem.MAKEHUMAN_Y_UP:
        r_fwd, s_fwd = _basis_matrix(CoordinateSystem.MAKEHUMAN_Y_UP, CoordinateSystem.SL_Z_UP)
        return r_fwd.T.astype(np.float32), float(1.0 / s_fwd)
    raise ValidationError(f"Unsupported coordinate conversion: {src} -> {dst}")



def _conjugate_object_transform(
    object_transform: NDArray[np.float32], transform: Transform3D
) -> NDArray[np.float32]:
    """Express a mesh-local object transform in the converted coordinate basis."""
    conversion = np.eye(4, dtype=np.float64)
    conversion[:3, :3] = float(transform.scale) * np.asarray(transform.rotation, dtype=np.float64)
    conversion[:3, 3] = np.asarray(transform.translation, dtype=np.float64)
    try:
        converted = conversion @ np.asarray(object_transform, dtype=np.float64) @ np.linalg.inv(conversion)
    except np.linalg.LinAlgError as exc:
        raise ValidationError("Cannot convert mesh object transform through a singular basis.") from exc
    return converted.astype(np.float32)

def apply_transform_to_mesh(mesh: MeshData, transform: Transform3D, suffix: str = "") -> MeshData:
    """Return a new MeshData with positions and normals transformed (original mesh untouched)."""
    new_pos = transform.apply(mesh.positions)
    new_norms = transform.apply_normals(mesh.normals)
    return MeshData(
        name=f"{mesh.name}{suffix}",
        positions=new_pos,
        uvs=mesh.uvs.copy(),
        normals=new_norms,
        face_vertex_indices=mesh.face_vertex_indices.copy(),
        face_uv_indices=mesh.face_uv_indices.copy() if mesh.face_uv_indices is not None else None,
        face_normal_indices=(
            mesh.face_normal_indices.copy() if mesh.face_normal_indices is not None else None
        ),
        group_names=list(mesh.group_names),
        face_group_indices=(
            mesh.face_group_indices.copy() if mesh.face_group_indices is not None else None
        ),
        material_names=list(mesh.material_names),
        face_material_indices=(
            mesh.face_material_indices.copy() if mesh.face_material_indices is not None else None
        ),
        source_vertex_indices=(
            mesh.source_vertex_indices.copy() if mesh.source_vertex_indices is not None else None
        ),
        source_uv_indices=(
            mesh.source_uv_indices.copy() if mesh.source_uv_indices is not None else None
        ),
        object_transform=(
            _conjugate_object_transform(mesh.object_transform, transform)
        ),
        legacy_skin_weights=(
            mesh.legacy_skin_weights.copy() if mesh.legacy_skin_weights is not None else None
        ),
        skin_joint_names=list(mesh.skin_joint_names),
    )


def convert_coordinate_system(
    mesh: MeshData,
    source_system: CoordinateSystem,
    target_system: CoordinateSystem,
    unit_scale: float | None = None,
) -> Tuple[MeshData, Transform3D]:
    """Convert MeshData between coordinate systems and return (converted_mesh, transform)."""
    r, default_scale = _basis_matrix(source_system, target_system)
    scale = default_scale if unit_scale is None else float(unit_scale)
    t = Transform3D(
        rotation=r,
        scale=scale,
        translation=np.zeros(3, dtype=np.float32),
        source_system=source_system,
        target_system=target_system,
    )
    return apply_transform_to_mesh(mesh, t), t


def normalize_avatar_orientation(
    mesh: MeshData,
    source_system: CoordinateSystem = CoordinateSystem.MAKEHUMAN_Y_UP,
    target_system: CoordinateSystem = CoordinateSystem.SL_Z_UP,
    ground_to_zero: bool = True,
    center_xy: bool = True,
    unit_scale: float | None = None,
) -> Tuple[MeshData, Transform3D]:
    """Normalize avatar orientation, unit scale, origin XY centering, and ground Z=0."""
    r, default_scale = _basis_matrix(source_system, target_system)
    scale = default_scale if unit_scale is None else float(unit_scale)

    rotated = scale * (mesh.positions @ r.T)
    tx = float(-0.5 * (rotated[:, 0].min() + rotated[:, 0].max())) if center_xy else 0.0
    ty = float(-0.5 * (rotated[:, 1].min() + rotated[:, 1].max())) if center_xy else 0.0
    tz = float(-rotated[:, 2].min()) if ground_to_zero else 0.0

    t = Transform3D(
        rotation=r,
        scale=scale,
        translation=np.array([tx, ty, tz], dtype=np.float32),
        source_system=source_system,
        target_system=target_system,
    )
    return apply_transform_to_mesh(mesh, t), t


def validate_coordinate_transform(
    mesh: MeshData,
    transform: Transform3D,
    atol: float = 1e-4,
) -> float:
    """Verify reversibility of Transform3D on mesh positions; return max roundtrip error."""
    fwd = transform.apply(mesh.positions)
    inv = transform.inverse().apply(fwd)
    max_err = float(np.max(np.abs(inv - mesh.positions))) if mesh.vertex_count > 0 else 0.0
    if max_err > atol:
        raise ValidationError(
            f"Coordinate transform roundtrip error {max_err:.6f} exceeds tolerance {atol}"
        )
    return max_err
