"""Linden Binary Mesh (.llm) loader for official Second Life Classic Avatar assets."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from human2sl.core.models import MeshData
from human2sl.logging_config import AssetLoadError

LLM_HEADER = b"Linden Binary Mesh 1.0\x00\x00"


def _mesh_object_transform(position, rotation_radians, scale) -> np.ndarray:
    """Build the LLPolyMesh object transform (T * Rxyz * S, column-vector convention)."""
    rx, ry, rz = (float(v) for v in rotation_radians)
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    rx_m = np.asarray([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    ry_m = np.asarray([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rz_m = np.asarray([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = (rz_m @ ry_m @ rx_m) @ np.diag(np.asarray(scale, dtype=np.float64))
    matrix[:3, 3] = np.asarray(position, dtype=np.float64)
    return matrix.astype(np.float32)


def load_llm(path: str | Path, name: str | None = None) -> MeshData:
    """Parse LLM geometry, mesh-object transform, packed legacy weights and joint palette names."""
    llm_path = Path(path)
    if not llm_path.is_file():
        raise AssetLoadError(f"LLM file not found: {llm_path}")
    data = llm_path.read_bytes()
    if len(data) < 64 or data[:24] != LLM_HEADER:
        raise AssetLoadError(f"Invalid Linden Binary Mesh header in {llm_path}")

    offset = 24
    has_weights, has_detail_uvs = struct.unpack_from("<BB", data, offset)
    offset += 2

    position = np.frombuffer(data, dtype="<f4", count=3, offset=offset).copy()
    offset += 12
    rotation_angles = np.frombuffer(data, dtype="<f4", count=3, offset=offset).copy()
    offset += 12
    rotation_order = int(data[offset])
    offset += 1
    scale = np.frombuffer(data, dtype="<f4", count=3, offset=offset).copy()
    offset += 12
    if not np.all(np.isfinite(position)) or not np.all(np.isfinite(rotation_angles)):
        raise AssetLoadError(f"Non-finite LLM object transform in {llm_path}")
    if not np.all(np.isfinite(scale)) or np.any(np.abs(scale) < 1e-8):
        raise AssetLoadError(f"Invalid LLM object scale in {llm_path}")

    (num_verts,) = struct.unpack_from("<H", data, offset)
    offset += 2

    def _read_f32(count: int) -> np.ndarray:
        nonlocal offset
        byte_len = count * 4
        if offset + byte_len > len(data):
            raise AssetLoadError(f"Unexpected EOF reading {count} floats in {llm_path}")
        arr = np.frombuffer(data, dtype="<f4", count=count, offset=offset).copy()
        offset += byte_len
        return arr

    positions = _read_f32(num_verts * 3).reshape((num_verts, 3))
    normals = _read_f32(num_verts * 3).reshape((num_verts, 3))
    _binormals = _read_f32(num_verts * 3)
    uvs = _read_f32(num_verts * 2).reshape((num_verts, 2))
    if has_detail_uvs:
        _detail_uvs = _read_f32(num_verts * 2)
    legacy_weights = _read_f32(num_verts) if has_weights else None

    if offset + 2 > len(data):
        raise AssetLoadError(f"Unexpected EOF reading face count in {llm_path}")
    (num_faces,) = struct.unpack_from("<H", data, offset)
    offset += 2
    face_bytes = num_faces * 3 * 2
    if offset + face_bytes > len(data):
        raise AssetLoadError(f"Unexpected EOF reading {num_faces} faces in {llm_path}")
    faces = np.frombuffer(data, dtype="<u2", count=num_faces * 3, offset=offset).astype(np.int32).reshape((num_faces, 3))
    offset += face_bytes

    skin_joint_names: list[str] = []
    if has_weights:
        if offset + 2 > len(data):
            raise AssetLoadError(f"Unexpected EOF reading skin-joint count in {llm_path}")
        (num_skin_joints,) = struct.unpack_from("<H", data, offset)
        offset += 2
        for _ in range(num_skin_joints):
            if offset + 64 > len(data):
                raise AssetLoadError(f"Unexpected EOF reading skin-joint names in {llm_path}")
            raw_name = data[offset:offset + 64]
            offset += 64
            skin_joint_names.append(raw_name.split(b"\x00", 1)[0].decode("utf-8", errors="strict"))

    mesh = MeshData(
        name=name or llm_path.stem,
        positions=positions.astype(np.float32),
        uvs=uvs.astype(np.float32),
        normals=normals.astype(np.float32),
        face_vertex_indices=faces,
        face_uv_indices=faces.copy(),
        face_normal_indices=faces.copy(),
        object_transform=_mesh_object_transform(position, rotation_angles, scale),
        legacy_skin_weights=legacy_weights.astype(np.float32) if legacy_weights is not None else None,
        skin_joint_names=skin_joint_names,
    )
    # The legacy file format specifies rotationOrder as ignored (zero in shipped assets).
    # Preserve it in a lightweight attribute for audit/debug tooling.
    mesh.llm_rotation_order = rotation_order
    mesh.validate()
    return mesh
