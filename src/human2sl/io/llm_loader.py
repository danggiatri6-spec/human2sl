"""Linden Binary Mesh (.llm) loader for official Second Life Classic Avatar assets."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Tuple

import numpy as np

from human2sl.core.models import MeshData
from human2sl.logging_config import AssetLoadError

LLM_HEADER = b"Linden Binary Mesh 1.0\x00\x00"


def load_llm(path: str | Path, name: str | None = None) -> MeshData:
    """Parse an official Second Life Linden Binary Mesh (.llm) file into MeshData."""
    llm_path = Path(path)
    if not llm_path.is_file():
        raise AssetLoadError(f"LLM file not found: {llm_path}")

    data = llm_path.read_bytes()
    if len(data) < 64 or data[:24] != LLM_HEADER:
        raise AssetLoadError(f"Invalid Linden Binary Mesh header in {llm_path}")

    offset = 24
    has_weights, has_detail_uvs = struct.unpack_from("<BB", data, offset)
    offset += 2

    # position (3f), rotationAngles (3f), rotationOrder (B), scale (3f)
    offset += 12 + 12 + 1 + 12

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
    if has_weights:
        _weights = _read_f32(num_verts)

    if offset + 2 > len(data):
        raise AssetLoadError(f"Unexpected EOF reading face count in {llm_path}")
    (num_faces,) = struct.unpack_from("<H", data, offset)
    offset += 2

    face_bytes = num_faces * 3 * 2
    if offset + face_bytes > len(data):
        raise AssetLoadError(f"Unexpected EOF reading {num_faces} faces in {llm_path}")
    faces = np.frombuffer(data, dtype="<u2", count=num_faces * 3, offset=offset).astype(np.int32).reshape((num_faces, 3))

    mesh = MeshData(
        name=name or llm_path.stem,
        positions=positions.astype(np.float32),
        uvs=uvs.astype(np.float32),
        normals=normals.astype(np.float32),
        face_vertex_indices=faces,
        face_uv_indices=faces.copy(),
        face_normal_indices=faces.copy(),
    )
    mesh.validate()
    return mesh
