"""Mesh Engine: Wavefront OBJ I/O, normal computation, and mesh validation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np

from human2sl.core.models import MeshData
from human2sl.logging_config import AssetLoadError

logger = logging.getLogger(__name__)


def _resolve_obj_index(raw_index: int, total_count: int) -> int:
    """Convert 1-based (or negative relative) OBJ index to 0-based index."""
    if raw_index > 0:
        return raw_index - 1
    if raw_index < 0:
        return total_count + raw_index
    raise AssetLoadError("OBJ indices cannot be 0")


def load_obj(path: str | Path) -> MeshData:
    """Load a Wavefront .obj file into MeshData, preserving v/vt/vn index relationships."""
    obj_path = Path(path)
    if not obj_path.is_file():
        raise AssetLoadError(f"OBJ file not found: {obj_path}")

    positions: List[Tuple[float, float, float]] = []
    uvs: List[Tuple[float, float]] = []
    normals: List[Tuple[float, float, float]] = []

    face_v: List[Tuple[int, int, int]] = []
    face_vt: List[Tuple[int, int, int]] = []
    face_vn: List[Tuple[int, int, int]] = []
    has_any_vt = False
    has_any_vn = False
    mesh_name = obj_path.stem

    try:
        text = obj_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise AssetLoadError(f"Failed to read OBJ file {obj_path}: {exc}") from exc

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        parts = line.split()
        tag = parts[0]

        if tag == "o" and len(parts) > 1 and mesh_name == obj_path.stem:
            mesh_name = parts[1]
        elif tag == "v" and len(parts) >= 4:
            positions.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif tag == "vt" and len(parts) >= 3:
            uvs.append((float(parts[1]), float(parts[2])))
        elif tag == "vn" and len(parts) >= 4:
            normals.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif tag == "f" and len(parts) >= 4:
            poly_v: List[int] = []
            poly_vt: List[int] = []
            poly_vn: List[int] = []
            for token in parts[1:]:
                comps = token.split("/")
                try:
                    v_idx = _resolve_obj_index(int(comps[0]), len(positions))
                except (ValueError, IndexError) as exc:
                    raise AssetLoadError(
                        f"Invalid vertex index at {obj_path}:{line_no}: {token}"
                    ) from exc
                poly_v.append(v_idx)

                if len(comps) > 1 and comps[1]:
                    has_any_vt = True
                    poly_vt.append(_resolve_obj_index(int(comps[1]), len(uvs)))
                else:
                    poly_vt.append(-1)

                if len(comps) > 2 and comps[2]:
                    has_any_vn = True
                    poly_vn.append(_resolve_obj_index(int(comps[2]), len(normals)))
                else:
                    poly_vn.append(-1)

            # Fan triangulation for quads and n-gons
            for i in range(1, len(poly_v) - 1):
                face_v.append((poly_v[0], poly_v[i], poly_v[i + 1]))
                face_vt.append((poly_vt[0], poly_vt[i], poly_vt[i + 1]))
                face_vn.append((poly_vn[0], poly_vn[i], poly_vn[i + 1]))

    if not positions:
        raise AssetLoadError(f"OBJ file contains no vertices: {obj_path}")

    mesh = MeshData(
        name=mesh_name,
        positions=np.asarray(positions, dtype=np.float32),
        uvs=np.asarray(uvs, dtype=np.float32) if uvs else np.zeros((0, 2), dtype=np.float32),
        normals=(
            np.asarray(normals, dtype=np.float32) if normals else np.zeros((0, 3), dtype=np.float32)
        ),
        face_vertex_indices=np.asarray(face_v, dtype=np.int32)
        if face_v
        else np.zeros((0, 3), dtype=np.int32),
        face_uv_indices=np.asarray(face_vt, dtype=np.int32) if (has_any_vt and face_vt) else None,
        face_normal_indices=(
            np.asarray(face_vn, dtype=np.int32) if (has_any_vn and face_vn) else None
        ),
    )

    if not mesh.has_normals and mesh.face_count > 0:
        mesh = compute_vertex_normals(mesh)

    mesh.validate()
    logger.info(
        "Loaded OBJ '%s': %d vertices, %d faces, %d UVs",
        obj_path.name,
        mesh.vertex_count,
        mesh.face_count,
        mesh.uvs.shape[0],
    )
    return mesh


def compute_vertex_normals(mesh: MeshData) -> MeshData:
    """Compute smooth per-vertex normals when an OBJ lacks vn records."""
    if mesh.face_count == 0 or mesh.vertex_count == 0:
        return mesh

    v_pos = mesh.positions
    tris = v_pos[mesh.face_vertex_indices]  # (F, 3, 3)
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    face_normals = np.cross(e1, e2)

    accum = np.zeros_like(v_pos, dtype=np.float32)
    for corner in range(3):
        np.add.at(accum, mesh.face_vertex_indices[:, corner], face_normals)

    lengths = np.linalg.norm(accum, axis=1, keepdims=True)
    safe_lengths = np.where(lengths > 1e-8, lengths, 1.0)
    unit_normals = (accum / safe_lengths).astype(np.float32)

    return MeshData(
        name=mesh.name,
        positions=mesh.positions,
        uvs=mesh.uvs,
        normals=unit_normals,
        face_vertex_indices=mesh.face_vertex_indices,
        face_uv_indices=mesh.face_uv_indices,
        face_normal_indices=mesh.face_vertex_indices.copy(),
        material_names=mesh.material_names,
    )


def save_obj(mesh: MeshData, path: str | Path) -> Path:
    """Write MeshData to a Wavefront .obj file."""
    mesh.validate()
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines: List[str] = [f"# Exported by human2sl", f"o {mesh.name}"]
    for vx, vy, vz in mesh.positions:
        lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}")
    for u, v in mesh.uvs:
        lines.append(f"vt {u:.6f} {v:.6f}")
    for nx, ny, nz in mesh.normals:
        lines.append(f"vn {nx:.6f} {ny:.6f} {nz:.6f}")

    has_vt = mesh.has_uvs
    has_vn = mesh.has_normals
    for f_idx in range(mesh.face_count):
        tokens: List[str] = []
        for c in range(3):
            vi = int(mesh.face_vertex_indices[f_idx, c]) + 1
            vti = int(mesh.face_uv_indices[f_idx, c]) + 1 if has_vt else 0
            vni = int(mesh.face_normal_indices[f_idx, c]) + 1 if has_vn else 0
            if has_vt and has_vn and vti > 0 and vni > 0:
                tokens.append(f"{vi}/{vti}/{vni}")
            elif has_vt and vti > 0:
                tokens.append(f"{vi}/{vti}")
            elif has_vn and vni > 0:
                tokens.append(f"{vi}//{vni}")
            else:
                tokens.append(f"{vi}")
        lines.append("f " + " ".join(tokens))

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
