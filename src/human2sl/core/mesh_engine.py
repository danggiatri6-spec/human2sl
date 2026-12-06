"""Mesh Engine: Wavefront OBJ I/O, group/submesh extraction, normal computation, and validation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from numpy.typing import NDArray

from human2sl.core.models import MeshData
from human2sl.logging_config import AssetLoadError, ValidationError

logger = logging.getLogger(__name__)


def _resolve_obj_index(raw_index: int, total_count: int) -> int:
    """Convert 1-based (or negative relative) OBJ index to 0-based index."""
    if raw_index > 0:
        return raw_index - 1
    if raw_index < 0:
        return total_count + raw_index
    raise AssetLoadError("OBJ indices cannot be 0")


def load_obj(path: str | Path) -> MeshData:
    """Load a Wavefront .obj file into MeshData, preserving v/vt/vn, groups, and materials."""
    obj_path = Path(path)
    if not obj_path.is_file():
        raise AssetLoadError(f"OBJ file not found: {obj_path}")

    positions: List[Tuple[float, float, float]] = []
    uvs: List[Tuple[float, float]] = []
    normals: List[Tuple[float, float, float]] = []

    face_v: List[Tuple[int, int, int]] = []
    face_vt: List[Tuple[int, int, int]] = []
    face_vn: List[Tuple[int, int, int]] = []
    face_groups: List[int] = []
    face_materials: List[int] = []

    group_names: List[str] = ["default"]
    group_map: Dict[str, int] = {"default": 0}
    current_group_idx = 0

    material_names: List[str] = ["default"]
    material_map: Dict[str, int] = {"default": 0}
    current_mat_idx = 0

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
        elif tag == "g" and len(parts) > 1:
            g_name = " ".join(parts[1:])
            if g_name not in group_map:
                group_map[g_name] = len(group_names)
                group_names.append(g_name)
            current_group_idx = group_map[g_name]
        elif tag == "usemtl" and len(parts) > 1:
            m_name = " ".join(parts[1:])
            if m_name not in material_map:
                material_map[m_name] = len(material_names)
                material_names.append(m_name)
            current_mat_idx = material_map[m_name]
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

            for i in range(1, len(poly_v) - 1):
                face_v.append((poly_v[0], poly_v[i], poly_v[i + 1]))
                face_vt.append((poly_vt[0], poly_vt[i], poly_vt[i + 1]))
                face_vn.append((poly_vn[0], poly_vn[i], poly_vn[i + 1]))
                face_groups.append(current_group_idx)
                face_materials.append(current_mat_idx)

    if not positions:
        raise AssetLoadError(f"OBJ file contains no vertices: {obj_path}")

    mesh = MeshData(
        name=mesh_name,
        positions=np.asarray(positions, dtype=np.float32),
        uvs=np.asarray(uvs, dtype=np.float32) if uvs else np.zeros((0, 2), dtype=np.float32),
        normals=(
            np.asarray(normals, dtype=np.float32) if normals else np.zeros((0, 3), dtype=np.float32)
        ),
        face_vertex_indices=(
            np.asarray(face_v, dtype=np.int32) if face_v else np.zeros((0, 3), dtype=np.int32)
        ),
        face_uv_indices=np.asarray(face_vt, dtype=np.int32) if (has_any_vt and face_vt) else None,
        face_normal_indices=(
            np.asarray(face_vn, dtype=np.int32) if (has_any_vn and face_vn) else None
        ),
        group_names=group_names,
        face_group_indices=np.asarray(face_groups, dtype=np.int32) if face_groups else None,
        material_names=material_names,
        face_material_indices=np.asarray(face_materials, dtype=np.int32) if face_materials else None,
    )

    if not mesh.has_normals and mesh.face_count > 0:
        mesh = compute_vertex_normals(mesh)

    mesh.validate()
    logger.info(
        "Loaded OBJ '%s': %d vertices, %d faces, %d UVs, %d groups",
        obj_path.name,
        mesh.vertex_count,
        mesh.face_count,
        mesh.uvs.shape[0],
        len(mesh.group_names),
    )
    return mesh


def extract_submesh_by_faces(
    mesh: MeshData,
    face_mask: NDArray[np.bool_],
    name: str,
) -> MeshData:
    """Extract a submesh from a boolean face mask, preserving independent v/vt/vn mappings."""
    if face_mask.shape != (mesh.face_count,):
        raise ValidationError(
            f"face_mask shape {face_mask.shape} does not match face_count {mesh.face_count}"
        )
    if not np.any(face_mask):
        raise ValidationError(f"Cannot extract empty submesh '{name}'")

    sub_fv = mesh.face_vertex_indices[face_mask]
    unique_v, inv_v = np.unique(sub_fv, return_inverse=True)
    new_positions = mesh.positions[unique_v]
    new_fv = inv_v.reshape(sub_fv.shape).astype(np.int32)

    source_v = (
        mesh.source_vertex_indices[unique_v]
        if mesh.source_vertex_indices is not None
        else unique_v.astype(np.int32)
    )

    # Independent UV re-indexing
    new_uvs = np.zeros((0, 2), dtype=np.float32)
    new_fuv = None
    source_uv = None
    if mesh.has_uvs and mesh.face_uv_indices is not None:
        sub_fuv = mesh.face_uv_indices[face_mask]
        valid_mask = sub_fuv >= 0
        if np.any(valid_mask):
            unique_uv, inv_uv = np.unique(sub_fuv[valid_mask], return_inverse=True)
            new_uvs = mesh.uvs[unique_uv]
            new_fuv = np.full(sub_fuv.shape, -1, dtype=np.int32)
            new_fuv[valid_mask] = inv_uv.astype(np.int32)
            source_uv = (
                mesh.source_uv_indices[unique_uv]
                if mesh.source_uv_indices is not None
                else unique_uv.astype(np.int32)
            )

    # Independent normal re-indexing
    new_norms = np.zeros((0, 3), dtype=np.float32)
    new_fn = None
    if mesh.has_normals and mesh.face_normal_indices is not None:
        sub_fn = mesh.face_normal_indices[face_mask]
        valid_n = sub_fn >= 0
        if np.any(valid_n):
            unique_n, inv_n = np.unique(sub_fn[valid_n], return_inverse=True)
            new_norms = mesh.normals[unique_n]
            new_fn = np.full(sub_fn.shape, -1, dtype=np.int32)
            new_fn[valid_n] = inv_n.astype(np.int32)

    new_fg = mesh.face_group_indices[face_mask] if mesh.face_group_indices is not None else None
    new_fm = mesh.face_material_indices[face_mask] if mesh.face_material_indices is not None else None

    sub = MeshData(
        name=name,
        positions=new_positions,
        uvs=new_uvs,
        normals=new_norms,
        face_vertex_indices=new_fv,
        face_uv_indices=new_fuv,
        face_normal_indices=new_fn,
        group_names=list(mesh.group_names),
        face_group_indices=new_fg,
        material_names=list(mesh.material_names),
        face_material_indices=new_fm,
        source_vertex_indices=source_v,
        source_uv_indices=source_uv,
    )
    sub.validate()
    return sub


def extract_group(mesh: MeshData, group_name: str) -> MeshData:
    """Extract a named OBJ group (e.g. 'body' from MakeHuman base.obj)."""
    if group_name not in mesh.group_names or mesh.face_group_indices is None:
        raise ValidationError(f"Group '{group_name}' not found in mesh '{mesh.name}'")
    g_idx = mesh.group_names.index(group_name)
    mask = mesh.face_group_indices == g_idx
    return extract_submesh_by_faces(mesh, mask, name=group_name)


def compute_vertex_normals(mesh: MeshData) -> MeshData:
    """Compute smooth per-vertex normals when an OBJ lacks vn records."""
    if mesh.face_count == 0 or mesh.vertex_count == 0:
        return mesh

    v_pos = mesh.positions
    tris = v_pos[mesh.face_vertex_indices]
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
        group_names=mesh.group_names,
        face_group_indices=mesh.face_group_indices,
        material_names=mesh.material_names,
        face_material_indices=mesh.face_material_indices,
        source_vertex_indices=mesh.source_vertex_indices,
        source_uv_indices=mesh.source_uv_indices,
    )


def save_obj(mesh: MeshData, path: str | Path) -> Path:
    """Write MeshData to a Wavefront .obj file."""
    mesh.validate()
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines: List[str] = ["# Exported by human2sl", f"o {mesh.name}"]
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
