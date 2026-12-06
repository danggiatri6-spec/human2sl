"""Head/Body Split Engine: topological neck detection, head/body separation, and seam mapping."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from numpy.typing import NDArray

from human2sl.core.mesh_engine import extract_group, extract_submesh_by_faces
from human2sl.core.models import MeshData
from human2sl.logging_config import ValidationError


@dataclass
class NeckBoundaryMapping:
    """Exact vertex correspondence along the head-neck seam."""

    head_vertex_indices: NDArray[np.int32]
    body_vertex_indices: NDArray[np.int32]
    source_vertex_indices: NDArray[np.int32]
    positions: NDArray[np.float32]

    @property
    def boundary_vertex_count(self) -> int:
        return int(self.source_vertex_indices.shape[0])


@dataclass
class HeadBodySplitResult:
    """Result of splitting a humanoid mesh into head and body with seam correspondence."""

    source_mesh: MeshData
    head_mesh: MeshData
    body_mesh: MeshData
    neck_y: float
    neck_boundary: NeckBoundaryMapping


def _detect_neck_y(mesh: MeshData) -> float:
    """Detect anatomical neck constriction height via front-to-back depth minimum."""
    bmin, bmax = mesh.bounding_box()
    height = float(bmax[1] - bmin[1])
    if height <= 1e-6:
        raise ValidationError("Mesh has zero height; cannot detect neck.")

    pos = mesh.positions
    center_x = float((bmin[0] + bmax[0]) * 0.5)
    top_pts = pos[pos[:, 1] >= bmin[1] + 0.90 * height]
    if top_pts.shape[0] >= 4:
        head_width = float(top_pts[:, 0].max() - top_pts[:, 0].min())
    else:
        head_width = float(bmax[0] - bmin[0]) * 0.25
    central_mask = np.abs(pos[:, 0] - center_x) <= max(0.65 * head_width, 1e-4)

    # Scan upper torso -> head band (78% to 90% of mesh height)
    y_samples = np.linspace(bmin[1] + 0.78 * height, bmin[1] + 0.90 * height, 25)
    band_half = 0.015 * height

    best_y = float(bmin[1] + 0.85 * height)
    best_depth = float("inf")
    best_span = float("inf")

    for y_val in y_samples:
        slice_mask = central_mask & (np.abs(pos[:, 1] - y_val) <= band_half)
        if np.sum(slice_mask) < 6:
            continue
        pts = pos[slice_mask]
        span_x = float(pts[:, 0].max() - pts[:, 0].min())
        span_z = float(pts[:, 2].max() - pts[:, 2].min())
        span = span_x + span_z
        if span_z < best_depth - 1e-4 or (abs(span_z - best_depth) <= 1e-4 and span < best_span):
            best_depth = span_z
            best_span = span
            best_y = float(y_val)

    return best_y


def _largest_face_component(faces: NDArray[np.int32], candidate_indices: NDArray[np.int32]) -> NDArray[np.int32]:
    """Keep the largest vertex-connected component among candidate face indices."""
    if candidate_indices.size <= 1:
        return candidate_indices

    cand_set = set(int(i) for i in candidate_indices)
    vert_to_faces: Dict[int, List[int]] = {}
    for fi in candidate_indices:
        fi_int = int(fi)
        for v in faces[fi_int]:
            vert_to_faces.setdefault(int(v), []).append(fi_int)

    visited = set()
    best_comp: List[int] = []

    for start in candidate_indices:
        s_int = int(start)
        if s_int in visited:
            continue
        comp: List[int] = []
        q = deque([s_int])
        visited.add(s_int)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for v in faces[cur]:
                for nb in vert_to_faces.get(int(v), ()):
                    if nb in cand_set and nb not in visited:
                        visited.add(nb)
                        q.append(nb)
        if len(comp) > len(best_comp):
            best_comp = comp

    return np.asarray(best_comp, dtype=np.int32)


def split_head_and_body(mesh: MeshData) -> HeadBodySplitResult:
    """Split a humanoid mesh into head and body using neck constriction + connected components."""
    mesh.validate()
    working = extract_group(mesh, "body") if "body" in mesh.group_names else mesh

    if working.face_count < 4:
        raise ValidationError("Mesh has too few faces to split head and body.")

    neck_y = _detect_neck_y(working)
    tri_centers_y = working.positions[working.face_vertex_indices].mean(axis=1)[:, 1]

    raw_head_faces = np.where(tri_centers_y >= neck_y)[0].astype(np.int32)
    if raw_head_faces.size == 0 or raw_head_faces.size == working.face_count:
        raise ValidationError("Failed to partition mesh at neck boundary.")

    # Keep only the main connected head component; any stray islands stay with body
    head_faces = _largest_face_component(working.face_vertex_indices, raw_head_faces)
    head_mask = np.zeros(working.face_count, dtype=bool)
    head_mask[head_faces] = True
    body_mask = ~head_mask

    if not np.any(body_mask):
        raise ValidationError("Body partition is empty after connected-component filtering.")

    head_mesh = extract_submesh_by_faces(working, head_mask, name=f"{working.name}_head")
    body_mesh = extract_submesh_by_faces(working, body_mask, name=f"{working.name}_body")

    # Compute exact neck seam correspondence via shared source_vertex_indices
    assert head_mesh.source_vertex_indices is not None
    assert body_mesh.source_vertex_indices is not None

    head_src_map: Dict[int, int] = {
        int(src): idx for idx, src in enumerate(head_mesh.source_vertex_indices)
    }
    h_idx_list: List[int] = []
    b_idx_list: List[int] = []
    src_list: List[int] = []

    for b_idx, src in enumerate(body_mesh.source_vertex_indices):
        s_int = int(src)
        if s_int in head_src_map:
            h_idx_list.append(head_src_map[s_int])
            b_idx_list.append(b_idx)
            src_list.append(s_int)

    neck_boundary = NeckBoundaryMapping(
        head_vertex_indices=np.asarray(h_idx_list, dtype=np.int32),
        body_vertex_indices=np.asarray(b_idx_list, dtype=np.int32),
        source_vertex_indices=np.asarray(src_list, dtype=np.int32),
        positions=head_mesh.positions[h_idx_list] if h_idx_list else np.zeros((0, 3), dtype=np.float32),
    )

    return HeadBodySplitResult(
        source_mesh=working,
        head_mesh=head_mesh,
        body_mesh=body_mesh,
        neck_y=neck_y,
        neck_boundary=neck_boundary,
    )


def recombine_head_and_body(split: HeadBodySplitResult) -> MeshData:
    """Recombine head_mesh and body_mesh into one MeshData to verify spatial alignment."""
    h = split.head_mesh
    b = split.body_mesh

    positions = np.vstack([b.positions, h.positions]).astype(np.float32)
    b_v_offset = b.vertex_count
    combined_fv = np.vstack([b.face_vertex_indices, h.face_vertex_indices + b_v_offset]).astype(np.int32)

    uvs = np.zeros((0, 2), dtype=np.float32)
    combined_fuv = None
    if b.has_uvs and h.has_uvs and b.face_uv_indices is not None and h.face_uv_indices is not None:
        uvs = np.vstack([b.uvs, h.uvs]).astype(np.float32)
        b_uv_offset = b.uvs.shape[0]
        combined_fuv = np.vstack([b.face_uv_indices, h.face_uv_indices + b_uv_offset]).astype(np.int32)

    normals = np.zeros((0, 3), dtype=np.float32)
    combined_fn = None
    if b.has_normals and h.has_normals and b.face_normal_indices is not None and h.face_normal_indices is not None:
        normals = np.vstack([b.normals, h.normals]).astype(np.float32)
        b_n_offset = b.normals.shape[0]
        combined_fn = np.vstack([b.face_normal_indices, h.face_normal_indices + b_n_offset]).astype(np.int32)

    combined = MeshData(
        name=f"{split.source_mesh.name}_recombined",
        positions=positions,
        uvs=uvs,
        normals=normals,
        face_vertex_indices=combined_fv,
        face_uv_indices=combined_fuv,
        face_normal_indices=combined_fn,
    )
    combined.validate()
    return combined


def split_body_upper_lower(body_mesh: MeshData, waist_ratio: float = 0.62) -> Tuple[MeshData, MeshData]:
    """Partition an SL_Z_UP body mesh into (upper_mesh, lower_mesh) around the waist Z plane."""
    body_mesh.validate()
    bmin, bmax = body_mesh.bounding_box()
    z_span = float(bmax[2] - bmin[2])
    if z_span <= 1e-6:
        raise ValidationError("Body mesh has zero Z height for upper/lower split.")

    # Waist is ~62% of body height (from feet Z=0 to neck Z~1.43, waist ~0.89-0.95)
    waist_z = float(bmin[2] + waist_ratio * z_span)
    tri_cz = body_mesh.positions[body_mesh.face_vertex_indices].mean(axis=1)[:, 2]
    upper_mask = tri_cz >= waist_z
    lower_mask = ~upper_mask
    if not np.any(upper_mask) or not np.any(lower_mask):
        raise ValidationError("Failed to partition body mesh into upper and lower regions.")

    upper_mesh = extract_submesh_by_faces(body_mesh, upper_mask, name=f"{body_mesh.name}_upper")
    lower_mesh = extract_submesh_by_faces(body_mesh, lower_mask, name=f"{body_mesh.name}_lower")
    return upper_mesh, lower_mesh
