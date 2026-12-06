"""UV Relayout: re-assign MakeHuman mesh UVs to the Second Life avatar UV layout.

Each MakeHuman face is matched (3D, normal-aware) to the closest Second Life
head / upper-body / lower-body triangle. Its corners then receive the UVs of that
SL triangle (via barycentric interpolation), so the exported mesh samples the
SL-layout skin textures (head / upper / lower) directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from numpy.typing import NDArray

from human2sl.core.models import MeshData
from human2sl.core.texture_remap import _closest_points_batch, _outward_normals
from human2sl.logging_config import ValidationError


@dataclass
class UVRelayoutReport:
    """Per-region statistics of a UV relayout."""

    region_face_counts: Dict[str, int]
    unmatched_fallback_faces: int
    mean_match_distance_m: float
    max_match_distance_m: float


def _barycentric_plane(
    p: NDArray[np.float32], a: NDArray[np.float32], b: NDArray[np.float32], c: NDArray[np.float32]
) -> NDArray[np.float32]:
    """Unclamped barycentric coords (N, 3) of points p projected on triangle planes (a, b, c)."""
    v0 = b - a
    v1 = c - a
    v2 = p - a
    d00 = np.sum(v0 * v0, axis=1)
    d01 = np.sum(v0 * v1, axis=1)
    d11 = np.sum(v1 * v1, axis=1)
    d20 = np.sum(v2 * v0, axis=1)
    d21 = np.sum(v2 * v1, axis=1)
    denom = np.maximum(d00 * d11 - d01 * d01, 1e-14)
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    return np.stack([u, v, w], axis=1).astype(np.float32)


def relayout_uvs_to_sl(
    mh_mesh: MeshData,
    sl_meshes: Dict[str, MeshData],
    k_candidates: int = 10,
    min_normal_cos: float = 0.2,
    max_distance_m: float = 0.10,
    bary_clamp: float = 0.35,
) -> Tuple[Dict[str, MeshData], UVRelayoutReport]:
    """Return one MeshData per SL region carrying SL-layout UVs.

    mh_mesh must already be aligned to the SL Z-up T-pose (same space as sl_meshes).
    """
    if not sl_meshes:
        raise ValidationError("relayout_uvs_to_sl requires at least one SL region mesh.")
    for name, m in sl_meshes.items():
        if not m.has_uvs or m.face_uv_indices is None:
            raise ValidationError(f"SL region mesh '{name}' has no UVs.")

    region_names: List[str] = list(sl_meshes.keys())

    # Flatten SL triangles of all regions
    t_a, t_b, t_c, t_n, t_uv, t_reg = [], [], [], [], [], []
    for ri, name in enumerate(region_names):
        m = sl_meshes[name]
        f = m.face_vertex_indices
        fn, _ = _outward_normals(m.positions, f)
        t_a.append(m.positions[f[:, 0]])
        t_b.append(m.positions[f[:, 1]])
        t_c.append(m.positions[f[:, 2]])
        t_n.append(fn)
        t_uv.append(m.uvs[m.face_uv_indices])  # (F, 3, 2)
        t_reg.append(np.full(f.shape[0], ri, dtype=np.int32))
    sa = np.concatenate(t_a).astype(np.float32)
    sb = np.concatenate(t_b).astype(np.float32)
    sc = np.concatenate(t_c).astype(np.float32)
    sn = np.concatenate(t_n).astype(np.float32)
    suv = np.concatenate(t_uv).astype(np.float32)
    sreg = np.concatenate(t_reg)
    s_cent = (sa + sb + sc) / 3.0

    mh_f = mh_mesh.face_vertex_indices
    mh_pos = mh_mesh.positions
    ma, mb, mc = mh_pos[mh_f[:, 0]], mh_pos[mh_f[:, 1]], mh_pos[mh_f[:, 2]]
    m_cent = (ma + mb + mc) / 3.0
    mn, _ = _outward_normals(mh_pos, mh_f)

    n_faces = mh_f.shape[0]
    k = min(k_candidates, sa.shape[0])
    best_tri = np.zeros(n_faces, dtype=np.int32)
    best_d2 = np.full(n_faces, np.inf, dtype=np.float32)
    best_ok = np.zeros(n_faces, dtype=bool)
    fb_tri = np.zeros(n_faces, dtype=np.int32)
    fb_d2 = np.full(n_faces, np.inf, dtype=np.float32)

    chunk = 512
    for s in range(0, n_faces, chunk):
        e = min(n_faces, s + chunk)
        d2c = np.sum((m_cent[s:e, None, :] - s_cent[None, :, :]) ** 2, axis=2)
        cand = np.argpartition(d2c, k - 1, axis=1)[:, :k]  # (C, k)
        c = e - s
        flat = cand.reshape(-1)
        pts = np.repeat(m_cent[s:e], k, axis=0)
        _, d2 = _closest_points_batch(pts, sa[flat], sb[flat], sc[flat])
        dots = np.sum(np.repeat(mn[s:e], k, axis=0) * sn[flat], axis=1)
        d2m = d2.reshape(c, k)
        dm = dots.reshape(c, k)

        # Fallback: nearest regardless of normal
        fi = np.argmin(d2m, axis=1)
        fb_tri[s:e] = cand[np.arange(c), fi]
        fb_d2[s:e] = d2m[np.arange(c), fi]

        valid = (dm >= min_normal_cos) & (d2m <= max_distance_m * max_distance_m)
        masked = np.where(valid, d2m, np.inf)
        bi = np.argmin(masked, axis=1)
        bd = masked[np.arange(c), bi]
        ok = np.isfinite(bd)
        best_tri[s:e] = np.where(ok, cand[np.arange(c), bi], fb_tri[s:e])
        best_d2[s:e] = np.where(ok, bd, fb_d2[s:e])
        best_ok[s:e] = ok

    # Per-corner UVs from barycentric coords in the matched SL triangle
    corner_uv = np.zeros((n_faces, 3, 2), dtype=np.float32)
    ta, tb, tc = sa[best_tri], sb[best_tri], sc[best_tri]
    for corner, pts in enumerate((ma, mb, mc)):
        bary = _barycentric_plane(pts, ta, tb, tc)
        bary = np.clip(bary, 0.0, 1.0)
        b_sum = np.sum(bary, axis=1, keepdims=True)
        bary = np.where(b_sum > 1e-8, bary / np.maximum(b_sum, 1e-8), 1.0 / 3.0)
        corner_uv[:, corner, :] = (
            bary[:, 0:1] * suv[best_tri, 0, :]
            + bary[:, 1:2] * suv[best_tri, 1, :]
            + bary[:, 2:3] * suv[best_tri, 2, :]
        )
    corner_uv = np.clip(corner_uv, 0.0, 1.0)

    face_region = sreg[best_tri]
    out: Dict[str, MeshData] = {}
    counts: Dict[str, int] = {}
    for ri, name in enumerate(region_names):
        sel = np.where(face_region == ri)[0]
        counts[name] = int(sel.shape[0])
        if sel.shape[0] == 0:
            continue
        faces = mh_f[sel]
        used, inverse = np.unique(faces.reshape(-1), return_inverse=True)
        new_faces = inverse.reshape(-1, 3).astype(np.int32)
        uvs = corner_uv[sel].reshape(-1, 2).astype(np.float32)
        face_uv = np.arange(uvs.shape[0], dtype=np.int32).reshape(-1, 3)
        part = MeshData(
            name=f"{mh_mesh.name}_{name}",
            positions=mh_pos[used].astype(np.float32),
            uvs=uvs,
            face_vertex_indices=new_faces,
            face_uv_indices=face_uv,
            source_vertex_indices=(
                mh_mesh.source_vertex_indices[used].astype(np.int32)
                if mh_mesh.source_vertex_indices is not None
                else used.astype(np.int32)
            ),
        )
        # Smooth per-vertex normals for the relaid-out region
        from human2sl.core.mesh_engine import compute_vertex_normals

        out[name] = compute_vertex_normals(part)

    report = UVRelayoutReport(
        region_face_counts=counts,
        unmatched_fallback_faces=int(np.sum(~best_ok)),
        mean_match_distance_m=float(np.sqrt(best_d2).mean()),
        max_match_distance_m=float(np.sqrt(best_d2).max()),
    )
    return out, report
