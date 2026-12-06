"""Seam-Aware SL UV Relayout & Unified 2D Texture Baking.

Projects MakeHuman vertices (already registered to SL Z-up T-pose via canonical
landmarks + Laplacian shrinkwrap) onto the official Second Life head / upper /
lower UV atlases with:
- Strict left/right side isolation (preventing cross-leg and cross-hand hits);
- Exclusion of tiny internal SL head mouth/teeth/tongue UV islands;
- Welded shared per-vertex UVs for interior faces;
- Single-chart projection for faces straddling an SL UV seam (zero cross-atlas stretching);
- Direct single-source 2D triangle baking (uv_sl -> uv_mh) so exported .dae meshes
  and exported SL skin PNGs share the exact same UV correspondence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from human2sl.core.head_uv_diagnostics import compute_uv_islands
from human2sl.core.mesh_engine import compute_vertex_normals
from human2sl.core.models import MeshData, TextureData
from human2sl.core.texture_remap import (
    TextureRemapResult,
    _closest_points_batch,
    _finalize_remap_result,
    _outward_normals,
    _sample_bilinear,
)
from human2sl.logging_config import ValidationError


@dataclass
class UVRelayoutReport:
    """Per-region statistics of a seam-aware UV relayout."""

    region_face_counts: Dict[str, int]
    unmatched_fallback_faces: int
    mean_match_distance_m: float
    max_match_distance_m: float
    seam_split_faces: int = 0


def _project_points_to_tris(
    pts: NDArray[np.float32],
    nrms: NDArray[np.float32],
    sa: NDArray[np.float32],
    sb: NDArray[np.float32],
    sc: NDArray[np.float32],
    sn: NDArray[np.float32],
    s_cent: NDArray[np.float32],
    k_candidates: int = 16,
    min_normal_cos: float = 0.15,
    max_distance_m: float = 0.10,
    enforce_lr_side: bool = True,
) -> Tuple[NDArray[np.int32], NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]:
    """Project (N, 3) points with normals onto triangles via cKDTree, returning (tri_idx, bary, dist2, ok)."""
    from scipy.spatial import cKDTree

    n_pts = pts.shape[0]
    k = min(k_candidates, sa.shape[0])
    tree = cKDTree(s_cent)
    _, all_cand = tree.query(pts, k=k)
    if k == 1:
        all_cand = all_cand[:, None]
    all_cand = np.asarray(all_cand, dtype=np.int32)

    best_tri = np.zeros(n_pts, dtype=np.int32)
    best_bary = np.full((n_pts, 3), 1.0 / 3.0, dtype=np.float32)
    best_d2 = np.full(n_pts, np.inf, dtype=np.float32)
    best_ok = np.zeros(n_pts, dtype=bool)
    max_d2 = max_distance_m * max_distance_m

    chunk = 4096
    for s in range(0, n_pts, chunk):
        e = min(n_pts, s + chunk)
        c = e - s
        cand = all_cand[s:e]
        flat = cand.reshape(-1)
        p_rep = np.repeat(pts[s:e], k, axis=0)
        bary, d2 = _closest_points_batch(p_rep, sa[flat], sb[flat], sc[flat])
        dots = np.sum(np.repeat(nrms[s:e], k, axis=0) * sn[flat], axis=1)

        d2m = d2.reshape(c, k)
        bm = bary.reshape(c, k, 3)
        dm = dots.reshape(c, k)

        lr_ok = np.ones(c * k, dtype=bool)
        if enforce_lr_side:
            py = p_rep[:, 1]
            sy = s_cent[flat, 1]
            lr_ok = (np.abs(py) <= 0.015) | (py * sy >= -0.005)
        lr_mat = lr_ok.reshape(c, k)

        fb_d2m = np.where(lr_mat, d2m, d2m + 10.0)
        fi = np.argmin(fb_d2m, axis=1)
        fb_tri = cand[np.arange(c), fi]
        fb_b = bm[np.arange(c), fi]
        fb_d = d2m[np.arange(c), fi]

        valid = lr_mat & (dm >= min_normal_cos) & (d2m <= max_d2)
        masked = np.where(valid, d2m, np.inf)
        bi = np.argmin(masked, axis=1)
        bd = masked[np.arange(c), bi]
        ok = np.isfinite(bd)

        best_tri[s:e] = np.where(ok, cand[np.arange(c), bi], fb_tri)
        best_bary[s:e] = np.where(ok[:, None], bm[np.arange(c), bi], fb_b)
        best_d2[s:e] = np.where(ok, bd, fb_d)
        best_ok[s:e] = ok

    return best_tri, best_bary, best_d2, best_ok


def relayout_uvs_to_sl(
    mh_mesh: MeshData,
    sl_meshes: Dict[str, MeshData],
    k_candidates: int = 16,
    min_normal_cos: float = 0.15,
    max_distance_m: float = 0.10,
    seam_uv_threshold: float = 0.15,
    enforce_lr_side: bool = True,
) -> Tuple[Dict[str, MeshData], UVRelayoutReport]:
    """Return one MeshData per SL region carrying welded, seam-aware SL-layout UVs.

    mh_mesh must already be aligned to the SL Z-up T-pose (same space as sl_meshes).
    """
    if not sl_meshes:
        raise ValidationError("relayout_uvs_to_sl requires at least one SL region mesh.")
    for name, m in sl_meshes.items():
        if not m.has_uvs or m.face_uv_indices is None:
            raise ValidationError(f"SL region mesh '{name}' has no UVs.")

    region_names: List[str] = list(sl_meshes.keys())

    # Flatten SL triangles across all requested regions with global island IDs
    t_a, t_b, t_c, t_n, t_uv, t_reg, t_isl = [], [], [], [], [], [], []
    isl_offset = 0
    for ri, name in enumerate(region_names):
        m = sl_meshes[name]
        f = m.face_vertex_indices
        fuv = m.face_uv_indices
        islands, f2i = compute_uv_islands(m)

        # Exclude tiny internal mouth/teeth/tongue islands on SL head
        if name == "head":
            keep_ids = [idx for idx, isl in enumerate(islands) if len(isl) >= 100]
            keep_mask = np.isin(f2i, keep_ids) if keep_ids else np.ones(f.shape[0], dtype=bool)
            if np.any(keep_mask):
                f = f[keep_mask]
                fuv = fuv[keep_mask]
                face_isl = (f2i[keep_mask] + isl_offset).astype(np.int32)
            else:
                face_isl = (f2i + isl_offset).astype(np.int32)
        else:
            face_isl = (f2i + isl_offset).astype(np.int32)

        isl_offset += len(islands) + 1
        fn, _ = _outward_normals(m.positions, f)
        t_a.append(m.positions[f[:, 0]])
        t_b.append(m.positions[f[:, 1]])
        t_c.append(m.positions[f[:, 2]])
        t_n.append(fn)
        t_uv.append(m.uvs[fuv])
        t_reg.append(np.full(f.shape[0], ri, dtype=np.int32))
        t_isl.append(face_isl)

    sa = np.concatenate(t_a).astype(np.float32)
    sb = np.concatenate(t_b).astype(np.float32)
    sc = np.concatenate(t_c).astype(np.float32)
    sn = np.concatenate(t_n).astype(np.float32)
    suv = np.concatenate(t_uv).astype(np.float32)
    sreg = np.concatenate(t_reg)
    sisl = np.concatenate(t_isl)
    s_cent = (sa + sb + sc) / 3.0

    mh_f = mh_mesh.face_vertex_indices
    mh_pos = mh_mesh.positions
    _, mh_vn = _outward_normals(mh_pos, mh_f)

    # 1. Project every MakeHuman vertex onto SL triangles -> welded UV + island + region
    v_tri, v_bary, v_d2, v_ok = _project_points_to_tris(
        mh_pos, mh_vn, sa, sb, sc, sn, s_cent,
        k_candidates=k_candidates, min_normal_cos=min_normal_cos,
        max_distance_m=max_distance_m, enforce_lr_side=enforce_lr_side,
    )
    v_uv = (
        v_bary[:, 0:1] * suv[v_tri, 0, :]
        + v_bary[:, 1:2] * suv[v_tri, 1, :]
        + v_bary[:, 2:3] * suv[v_tri, 2, :]
    ).astype(np.float32)
    v_reg = sreg[v_tri]
    v_isl = sisl[v_tri]

    # 2. Assign each MakeHuman face: use welded vertex UVs when all 3 corners lie on same chart;
    #    re-project seam-crossing faces onto a single consistent SL UV island.
    n_faces = mh_f.shape[0]
    corner_uv = v_uv[mh_f]  # (F, 3, 2)
    f_reg_v = v_reg[mh_f]   # (F, 3)
    f_isl_v = v_isl[mh_f]   # (F, 3)

    # Majority region per face
    face_region = np.where(
        (f_reg_v[:, 0] == f_reg_v[:, 1]) | (f_reg_v[:, 0] == f_reg_v[:, 2]),
        f_reg_v[:, 0],
        f_reg_v[:, 1],
    )

    same_isl = (f_isl_v[:, 0] == f_isl_v[:, 1]) & (f_isl_v[:, 1] == f_isl_v[:, 2])
    e01 = np.linalg.norm(corner_uv[:, 1] - corner_uv[:, 0], axis=1)
    e12 = np.linalg.norm(corner_uv[:, 2] - corner_uv[:, 1], axis=1)
    e20 = np.linalg.norm(corner_uv[:, 0] - corner_uv[:, 2], axis=1)
    max_edge = np.maximum(np.maximum(e01, e12), e20)
    seam_faces = np.where((~same_isl) | (max_edge > seam_uv_threshold))[0]

    # Pre-index triangles per SL UV island for fast single-chart seam projection
    isl_to_tris: Dict[int, NDArray[np.int32]] = {}
    for uid in np.unique(sisl):
        isl_to_tris[int(uid)] = np.where(sisl == uid)[0].astype(np.int32)

    for fi in seam_faces:
        v_ids = mh_f[fi]
        # Pick the dominant island among the 3 vertices belonging to face_region[fi]
        r_id = int(face_region[fi])
        cand_isls = [int(f_isl_v[fi, c]) for c in range(3) if int(f_reg_v[fi, c]) == r_id]
        target_isl = cand_isls[0] if cand_isls else int(f_isl_v[fi, 0])
        tris = isl_to_tris.get(target_isl)
        if tris is None or len(tris) == 0:
            continue
        pts3 = mh_pos[v_ids]
        # Project all 3 corners onto the closest triangle inside target_isl
        d2c = np.sum((pts3[:, None, :] - s_cent[tris][None, :, :]) ** 2, axis=2)
        k_loc = min(8, len(tris))
        loc_cand = np.argpartition(d2c, k_loc - 1, axis=1)[:, :k_loc]
        for c in range(3):
            ct = tris[loc_cand[c]]
            b_c, d2_c = _closest_points_batch(
                np.repeat(pts3[c : c + 1], k_loc, axis=0), sa[ct], sb[ct], sc[ct]
            )
            best_j = int(np.argmin(d2_c))
            win_t = ct[best_j]
            wb = b_c[best_j]
            corner_uv[fi, c] = wb[0] * suv[win_t, 0] + wb[1] * suv[win_t, 1] + wb[2] * suv[win_t, 2]

    corner_uv = np.clip(corner_uv, 0.0, 1.0)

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

        # Weld identical UVs within 1e-5 so interior faces share UV vertices cleanly
        raw_uvs = corner_uv[sel].reshape(-1, 2)
        quant = np.round(raw_uvs * 1e5).astype(np.int64)
        _, uniq_idx, uv_inv = np.unique(quant, axis=0, return_index=True, return_inverse=True)
        welded_uvs = raw_uvs[uniq_idx].astype(np.float32)
        face_uv = uv_inv.reshape(-1, 3).astype(np.int32)

        part = MeshData(
            name=f"{mh_mesh.name}_{name}",
            positions=mh_pos[used].astype(np.float32),
            uvs=welded_uvs,
            face_vertex_indices=new_faces,
            face_uv_indices=face_uv,
            source_vertex_indices=(
                mh_mesh.source_vertex_indices[used].astype(np.int32)
                if mh_mesh.source_vertex_indices is not None
                else used.astype(np.int32)
            ),
        )
        out[name] = compute_vertex_normals(part)

    unmatched_faces = int(np.sum(~np.all(v_ok[mh_f], axis=1)))
    report = UVRelayoutReport(
        region_face_counts=counts,
        unmatched_fallback_faces=unmatched_faces,
        mean_match_distance_m=float(np.sqrt(v_d2).mean()),
        max_match_distance_m=float(np.sqrt(v_d2).max()),
        seam_split_faces=int(len(seam_faces)),
    )
    return out, report


def bake_texture_from_sl_uv_relayout(
    source_texture: TextureData,
    mh_aligned_mesh: MeshData,
    sl_mesh: MeshData,
    region_name: str,
    target_size: int = 1024,
    supersample: int = 2,
    valid_source_faces: Optional[NDArray[np.bool_]] = None,
    padding_iterations: int = 10,
    island_mask: Optional[NDArray[np.int32]] = None,
    protected_mask: Optional[NDArray[np.bool_]] = None,
    keep_native_blank_transparent: bool = True,
    enable_trace: bool = False,
) -> TextureRemapResult:
    """Unified single-source 2D baker: relayout MH UVs to SL atlas, then rasterize (uv_sl -> uv_mh)."""
    if not mh_aligned_mesh.has_uvs or mh_aligned_mesh.face_uv_indices is None:
        raise ValidationError(f"Source mesh '{mh_aligned_mesh.name}' has no UVs.")

    # Filter out non-skin faces (e.g. MH internal red eye/mouth islands) before relayout
    mh_f = mh_aligned_mesh.face_vertex_indices
    mh_fuv = mh_aligned_mesh.face_uv_indices
    if valid_source_faces is not None:
        keep = valid_source_faces
        sub_mesh = MeshData(
            name=mh_aligned_mesh.name,
            positions=mh_aligned_mesh.positions,
            uvs=mh_aligned_mesh.uvs,
            face_vertex_indices=mh_f[keep],
            face_uv_indices=mh_fuv[keep],
        )
        src_mh_uv_tris = mh_aligned_mesh.uvs[mh_fuv[keep]]  # (F_keep, 3, 2)
    else:
        sub_mesh = mh_aligned_mesh
        src_mh_uv_tris = mh_aligned_mesh.uvs[mh_fuv]

    parts, _ = relayout_uvs_to_sl(sub_mesh, {region_name: sl_mesh})
    relaid = parts[region_name]
    tgt_sl_uv_tris = relaid.uvs[relaid.face_uv_indices]  # (F_keep, 3, 2)

    src_f = source_texture.pixels.astype(np.float32)
    if src_f.ndim == 2:
        src_f = np.repeat(src_f[..., None], 4, axis=2)
    elif src_f.shape[2] == 3:
        alpha = np.full((*src_f.shape[:2], 1), 255.0, dtype=np.float32)
        src_f = np.concatenate([src_f, alpha], axis=2)

    accum_color = np.zeros((target_size, target_size, 4), dtype=np.float32)
    accum_weight = np.zeros((target_size, target_size), dtype=np.float32)
    source_oob_mask = np.zeros((target_size, target_size), dtype=bool) if enable_trace else None

    sub_offsets = (
        [(0.5, 0.5)]
        if supersample == 1
        else [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]
    )

    for fi in range(tgt_sl_uv_tris.shape[0]):
        t_uv = tgt_sl_uv_tris[fi]
        s_uv = src_mh_uv_tris[fi]

        # Guard against any residual stretched UV triangle across a seam
        if (
            np.linalg.norm(t_uv[1] - t_uv[0]) > 0.18
            or np.linalg.norm(t_uv[2] - t_uv[1]) > 0.18
            or np.linalg.norm(t_uv[0] - t_uv[2]) > 0.18
        ):
            continue

        px = t_uv[:, 0] * (target_size - 1)
        py = (1.0 - t_uv[:, 1]) * (target_size - 1)
        x0 = max(0, int(np.floor(px.min())))
        x1 = min(target_size - 1, int(np.ceil(px.max())))
        y0 = max(0, int(np.floor(py.min())))
        y1 = min(target_size - 1, int(np.ceil(py.max())))
        if x1 < x0 or y1 < y0:
            continue

        denom = (py[1] - py[2]) * (px[0] - px[2]) + (px[2] - px[1]) * (py[0] - py[2])
        if abs(denom) < 1e-8:
            continue

        xs_base = np.arange(x0, x1 + 1, dtype=np.float32)
        ys_base = np.arange(y0, y1 + 1, dtype=np.float32)

        for ox, oy in sub_offsets:
            gx, gy = np.meshgrid(xs_base + ox, ys_base + oy)
            w0 = ((py[1] - py[2]) * (gx - px[2]) + (px[2] - px[1]) * (gy - py[2])) / denom
            w1 = ((py[2] - py[0]) * (gx - px[2]) + (px[0] - px[2]) * (gy - py[2])) / denom
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue

            u_src = w0[inside] * s_uv[0, 0] + w1[inside] * s_uv[1, 0] + w2[inside] * s_uv[2, 0]
            v_src = w0[inside] * s_uv[0, 1] + w1[inside] * s_uv[1, 1] + w2[inside] * s_uv[2, 1]
            sampled = _sample_bilinear(src_f, u_src, v_src)
            accum_color[y0 : y1 + 1, x0 : x1 + 1][inside] += sampled
            accum_weight[y0 : y1 + 1, x0 : x1 + 1][inside] += 1.0
            if source_oob_mask is not None:
                oob = (u_src < 0.0) | (u_src > 1.0) | (v_src < 0.0) | (v_src > 1.0)
                if np.any(oob):
                    sub_oob = source_oob_mask[y0 : y1 + 1, x0 : x1 + 1]
                    tmp = sub_oob[inside]
                    tmp |= oob
                    sub_oob[inside] = tmp

    mapped_mask = accum_weight > 0
    canvas = np.zeros((target_size, target_size, 4), dtype=np.uint8)
    canvas[mapped_mask] = np.clip(
        accum_color[mapped_mask] / accum_weight[mapped_mask, None], 0, 255
    ).astype(np.uint8)

    return _finalize_remap_result(
        source_texture=source_texture,
        region_name=region_name,
        target_size=target_size,
        canvas=canvas,
        mapped_mask=mapped_mask,
        padding_iterations=padding_iterations,
        island_mask=island_mask,
        protected_mask=protected_mask,
        keep_native_blank_transparent=keep_native_blank_transparent,
        enable_trace=enable_trace,
        source_oob_mask=source_oob_mask,
    )
