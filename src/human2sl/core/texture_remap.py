"""Texture Remapping Engine: triangle-level barycentric resampling, AA, padding, and hole detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from human2sl.core.head_uv_diagnostics import PixelSourceCategory
from human2sl.core.models import MeshData, TextureData
from human2sl.core.uv_mapping import UVMappingData, validate_uv_mapping
from human2sl.logging_config import ValidationError


@dataclass(frozen=True)
class TextureRemapReport:
    """Coverage and hole statistics for a remapped texture."""

    region_name: str
    target_size: int
    mapped_pixel_count: int
    padded_pixel_count: int
    hole_pixel_count: int
    coverage_ratio: float


@dataclass
class TextureRemapResult:
    """Output of triangle-level texture remapping."""

    remapped_texture: TextureData
    mapped_mask: NDArray[np.bool_]
    hole_mask: NDArray[np.bool_]
    hole_visualization: TextureData
    report: TextureRemapReport
    pixel_trace_map: Optional[NDArray[np.uint8]] = None
    pixel_trace_summary: Optional[Dict[str, int]] = None


def _sample_bilinear(
    src_pixels: NDArray[np.float32],
    u: NDArray[np.float32],
    v: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Bilinearly sample RGBA float32 source pixels at normalized (u, v) coordinates."""
    h, w, _ = src_pixels.shape
    u_clamped = np.clip(u, 0.0, 1.0)
    v_clamped = np.clip(v, 0.0, 1.0)

    fx = u_clamped * (w - 1)
    fy = (1.0 - v_clamped) * (h - 1)

    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    tx = (fx - x0)[..., None]
    ty = (fy - y0)[..., None]

    c00 = src_pixels[y0, x0]
    c10 = src_pixels[y0, x1]
    c01 = src_pixels[y1, x0]
    c11 = src_pixels[y1, x1]

    top = c00 * (1.0 - tx) + c10 * tx
    bot = c01 * (1.0 - tx) + c11 * tx
    return top * (1.0 - ty) + bot * ty


def _dilate_uv_padding(
    canvas: NDArray[np.uint8],
    mapped_mask: NDArray[np.bool_],
    iterations: int = 4,
    island_mask: NDArray[np.int32] | None = None,
    protected_mask: NDArray[np.bool_] | None = None,
    keep_native_blank_transparent: bool = False,
) -> Tuple[NDArray[np.uint8], NDArray[np.bool_]]:
    """Dilate UV island boundary colors into empty texels without crossing islands or protected masks."""
    out = canvas.copy()
    filled = mapped_mask.copy()
    h, w, _ = out.shape

    for _ in range(iterations):
        if np.all(filled):
            break
        accum = np.zeros((h, w, 4), dtype=np.float32)
        count = np.zeros((h, w), dtype=np.int32)

        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sy0, sy1 = max(0, -dy), min(h, h - dy)
            sx0, sx1 = max(0, -dx), min(w, w - dx)
            ty0, ty1 = max(0, dy), min(h, h + dy)
            tx0, tx1 = max(0, dx), min(w, w + dx)

            src_valid = filled[sy0:sy1, sx0:sx1]
            if island_mask is not None:
                s_isl = island_mask[sy0:sy1, sx0:sx1]
                t_isl = island_mask[ty0:ty1, tx0:tx1]
                if keep_native_blank_transparent:
                    src_valid = src_valid & (t_isl >= 0) & (s_isl == t_isl)
                else:
                    src_valid = src_valid & ((t_isl < 0) | (s_isl == t_isl))

            accum[ty0:ty1, tx0:tx1][src_valid] += out[sy0:sy1, sx0:sx1][src_valid]
            count[ty0:ty1, tx0:tx1] += src_valid.astype(np.int32)

        new_pixels = (~filled) & (count > 0)
        if protected_mask is not None:
            new_pixels &= ~protected_mask
        if keep_native_blank_transparent and island_mask is not None:
            new_pixels &= island_mask >= 0
        if not np.any(new_pixels):
            break
        out[new_pixels] = np.clip(accum[new_pixels] / count[new_pixels, None], 0, 255).astype(np.uint8)
        filled |= new_pixels

    # RGB-only edge bleed into transparent UV margin (preserves alpha=0 while preventing
    # black bilinear/mipmap seam lines in 3D viewers & Second Life).
    if keep_native_blank_transparent:
        rgb_filled = filled.copy()
        for _ in range(16):
            if np.all(rgb_filled):
                break
            accum_rgb = np.zeros((h, w, 3), dtype=np.float32)
            cnt_rgb = np.zeros((h, w), dtype=np.int32)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                sy0, sy1 = max(0, -dy), min(h, h - dy)
                sx0, sx1 = max(0, -dx), min(w, w - dx)
                ty0, ty1 = max(0, dy), min(h, h + dy)
                tx0, tx1 = max(0, dx), min(w, w + dx)
                src_ok = rgb_filled[sy0:sy1, sx0:sx1]
                accum_rgb[ty0:ty1, tx0:tx1][src_ok] += out[sy0:sy1, sx0:sx1, :3][src_ok]
                cnt_rgb[ty0:ty1, tx0:tx1] += src_ok.astype(np.int32)
            bleed = (~rgb_filled) & (cnt_rgb > 0)
            if protected_mask is not None:
                bleed &= ~protected_mask
            if not np.any(bleed):
                break
            out[bleed, :3] = np.clip(accum_rgb[bleed] / cnt_rgb[bleed, None], 0, 255).astype(np.uint8)
            rgb_filled |= bleed

    return out, filled


def _detect_uv_holes(mapped_mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Identify enclosed unmapped texel holes inside the mapped UV bounding region."""
    h, w = mapped_mask.shape
    if not np.any(mapped_mask):
        return np.ones((h, w), dtype=bool)

    ys, xs = np.where(mapped_mask)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())

    holes = np.zeros((h, w), dtype=bool)
    holes[y0 : y1 + 1, x0 : x1 + 1] = ~mapped_mask[y0 : y1 + 1, x0 : x1 + 1]
    return holes


def remap_texture(
    source_texture: TextureData,
    mapping: UVMappingData,
    region_name: str,
    target_size: int = 1024,
    supersample: int = 2,
    padding_iterations: int = 4,
    island_mask: NDArray[np.int32] | None = None,
    protected_mask: NDArray[np.bool_] | None = None,
    keep_native_blank_transparent: bool = False,
    enable_trace: bool = False,
) -> TextureRemapResult:
    """Remap source_texture into target UV space using triangle barycentric interpolation."""
    if target_size <= 0:
        raise ValidationError(f"target_size must be positive, got {target_size}")
    if supersample not in (1, 2):
        raise ValidationError(f"supersample must be 1 or 2, got {supersample}")

    validate_uv_mapping(mapping, strict_unit_square=True)
    reg = mapping.get_region(region_name)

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

    for tri in reg.triangle_mappings:
        px = tri.target_uvs[:, 0] * (target_size - 1)
        py = (1.0 - tri.target_uvs[:, 1]) * (target_size - 1)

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

            u_src = (
                w0[inside] * tri.source_uvs[0, 0]
                + w1[inside] * tri.source_uvs[1, 0]
                + w2[inside] * tri.source_uvs[2, 0]
            )
            v_src = (
                w0[inside] * tri.source_uvs[0, 1]
                + w1[inside] * tri.source_uvs[1, 1]
                + w2[inside] * tri.source_uvs[2, 1]
            )

            sampled = _sample_bilinear(src_f, u_src, v_src)
            sub_block_c = accum_color[y0 : y1 + 1, x0 : x1 + 1]
            sub_block_w = accum_weight[y0 : y1 + 1, x0 : x1 + 1]
            sub_block_c[inside] += sampled
            sub_block_w[inside] += 1.0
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


def _finalize_remap_result(
    source_texture: TextureData,
    region_name: str,
    target_size: int,
    canvas: NDArray[np.uint8],
    mapped_mask: NDArray[np.bool_],
    padding_iterations: int,
    island_mask: Optional[NDArray[np.int32]],
    protected_mask: Optional[NDArray[np.bool_]],
    keep_native_blank_transparent: bool,
    enable_trace: bool,
    source_oob_mask: Optional[NDArray[np.bool_]] = None,
) -> TextureRemapResult:
    """Apply UV padding, hole detection, and optional pixel tracing to a baked canvas."""
    padded_canvas, filled_mask = _dilate_uv_padding(
        canvas,
        mapped_mask,
        iterations=padding_iterations,
        island_mask=island_mask,
        protected_mask=protected_mask,
        keep_native_blank_transparent=keep_native_blank_transparent,
    )
    hole_mask = _detect_uv_holes(mapped_mask)

    vis = np.full((target_size, target_size, 4), (20, 24, 30, 255), dtype=np.uint8)
    vis[filled_mask & (~mapped_mask)] = (60, 140, 240, 255)
    vis[mapped_mask] = (60, 200, 120, 255)
    vis[hole_mask & (~filled_mask)] = (230, 60, 60, 255)

    mapped_count = int(np.sum(mapped_mask))
    padded_count = int(np.sum(filled_mask & (~mapped_mask)))
    hole_count = int(np.sum(hole_mask & (~filled_mask)))
    coverage = float(mapped_count / (target_size * target_size))

    trace_map: Optional[NDArray[np.uint8]] = None
    trace_summary: Optional[Dict[str, int]] = None
    if enable_trace:
        trace_map = np.full((target_size, target_size), int(PixelSourceCategory.NATIVE_UV_BLANK), dtype=np.uint8)
        if island_mask is not None:
            theo_mask = island_mask >= 0
            trace_map[theo_mask] = int(PixelSourceCategory.CORRESPONDENCE_INVALID)
        else:
            trace_map[hole_mask] = int(PixelSourceCategory.RASTERIZATION_GAP)
        trace_map[filled_mask & (~mapped_mask)] = int(PixelSourceCategory.PADDING_PIXEL)
        trace_map[mapped_mask] = int(PixelSourceCategory.SAMPLED_SUCCESSFULLY)
        if source_oob_mask is not None:
            trace_map[mapped_mask & source_oob_mask] = int(PixelSourceCategory.SOURCE_TEXTURE_OUT_OF_BOUNDS)
        if protected_mask is not None:
            trace_map[protected_mask] = int(PixelSourceCategory.PROTECTED_REGION)
        trace_summary = {
            cat.name.lower(): int(np.sum(trace_map == int(cat))) for cat in PixelSourceCategory
        }

    return TextureRemapResult(
        remapped_texture=TextureData(
            pixels=padded_canvas,
            name=f"{source_texture.name}_{region_name}_{target_size}",
        ),
        mapped_mask=mapped_mask,
        hole_mask=hole_mask & (~filled_mask),
        hole_visualization=TextureData(
            pixels=vis, name=f"{region_name}_{target_size}_holes"
        ),
        report=TextureRemapReport(
            region_name=region_name,
            target_size=target_size,
            mapped_pixel_count=mapped_count,
            padded_pixel_count=padded_count,
            hole_pixel_count=hole_count,
            coverage_ratio=coverage,
        ),
        pixel_trace_map=trace_map,
        pixel_trace_summary=trace_summary,
    )


def _outward_normals(verts: NDArray[np.float32], faces: NDArray[np.int32]) -> Tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute outward-oriented unit face normals and vertex normals (handles CW/CCW meshes)."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    center = verts.mean(axis=0)
    if np.sum((v0 - center) * fn) < 0.0:
        fn = -fn
    vn = np.zeros_like(verts, dtype=np.float32)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    fn_unit = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-8)
    vn_unit = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)
    return fn_unit.astype(np.float32), vn_unit.astype(np.float32)


def _closest_points_batch(
    pts: NDArray[np.float32],
    tri_a: NDArray[np.float32],
    tri_b: NDArray[np.float32],
    tri_c: NDArray[np.float32],
) -> Tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Vectorized closest point barycentric coords (N, 3) and squared distance (N,) on triangles."""
    ab = tri_b - tri_a
    ac = tri_c - tri_a
    ap = pts - tri_a
    d1 = np.sum(ab * ap, axis=1)
    d2 = np.sum(ac * ap, axis=1)
    bp = pts - tri_b
    d3 = np.sum(ab * bp, axis=1)
    d4 = np.sum(ac * bp, axis=1)
    cp = pts - tri_c
    d5 = np.sum(ab * cp, axis=1)
    d6 = np.sum(ac * cp, axis=1)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    denom = 1.0 / np.maximum(va + vb + vc, 1e-12)
    v = vb * denom
    w = vc * denom
    u = 1.0 - v - w

    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    u = np.where(m_a, 1.0, u); v = np.where(m_a, 0.0, v); w = np.where(m_a, 0.0, w)
    m_b = (~m_a) & (d3 >= 0.0) & (d4 <= d3)
    u = np.where(m_b, 0.0, u); v = np.where(m_b, 1.0, v); w = np.where(m_b, 0.0, w)
    m_ab = (~m_a) & (~m_b) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    t_ab = d1 / np.maximum(d1 - d3, 1e-12)
    u = np.where(m_ab, 1.0 - t_ab, u); v = np.where(m_ab, t_ab, v); w = np.where(m_ab, 0.0, w)
    m_c = (~m_a) & (~m_b) & (~m_ab) & (d6 >= 0.0) & (d5 <= d6)
    u = np.where(m_c, 0.0, u); v = np.where(m_c, 0.0, v); w = np.where(m_c, 1.0, w)
    m_ac = (~m_a) & (~m_b) & (~m_ab) & (~m_c) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    t_ac = d2 / np.maximum(d2 - d6, 1e-12)
    u = np.where(m_ac, 1.0 - t_ac, u); v = np.where(m_ac, 0.0, v); w = np.where(m_ac, t_ac, w)
    m_bc = (~m_a) & (~m_b) & (~m_ab) & (~m_c) & (~m_ac) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    t_bc = (d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1e-12)
    u = np.where(m_bc, 0.0, u); v = np.where(m_bc, 1.0 - t_bc, v); w = np.where(m_bc, t_bc, w)

    closest = u[:, None] * tri_a + v[:, None] * tri_b + w[:, None] * tri_c
    dist2 = np.sum((pts - closest) ** 2, axis=1)
    return np.stack([u, v, w], axis=1), dist2


def bake_texture_3d(
    source_texture: TextureData,
    source_mesh: MeshData,
    target_mesh: MeshData,
    region_name: str,
    target_size: int = 1024,
    max_distance_m: float = 0.10,
    min_normal_cos: float = 0.0,
    valid_source_faces: Optional[NDArray[np.bool_]] = None,
    padding_iterations: int = 8,
    island_mask: Optional[NDArray[np.int32]] = None,
    protected_mask: Optional[NDArray[np.bool_]] = None,
    keep_native_blank_transparent: bool = True,
    enable_trace: bool = False,
    k_vert: int = 24,
    enforce_lr_side: bool = True,
    exclude_small_target_islands: bool = False,
) -> TextureRemapResult:
    """Bake source_texture onto target_mesh UV space via per-pixel 3D surface projection."""
    if target_size <= 0:
        raise ValidationError(f"target_size must be positive, got {target_size}")
    if not source_mesh.has_uvs or source_mesh.face_uv_indices is None:
        raise ValidationError(f"Source mesh '{source_mesh.name}' has no UVs.")
    if not target_mesh.has_uvs or target_mesh.face_uv_indices is None:
        raise ValidationError(f"Target mesh '{target_mesh.name}' has no UVs.")

    src_f = source_texture.pixels.astype(np.float32)
    if src_f.ndim == 2:
        src_f = np.repeat(src_f[..., None], 4, axis=2)
    elif src_f.shape[2] == 3:
        alpha = np.full((*src_f.shape[:2], 1), 255.0, dtype=np.float32)
        src_f = np.concatenate([src_f, alpha], axis=2)

    _, sl_vn = _outward_normals(target_mesh.positions, target_mesh.face_vertex_indices)
    mh_fn_all, _ = _outward_normals(source_mesh.positions, source_mesh.face_vertex_indices)

    mh_faces = source_mesh.face_vertex_indices
    mh_fuv = source_mesh.face_uv_indices
    mh_fn = mh_fn_all
    if valid_source_faces is not None:
        mh_faces = mh_faces[valid_source_faces]
        mh_fuv = mh_fuv[valid_source_faces]
        mh_fn = mh_fn[valid_source_faces]

    mh_v0 = source_mesh.positions[mh_faces[:, 0]]
    mh_v1 = source_mesh.positions[mh_faces[:, 1]]
    mh_v2 = source_mesh.positions[mh_faces[:, 2]]
    mh_cent = (mh_v0 + mh_v1 + mh_v2) / 3.0

    mh_uv0 = source_mesh.uvs[mh_fuv[:, 0]]
    mh_uv1 = source_mesh.uvs[mh_fuv[:, 1]]
    mh_uv2 = source_mesh.uvs[mh_fuv[:, 2]]

    k = min(k_vert, len(mh_faces))
    n_sl_v = target_mesh.positions.shape[0]
    vert_knn = np.empty((n_sl_v, k), dtype=np.int32)
    for vs in range(0, n_sl_v, 256):
        ve = min(n_sl_v, vs + 256)
        d2 = np.sum((target_mesh.positions[vs:ve, None, :] - mh_cent[None, :, :]) ** 2, axis=2)
        vert_knn[vs:ve] = np.argpartition(d2, k, axis=1)[:, :k]

    best_u = np.zeros((target_size, target_size), dtype=np.float32)
    best_v = np.zeros((target_size, target_size), dtype=np.float32)
    mapped_mask = np.zeros((target_size, target_size), dtype=bool)
    max_d2 = max_distance_m * max_distance_m

    sl_f = target_mesh.face_vertex_indices
    sl_fuv = target_mesh.face_uv_indices
    target_face_indices = np.arange(target_mesh.face_count, dtype=np.int32)
    if exclude_small_target_islands:
        from human2sl.core.head_uv_diagnostics import compute_uv_islands

        t_islands, t_f2i = compute_uv_islands(target_mesh)
        keep_ids = [idx for idx, isl in enumerate(t_islands) if len(isl) >= 100]
        if keep_ids:
            target_face_indices = np.where(np.isin(t_f2i, keep_ids))[0].astype(np.int32)

    for ti in target_face_indices:
        t_uv = target_mesh.uvs[sl_fuv[ti]]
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
        xs = np.arange(x0, x1 + 1, dtype=np.float32) + 0.5
        ys = np.arange(y0, y1 + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((py[1] - py[2]) * (gx - px[2]) + (px[2] - px[1]) * (gy - py[2])) / denom
        w1 = ((py[2] - py[0]) * (gx - px[2]) + (px[0] - px[2]) * (gy - py[2])) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue
        iy, ix = np.where(inside)
        py_idx = iy + y0
        px_idx = ix + x0

        v_idx = sl_f[ti]
        wa, wb, wc = w0[inside][:, None], w1[inside][:, None], w2[inside][:, None]
        pts = (
            wa * target_mesh.positions[v_idx[0]]
            + wb * target_mesh.positions[v_idx[1]]
            + wc * target_mesh.positions[v_idx[2]]
        )
        nrm = wa * sl_vn[v_idx[0]] + wb * sl_vn[v_idx[1]] + wc * sl_vn[v_idx[2]]
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)

        cand = np.unique(vert_knn[v_idx].ravel())
        nc = len(cand)
        npix = len(pts)
        pts_rep = np.repeat(pts, nc, axis=0)
        dots = np.sum(np.repeat(nrm, nc, axis=0) * np.tile(mh_fn[cand], (npix, 1)), axis=1)
        bary, d2 = _closest_points_batch(
            pts_rep,
            np.tile(mh_v0[cand], (npix, 1)),
            np.tile(mh_v1[cand], (npix, 1)),
            np.tile(mh_v2[cand], (npix, 1)),
        )
        valid_mask = (dots >= min_normal_cos) & (d2 <= max_d2)
        if enforce_lr_side:
            py_s = pts_rep[:, 1]
            cy_s = np.tile(mh_cent[cand, 1], npix)
            valid_mask &= (np.abs(py_s) <= 0.015) | (py_s * cy_s >= -0.005)
        d2 = np.where(valid_mask, d2, 1e9)
        d2_mat = d2.reshape(npix, nc)
        best_k = np.argmin(d2_mat, axis=1)
        ok = d2_mat[np.arange(npix), best_k] < 1e8
        if not np.any(ok):
            continue
        win_b = bary.reshape(npix, nc, 3)[np.arange(npix)[ok], best_k[ok]]
        win_t = cand[best_k[ok]]
        uv_samp = (
            win_b[:, 0:1] * mh_uv0[win_t]
            + win_b[:, 1:2] * mh_uv1[win_t]
            + win_b[:, 2:3] * mh_uv2[win_t]
        )
        oy, ox = py_idx[ok], px_idx[ok]
        best_u[oy, ox] = uv_samp[:, 0]
        best_v[oy, ox] = uv_samp[:, 1]
        mapped_mask[oy, ox] = True

    canvas = np.zeros((target_size, target_size, 4), dtype=np.uint8)
    if np.any(mapped_mask):
        sampled = _sample_bilinear(src_f, best_u[mapped_mask], best_v[mapped_mask])
        canvas[mapped_mask] = np.clip(sampled, 0, 255).astype(np.uint8)

    source_oob_mask: Optional[NDArray[np.bool_]] = None
    if enable_trace:
        source_oob_mask = mapped_mask & (
            (best_u < 0.0) | (best_u > 1.0) | (best_v < 0.0) | (best_v > 1.0)
        )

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
