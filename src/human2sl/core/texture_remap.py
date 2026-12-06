"""Texture Remapping Engine: triangle-level barycentric resampling, AA, padding, and hole detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from human2sl.core.head_uv_diagnostics import PixelSourceCategory
from human2sl.core.models import TextureData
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

    padded_canvas, filled_mask = _dilate_uv_padding(
        canvas,
        mapped_mask,
        iterations=padding_iterations,
        island_mask=island_mask,
        protected_mask=protected_mask,
        keep_native_blank_transparent=keep_native_blank_transparent,
    )
    hole_mask = _detect_uv_holes(mapped_mask)

    # Visualization: green = mapped, blue = padded, red = enclosed hole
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
