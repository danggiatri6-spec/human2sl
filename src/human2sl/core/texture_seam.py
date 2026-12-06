"""Texture Seam Fusion Engine: neck boundary color sampling, feather blending, and protected regions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

from human2sl.core.models import TextureData
from human2sl.logging_config import ValidationError


@dataclass(frozen=True)
class ProtectedUVRegion:
    """UV bounding box for sensitive facial features (eyes, mouth, nostrils)."""

    name: str
    u_min: float
    u_max: float
    v_min: float
    v_max: float


@dataclass(frozen=True)
class SeamColorDiffReport:
    """Before/after color difference metrics along the head-body seam."""

    sample_count: int
    before_mean_diff: float
    before_max_diff: float
    after_mean_diff: float
    after_max_diff: float
    protected_pixel_count: int


@dataclass
class SeamFusionResult:
    """Output of neck seam color fusion with original texture backups and comparison image."""

    head_texture: TextureData
    body_texture: TextureData
    head_backup: TextureData
    body_backup: TextureData
    comparison_image: TextureData
    report: SeamColorDiffReport


def _uv_to_pixel(uv: NDArray[np.float32], width: int, height: int) -> Tuple[NDArray[np.int32], NDArray[np.int32]]:
    px = np.clip(np.round(uv[:, 0] * (width - 1)).astype(np.int32), 0, width - 1)
    py = np.clip(np.round((1.0 - uv[:, 1]) * (height - 1)).astype(np.int32), 0, height - 1)
    return px, py


def _build_protected_mask(
    width: int,
    height: int,
    regions: Optional[Sequence[ProtectedUVRegion]],
) -> NDArray[np.bool_]:
    mask = np.zeros((height, width), dtype=bool)
    if not regions:
        return mask
    for reg in regions:
        x0 = max(0, int(np.floor(reg.u_min * (width - 1))))
        x1 = min(width - 1, int(np.ceil(reg.u_max * (width - 1))))
        y0 = max(0, int(np.floor((1.0 - reg.v_max) * (height - 1))))
        y1 = min(height - 1, int(np.ceil((1.0 - reg.v_min) * (height - 1))))
        if x1 >= x0 and y1 >= y0:
            mask[y0 : y1 + 1, x0 : x1 + 1] = True
    return mask


def _feather_blend_points(
    pixels: NDArray[np.uint8],
    px: NDArray[np.int32],
    py: NDArray[np.int32],
    target_rgb: NDArray[np.float32],
    protected_mask: NDArray[np.bool_],
    strength: float,
    feather_width_px: int,
) -> NDArray[np.uint8]:
    """Apply distance-weighted feather blending around seam pixels, skipping protected areas."""
    out = pixels.astype(np.float32, copy=True)
    h, w, _ = out.shape
    r = max(1, int(feather_width_px))

    accum_delta = np.zeros((h, w, 3), dtype=np.float32)
    accum_w = np.zeros((h, w), dtype=np.float32)

    for idx in range(px.shape[0]):
        cx, cy = int(px[idx]), int(py[idx])
        if protected_mask[cy, cx]:
            continue
        x0, x1 = max(0, cx - r), min(w - 1, cx + r)
        y0, y1 = max(0, cy - r), min(h - 1, cy + r)
        gy, gx = np.ogrid[y0 : y1 + 1, x0 : x1 + 1]
        dist = np.sqrt((gx - cx) ** 2 + (gy - cy) ** 2)
        falloff = np.clip(1.0 - dist / (r + 1.0), 0.0, 1.0) * strength

        local_prot = protected_mask[y0 : y1 + 1, x0 : x1 + 1]
        falloff[local_prot] = 0.0

        diff = target_rgb[idx] - out[y0 : y1 + 1, x0 : x1 + 1, :3]
        accum_delta[y0 : y1 + 1, x0 : x1 + 1] += diff * falloff[..., None]
        accum_w[y0 : y1 + 1, x0 : x1 + 1] += falloff

    active = (accum_w > 1e-5) & (out[..., 3] > 0)
    # Normalize when multiple seam samples overlap while capping total blend by strength
    weight_norm = np.maximum(accum_w[active], 1.0)[..., None]
    out[active, :3] += accum_delta[active] / weight_norm
    out[protected_mask] = pixels[protected_mask].astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def _sample_nearest_opaque(
    pixels: NDArray[np.uint8],
    px: NDArray[np.int32],
    py: NDArray[np.int32],
    radius: int = 3,
) -> Tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Sample RGB at (px, py), falling back to nearest opaque pixel within radius."""
    h, w, _ = pixels.shape
    rgb = np.zeros((px.shape[0], 3), dtype=np.float32)
    valid = np.zeros(px.shape[0], dtype=bool)
    for i in range(px.shape[0]):
        x, y = int(px[i]), int(py[i])
        if pixels[y, x, 3] > 128:
            rgb[i] = pixels[y, x, :3].astype(np.float32)
            valid[i] = True
            continue
        x0, x1 = max(0, x - radius), min(w - 1, x + radius)
        y0, y1 = max(0, y - radius), min(h - 1, y + radius)
        patch = pixels[y0 : y1 + 1, x0 : x1 + 1]
        ys, xs = np.where(patch[..., 3] > 128)
        if len(ys):
            d2 = (xs + x0 - x) ** 2 + (ys + y0 - y) ** 2
            k = int(np.argmin(d2))
            rgb[i] = patch[ys[k], xs[k], :3].astype(np.float32)
            valid[i] = True
    return rgb, valid


def fuse_neck_seam(
    head_texture: TextureData,
    body_texture: TextureData,
    head_seam_uvs: NDArray[np.float32],
    body_seam_uvs: NDArray[np.float32],
    fusion_strength: float = 0.7,
    feather_width_px: int = 8,
    protected_regions: Optional[Sequence[ProtectedUVRegion]] = None,
) -> SeamFusionResult:
    """Fuse color discontinuities across head/body neck seam while preserving backups and protected regions."""
    if head_seam_uvs.shape != body_seam_uvs.shape or head_seam_uvs.ndim != 2 or head_seam_uvs.shape[1] != 2:
        raise ValidationError("head_seam_uvs and body_seam_uvs must have matching shape (N, 2).")
    if head_seam_uvs.shape[0] == 0:
        raise ValidationError("Seam UV arrays cannot be empty.")
    if not (0.0 <= fusion_strength <= 1.0):
        raise ValidationError(f"fusion_strength must be in [0, 1], got {fusion_strength}")

    head_backup = TextureData(pixels=head_texture.pixels.copy(), name=f"{head_texture.name}_backup")
    body_backup = TextureData(pixels=body_texture.pixels.copy(), name=f"{body_texture.name}_backup")

    h_px, h_py = _uv_to_pixel(head_seam_uvs, head_texture.width, head_texture.height)
    b_px, b_py = _uv_to_pixel(body_seam_uvs, body_texture.width, body_texture.height)

    h_rgb_before, h_ok = _sample_nearest_opaque(head_texture.pixels, h_px, h_py)
    b_rgb_before, b_ok = _sample_nearest_opaque(body_texture.pixels, b_px, b_py)
    both_ok = h_ok & b_ok
    if np.any(both_ok):
        h_px_ok, h_py_ok = h_px[both_ok], h_py[both_ok]
        b_px_ok, b_py_ok = b_px[both_ok], b_py[both_ok]
        h_rgb_use = h_rgb_before[both_ok]
        b_rgb_use = b_rgb_before[both_ok]
    else:
        h_px_ok, h_py_ok = h_px, h_py
        b_px_ok, b_py_ok = b_px, b_py
        h_rgb_use = head_texture.pixels[h_py, h_px, :3].astype(np.float32)
        b_rgb_use = body_texture.pixels[b_py, b_px, :3].astype(np.float32)

    before_diffs = np.linalg.norm(h_rgb_use - b_rgb_use, axis=1)
    midpoint_rgb = 0.5 * (h_rgb_use + b_rgb_use)

    head_prot = _build_protected_mask(head_texture.width, head_texture.height, protected_regions)
    body_prot = np.zeros((body_texture.height, body_texture.width), dtype=bool)

    new_head_pixels = _feather_blend_points(
        head_texture.pixels,
        h_px_ok,
        h_py_ok,
        midpoint_rgb,
        head_prot,
        fusion_strength,
        feather_width_px,
    )
    new_body_pixels = _feather_blend_points(
        body_texture.pixels,
        b_px_ok,
        b_py_ok,
        midpoint_rgb,
        body_prot,
        fusion_strength,
        feather_width_px,
    )

    h_rgb_after, _ = _sample_nearest_opaque(new_head_pixels, h_px_ok, h_py_ok)
    b_rgb_after, _ = _sample_nearest_opaque(new_body_pixels, b_px_ok, b_py_ok)
    after_diffs = np.linalg.norm(h_rgb_after - b_rgb_after, axis=1)

    # Side-by-side comparison: left = original head, right = fused head
    comp_pixels = np.concatenate([head_backup.pixels, new_head_pixels], axis=1)

    return SeamFusionResult(
        head_texture=TextureData(pixels=new_head_pixels, name=f"{head_texture.name}_fused"),
        body_texture=TextureData(pixels=new_body_pixels, name=f"{body_texture.name}_fused"),
        head_backup=head_backup,
        body_backup=body_backup,
        comparison_image=TextureData(pixels=comp_pixels, name="seam_fusion_comparison"),
        report=SeamColorDiffReport(
            sample_count=int(head_seam_uvs.shape[0]),
            before_mean_diff=float(before_diffs.mean()),
            before_max_diff=float(before_diffs.max()),
            after_mean_diff=float(after_diffs.mean()),
            after_max_diff=float(after_diffs.max()),
            protected_pixel_count=int(np.sum(head_prot)),
        ),
    )
