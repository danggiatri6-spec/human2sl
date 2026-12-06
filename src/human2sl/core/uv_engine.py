"""UV Engine: UV extraction, validation, coverage analysis, and UV layout rasterization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw

from human2sl.core.models import MeshData, TextureData, UVMapData
from human2sl.logging_config import ValidationError


@dataclass(frozen=True)
class UVStats:
    """Summary statistics for a UV map."""

    uv_count: int
    face_count: int
    u_range: Tuple[float, float]
    v_range: Tuple[float, float]
    out_of_unit_square_count: int


def extract_uv_map(mesh: MeshData, layout_name: str = "makehuman") -> UVMapData:
    """Extract a validated UVMapData from a MeshData instance."""
    if not mesh.has_uvs or mesh.face_uv_indices is None:
        raise ValidationError(f"Mesh '{mesh.name}' does not contain UV coordinates.")
    return UVMapData(
        uvs=mesh.uvs.copy(),
        face_uv_indices=mesh.face_uv_indices.copy(),
        layout_name=layout_name,
    )


def analyze_uv_stats(uv_map: UVMapData) -> UVStats:
    """Compute UV coordinate bounds and out-of-range vertex counts."""
    if uv_map.uv_count == 0:
        return UVStats(0, 0, (0.0, 0.0), (0.0, 0.0), 0)

    u_min, v_min = uv_map.uvs.min(axis=0)
    u_max, v_max = uv_map.uvs.max(axis=0)
    out_of_range = int(
        np.sum(
            (uv_map.uvs[:, 0] < 0.0)
            | (uv_map.uvs[:, 0] > 1.0)
            | (uv_map.uvs[:, 1] < 0.0)
            | (uv_map.uvs[:, 1] > 1.0)
        )
    )
    return UVStats(
        uv_count=uv_map.uv_count,
        face_count=uv_map.face_count,
        u_range=(float(u_min), float(u_max)),
        v_range=(float(v_min), float(v_max)),
        out_of_unit_square_count=out_of_range,
    )


def render_uv_layout_image(uv_map: UVMapData, size: int = 512) -> TextureData:
    """Rasterize UV wireframe triangles onto a dark grid canvas for 2D inspection."""
    img = Image.new("RGBA", (size, size), (24, 28, 36, 255))
    draw = ImageDraw.Draw(img)

    # Draw 4x4 reference grid
    step = size // 4
    for i in range(1, 4):
        pos = i * step
        draw.line([(pos, 0), (pos, size)], fill=(55, 62, 75, 255), width=1)
        draw.line([(0, pos), (size, pos)], fill=(55, 62, 75, 255), width=1)

    uvs = uv_map.uvs
    for tri in uv_map.face_uv_indices:
        if np.any(tri < 0):
            continue
        pts = []
        for idx in tri:
            u, v = float(uvs[idx, 0]), float(uvs[idx, 1])
            px = u * (size - 1)
            py = (1.0 - v) * (size - 1)
            pts.append((px, py))
        draw.polygon(pts, outline=(86, 204, 242, 220))

    pixels = np.asarray(img, dtype=np.uint8)
    return TextureData(pixels=pixels, name=f"{uv_map.layout_name}_uv_preview")
