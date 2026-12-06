"""UV Analysis Engine: area, overlap, utilization, and 1024/2048 pixel density analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from human2sl.core.models import MeshData, TextureData
from human2sl.core.split_engine import HeadBodySplitResult
from human2sl.logging_config import ValidationError


@dataclass(frozen=True)
class UVRegionAnalysis:
    """Detailed UV metrics for a single mesh region (overall, head, or body)."""

    region_name: str
    uv_count: int
    face_count: int
    effective_uv_area: float
    utilization_ratio: float
    overlap_ratio: float
    world_surface_area: float
    effective_pixels_1024: int
    effective_pixels_2048: int
    pixel_density_1024_per_unit2: float
    pixel_density_2048_per_unit2: float


@dataclass(frozen=True)
class UVAnalysisReport:
    """Combined UV analysis report across overall, head, and body meshes."""

    overall: UVRegionAnalysis
    head: Optional[UVRegionAnalysis] = None
    body: Optional[UVRegionAnalysis] = None
    head_pixel_share: float = 0.0
    body_pixel_share: float = 0.0


def _compute_2d_uv_area(uvs: NDArray[np.float32], fuv: NDArray[np.int32]) -> float:
    valid = np.all(fuv >= 0, axis=1)
    if not np.any(valid):
        return 0.0
    tris = uvs[fuv[valid]]  # (F, 3, 2)
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    cross = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    return float(0.5 * np.abs(cross).sum())


def _compute_3d_surface_area(positions: NDArray[np.float32], fv: NDArray[np.int32]) -> float:
    if fv.shape[0] == 0:
        return 0.0
    tris = positions[fv]
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    cross = np.cross(e1, e2)
    return float(0.5 * np.linalg.norm(cross, axis=1).sum())


def _rasterize_uv_hit_counts(
    uvs: NDArray[np.float32],
    fuv: NDArray[np.int32],
    grid_size: int = 256,
) -> NDArray[np.int32]:
    """Rasterize UV triangles onto a grid_size x grid_size hit-count buffer."""
    counts = np.zeros((grid_size, grid_size), dtype=np.int32)
    valid = np.all(fuv >= 0, axis=1)
    if not np.any(valid):
        return counts

    tris = uvs[fuv[valid]]
    # Vectorized bounding-box barycentric rasterization per triangle
    for tri in tris:
        px = tri[:, 0] * (grid_size - 1)
        py = (1.0 - tri[:, 1]) * (grid_size - 1)

        x0 = max(0, int(np.floor(px.min())))
        x1 = min(grid_size - 1, int(np.ceil(px.max())))
        y0 = max(0, int(np.floor(py.min())))
        y1 = min(grid_size - 1, int(np.ceil(py.max())))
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
        counts[y0 : y1 + 1, x0 : x1 + 1] += inside.astype(np.int32)

    return counts


def analyze_mesh_uv_region(
    mesh: MeshData,
    region_name: str,
    raster_size: int = 256,
) -> UVRegionAnalysis:
    """Compute UV utilization, overlap, area, and 1024/2048 pixel density for a MeshData."""
    if not mesh.has_uvs or mesh.face_uv_indices is None:
        raise ValidationError(f"Mesh '{mesh.name}' has no UVs for analysis.")

    uv_area = _compute_2d_uv_area(mesh.uvs, mesh.face_uv_indices)
    world_area = _compute_3d_surface_area(mesh.positions, mesh.face_vertex_indices)

    hits = _rasterize_uv_hit_counts(mesh.uvs, mesh.face_uv_indices, grid_size=raster_size)
    covered = int(np.sum(hits > 0))
    overlapped = int(np.sum(hits > 1))
    total_cells = raster_size * raster_size

    utilization = float(covered / total_cells) if total_cells > 0 else 0.0
    overlap_ratio = float(overlapped / covered) if covered > 0 else 0.0

    px_1024 = int(round(utilization * (1024 * 1024)))
    px_2048 = int(round(utilization * (2048 * 2048)))
    density_1024 = float(px_1024 / world_area) if world_area > 1e-8 else 0.0
    density_2048 = float(px_2048 / world_area) if world_area > 1e-8 else 0.0

    return UVRegionAnalysis(
        region_name=region_name,
        uv_count=int(mesh.uvs.shape[0]),
        face_count=mesh.face_count,
        effective_uv_area=uv_area,
        utilization_ratio=utilization,
        overlap_ratio=overlap_ratio,
        world_surface_area=world_area,
        effective_pixels_1024=px_1024,
        effective_pixels_2048=px_2048,
        pixel_density_1024_per_unit2=density_1024,
        pixel_density_2048_per_unit2=density_2048,
    )


def analyze_split_uvs(split: HeadBodySplitResult, raster_size: int = 256) -> UVAnalysisReport:
    """Analyze overall, head, and body UV maps and compute head/body pixel allocation."""
    overall = analyze_mesh_uv_region(split.source_mesh, "overall", raster_size=raster_size)
    head = analyze_mesh_uv_region(split.head_mesh, "head", raster_size=raster_size)
    body = analyze_mesh_uv_region(split.body_mesh, "body", raster_size=raster_size)

    total_parts_px = head.effective_pixels_1024 + body.effective_pixels_1024
    head_share = float(head.effective_pixels_1024 / total_parts_px) if total_parts_px > 0 else 0.0
    body_share = float(body.effective_pixels_1024 / total_parts_px) if total_parts_px > 0 else 0.0

    return UVAnalysisReport(
        overall=overall,
        head=head,
        body=body,
        head_pixel_share=head_share,
        body_pixel_share=body_share,
    )


def render_head_body_uv_map(split: HeadBodySplitResult, size: int = 512) -> TextureData:
    """Render a color-coded UV map: Body (blue), Head (amber), and overlaps (red)."""
    img = Image.new("RGBA", (size, size), (20, 24, 30, 255))
    draw = ImageDraw.Draw(img, "RGBA")

    def _draw_mesh_uvs(m: MeshData, fill_rgba, outline_rgba) -> None:
        if not m.has_uvs or m.face_uv_indices is None:
            return
        for tri in m.face_uv_indices:
            if np.any(tri < 0):
                continue
            pts = [
                (float(m.uvs[i, 0]) * (size - 1), (1.0 - float(m.uvs[i, 1])) * (size - 1))
                for i in tri
            ]
            draw.polygon(pts, fill=fill_rgba, outline=outline_rgba)

    _draw_mesh_uvs(split.body_mesh, (64, 156, 255, 70), (90, 175, 255, 190))
    _draw_mesh_uvs(split.head_mesh, (255, 184, 77, 90), (255, 200, 100, 220))

    pixels = np.asarray(img, dtype=np.uint8)
    return TextureData(pixels=pixels, name="head_body_uv_analysis")


def format_uv_analysis_report(report: UVAnalysisReport) -> str:
    """Format a concise human-readable UV analysis summary."""
    lines = [
        f"[Overall] Faces={report.overall.face_count}, UVs={report.overall.uv_count}, "
        f"Util={report.overall.utilization_ratio * 100:.1f}%, "
        f"Overlap={report.overall.overlap_ratio * 100:.1f}%, "
        f"1024px={report.overall.effective_pixels_1024}, "
        f"2048px={report.overall.effective_pixels_2048}",
    ]
    if report.head is not None and report.body is not None:
        lines.append(
            f"[Head]    Faces={report.head.face_count}, Share={report.head_pixel_share * 100:.1f}%, "
            f"Density1024={report.head.pixel_density_1024_per_unit2:.1f}/u², "
            f"Density2048={report.head.pixel_density_2048_per_unit2:.1f}/u²"
        )
        lines.append(
            f"[Body]    Faces={report.body.face_count}, Share={report.body_pixel_share * 100:.1f}%, "
            f"Density1024={report.body.pixel_density_1024_per_unit2:.1f}/u², "
            f"Density2048={report.body.pixel_density_2048_per_unit2:.1f}/u²"
        )
    return "\n".join(lines)
