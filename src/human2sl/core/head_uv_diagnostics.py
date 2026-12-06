"""Head UV Diagnostics: independent theoretical rasterizer, UV islands, invalid-face classifier, and coverage breakdown."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from enum import IntEnum

from PIL import Image, ImageDraw


class PixelSourceCategory(IntEnum):
    """Per-pixel provenance category for diagnostic tracing."""

    NATIVE_UV_BLANK = 0
    SAMPLED_SUCCESSFULLY = 1
    CORRESPONDENCE_INVALID = 2
    SOURCE_TEXTURE_OUT_OF_BOUNDS = 3
    RASTERIZATION_GAP = 4
    PROTECTED_REGION = 5
    PADDING_PIXEL = 6


@dataclass(frozen=True)
class FaceTraceRecord:
    """Complete per-face traceability record for target mesh faces."""

    target_face_id: int
    uv_island_id: int
    target_uv_triangle: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]
    source_face_id: Optional[int]
    source_vertex_ids: Optional[Tuple[int, int, int]]
    barycentric_coordinates: Tuple[float, float, float]
    correspondence_distance: float
    normal_angle: float
    mapping_status: str  # "valid" | "invalid"
    invalid_reason: str


def build_face_trace_records(
    sl_mesh: MeshData,
    source_mesh: MeshData,
    corr: SurfaceCorrespondence,
    face_to_island: NDArray[np.int32],
) -> List[FaceTraceRecord]:
    """Build per-face traceability records linking SL target faces to MakeHuman source faces."""
    assert sl_mesh.face_uv_indices is not None
    records: List[FaceTraceRecord] = []
    for pr in corr.projections:
        tf = pr.target_face_idx
        uv_idx = sl_mesh.face_uv_indices[tf]
        uv_tri = (
            (float(sl_mesh.uvs[uv_idx[0], 0]), float(sl_mesh.uvs[uv_idx[0], 1])),
            (float(sl_mesh.uvs[uv_idx[1], 0]), float(sl_mesh.uvs[uv_idx[1], 1])),
            (float(sl_mesh.uvs[uv_idx[2], 0]), float(sl_mesh.uvs[uv_idx[2], 1])),
        )
        sf = pr.source_face_idx if pr.is_valid else None
        sv = (
            tuple(int(x) for x in source_mesh.face_vertex_indices[pr.source_face_idx])
            if pr.is_valid
            else None
        )
        records.append(
            FaceTraceRecord(
                target_face_id=tf,
                uv_island_id=int(face_to_island[tf]),
                target_uv_triangle=uv_tri,
                source_face_id=sf,
                source_vertex_ids=(sv[0], sv[1], sv[2]) if sv is not None else None,
                barycentric_coordinates=pr.barycentric,
                correspondence_distance=pr.distance,
                normal_angle=pr.normal_angle_deg,
                mapping_status="valid" if pr.is_valid else "invalid",
                invalid_reason=pr.invalid_reason,
            )
        )
    return records


def summarize_face_traces_by_island(records: List[FaceTraceRecord]) -> Dict[int, Dict[str, int]]:
    """Aggregate valid/invalid face counts per UV island."""
    summary: Dict[int, Dict[str, int]] = {}
    for rec in records:
        entry = summary.setdefault(rec.uv_island_id, {"total": 0, "valid": 0, "invalid": 0})
        entry["total"] += 1
        if rec.mapping_status == "valid":
            entry["valid"] += 1
        else:
            entry["invalid"] += 1
    return summary

from human2sl.core.models import MeshData, TextureData
from human2sl.core.surface_correspondence import SurfaceCorrespondence


@dataclass(frozen=True)
class TheoreticalUVReport:
    """Independent theoretical UV rasterization metrics for an official SL mesh."""

    total_faces: int
    valid_uv_faces: int
    degenerate_uv_faces: List[int]
    uv_island_count: int
    island_sizes: List[int]
    total_2d_uv_area: float
    overlap_ratio: float
    coverage_1024_ss1: float
    coverage_1024_ss2: float
    coverage_2048_ss1: float
    native_blank_ratio_1024: float


@dataclass(frozen=True)
class InvalidFaceRecord:
    """Detailed classification record for a single invalid target face."""

    target_face_idx: int
    category: str  # A..G
    uv_center: Tuple[float, float]
    pos_3d: Tuple[float, float, float]
    distance_m: float
    normal_angle_deg: float
    reason: str


@dataclass(frozen=True)
class CoverageBreakdown:
    """Explicit pixel-denominator coverage breakdown for a target resolution."""

    resolution: int
    total_pixels: int
    theoretical_uv_coverage: float
    valid_correspondence_coverage: float
    sampled_texture_coverage: float
    padding_coverage: float
    genuine_unmapped_coverage: float
    protected_region_coverage: float


def compute_uv_islands(mesh: MeshData) -> Tuple[List[List[int]], NDArray[np.int32]]:
    """Partition mesh faces into connected UV islands using shared face_uv_indices."""
    fuv = mesh.face_uv_indices
    assert fuv is not None
    uv2f: Dict[int, List[int]] = {}
    for fi, f in enumerate(fuv):
        for vi in f:
            if vi >= 0:
                uv2f.setdefault(int(vi), []).append(fi)

    vis = set()
    islands: List[List[int]] = []
    face_to_island = np.full(mesh.face_count, -1, dtype=np.int32)

    for fi in range(mesh.face_count):
        if fi in vis:
            continue
        comp: List[int] = []
        q = deque([fi])
        vis.add(fi)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for vi in fuv[cur]:
                for nb in uv2f.get(int(vi), ()):
                    if nb not in vis:
                        vis.add(nb)
                        q.append(nb)
        islands.append(comp)

    islands.sort(key=len, reverse=True)
    for island_id, comp in enumerate(islands):
        for fi in comp:
            face_to_island[fi] = island_id
    return islands, face_to_island


def rasterize_theoretical_uv_mask(
    mesh: MeshData,
    size: int,
    supersample: int = 1,
    face_to_island: Optional[NDArray[np.int32]] = None,
) -> Tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Independent theoretical UV rasterizer returning (hit_counts, island_id_map)."""
    assert mesh.face_uv_indices is not None
    hits = np.zeros((size, size), dtype=np.int32)
    island_map = np.full((size, size), -1, dtype=np.int32)
    offsets = (
        [(0.5, 0.5)]
        if supersample == 1
        else [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]
    )

    for fi, f in enumerate(mesh.face_uv_indices):
        if np.any(f < 0):
            continue
        uv3 = mesh.uvs[f]
        px = uv3[:, 0] * (size - 1)
        py = (1.0 - uv3[:, 1]) * (size - 1)
        x0, x1 = max(0, int(np.floor(px.min()))), min(size - 1, int(np.ceil(px.max())))
        y0, y1 = max(0, int(np.floor(py.min()))), min(size - 1, int(np.ceil(py.max())))
        if x1 < x0 or y1 < y0:
            continue
        denom = (py[1] - py[2]) * (px[0] - px[2]) + (px[2] - px[1]) * (py[0] - py[2])
        if abs(denom) < 1e-8:
            continue

        xs = np.arange(x0, x1 + 1, dtype=np.float32)
        ys = np.arange(y0, y1 + 1, dtype=np.float32)
        any_inside = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=bool)
        for ox, oy in offsets:
            gx, gy = np.meshgrid(xs + ox, ys + oy)
            w0 = ((py[1] - py[2]) * (gx - px[2]) + (px[2] - px[1]) * (gy - py[2])) / denom
            w1 = ((py[2] - py[0]) * (gx - px[2]) + (px[0] - px[2]) * (gy - py[2])) / denom
            w2 = 1.0 - w0 - w1
            any_inside |= (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)

        hits[y0 : y1 + 1, x0 : x1 + 1] += any_inside.astype(np.int32)
        if face_to_island is not None:
            isl = int(face_to_island[fi])
            sub_isl = island_map[y0 : y1 + 1, x0 : x1 + 1]
            sub_isl[any_inside & (sub_isl < 0)] = isl

    return hits, island_map


def analyze_theoretical_sl_uv(sl_mesh: MeshData) -> TheoreticalUVReport:
    """Compute independent theoretical UV coverage, overlap, and island metrics."""
    assert sl_mesh.face_uv_indices is not None
    tris = sl_mesh.uvs[sl_mesh.face_uv_indices]
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    areas = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    degen = np.where(areas < 1e-10)[0].tolist()

    islands, _ = compute_uv_islands(sl_mesh)
    hits_1024_s1, _ = rasterize_theoretical_uv_mask(sl_mesh, 1024, supersample=1)
    hits_1024_s2, _ = rasterize_theoretical_uv_mask(sl_mesh, 1024, supersample=2)
    hits_2048_s1, _ = rasterize_theoretical_uv_mask(sl_mesh, 2048, supersample=1)

    cov_1024_s1 = float(np.sum(hits_1024_s1 > 0) / (1024 * 1024))
    cov_1024_s2 = float(np.sum(hits_1024_s2 > 0) / (1024 * 1024))
    cov_2048_s1 = float(np.sum(hits_2048_s1 > 0) / (2048 * 2048))
    covered = int(np.sum(hits_1024_s1 > 0))
    overlap = float(np.sum(hits_1024_s1 > 1) / covered) if covered > 0 else 0.0

    return TheoreticalUVReport(
        total_faces=sl_mesh.face_count,
        valid_uv_faces=sl_mesh.face_count - len(degen),
        degenerate_uv_faces=degen,
        uv_island_count=len(islands),
        island_sizes=[len(c) for c in islands],
        total_2d_uv_area=float(areas.sum()),
        overlap_ratio=overlap,
        coverage_1024_ss1=cov_1024_s1,
        coverage_1024_ss2=cov_1024_s2,
        coverage_2048_ss1=cov_2048_s1,
        native_blank_ratio_1024=1.0 - cov_1024_s1,
    )


def classify_invalid_faces(
    sl_mesh: MeshData,
    corr: SurfaceCorrespondence,
) -> Tuple[List[InvalidFaceRecord], Dict[str, int]]:
    """Classify all invalid target faces into categories A-G."""
    assert sl_mesh.face_uv_indices is not None
    tris = sl_mesh.uvs[sl_mesh.face_uv_indices]
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    areas = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    degen_set = set(np.where(areas < 1e-10)[0].tolist())

    records: List[InvalidFaceRecord] = []
    counts: Counter[str] = Counter()

    for pr in corr.projections:
        if pr.is_valid:
            continue
        fi = pr.target_face_idx
        uv_center = tuple(float(x) for x in sl_mesh.uvs[sl_mesh.face_uv_indices[fi]].mean(axis=0))
        pos_3d = tuple(float(x) for x in pr.target_point)

        if fi in degen_set:
            cat = "F_uv_degenerate"
        elif pr.invalid_reason == "normal_mismatch":
            cat = "C_normal_filter_failed"
        elif pr.invalid_reason == "distance_exceeded":
            cat = "B_surface_correspondence_failed"
        elif pr.invalid_reason == "roundtrip_mismatch":
            cat = "D_roundtrip_failed"
        else:
            cat = "G_other"

        counts[cat] += 1
        records.append(
            InvalidFaceRecord(
                target_face_idx=fi,
                category=cat,
                uv_center=(uv_center[0], uv_center[1]),
                pos_3d=(pos_3d[0], pos_3d[1], pos_3d[2]),
                distance_m=pr.distance,
                normal_angle_deg=pr.normal_angle_deg,
                reason=pr.invalid_reason,
            )
        )
    return records, dict(counts)


def render_uv_islands_image(sl_mesh: MeshData, face_to_island: NDArray[np.int32], size: int = 512) -> TextureData:
    """Render each UV island in a distinct color."""
    palette = [
        (70, 160, 255, 220), (255, 175, 70, 220), (90, 215, 140, 220),
        (220, 110, 240, 220), (245, 95, 95, 220), (80, 220, 220, 220),
        (235, 220, 80, 220), (170, 140, 255, 220),
    ]
    img = Image.new("RGBA", (size, size), (20, 24, 30, 255))
    draw = ImageDraw.Draw(img, "RGBA")
    assert sl_mesh.face_uv_indices is not None
    for fi, f in enumerate(sl_mesh.face_uv_indices):
        if np.any(f < 0):
            continue
        col = palette[int(face_to_island[fi]) % len(palette)]
        pts = [(float(sl_mesh.uvs[i, 0]) * (size - 1), (1.0 - float(sl_mesh.uvs[i, 1])) * (size - 1)) for i in f]
        draw.polygon(pts, fill=col, outline=(255, 255, 255, 100))
    return TextureData(pixels=np.asarray(img, dtype=np.uint8), name="sl_uv_islands")


def render_invalid_classification_map(records: List[InvalidFaceRecord], size: int = 512) -> TextureData:
    """Render classified invalid faces in UV space by category."""
    cat_colors = {
        "B_surface_correspondence_failed": (240, 70, 70, 255),
        "C_normal_filter_failed": (245, 180, 50, 255),
        "D_roundtrip_failed": (180, 90, 250, 255),
        "F_uv_degenerate": (90, 210, 240, 255),
        "G_other": (200, 200, 200, 255),
    }
    img = Image.new("RGBA", (size, size), (20, 24, 30, 255))
    draw = ImageDraw.Draw(img, "RGBA")
    for r in records:
        px = r.uv_center[0] * (size - 1)
        py = (1.0 - r.uv_center[1]) * (size - 1)
        col = cat_colors.get(r.category, (255, 255, 255, 255))
        draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=col)
    return TextureData(pixels=np.asarray(img, dtype=np.uint8), name="invalid_classification_map")
