"""UV Mapping Engine: triangle-level barycentric MakeHuman -> target UV mapping."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

from human2sl.core.models import MeshData
from human2sl.logging_config import ValidationError


@dataclass(frozen=True)
class UVTriangleMapping:
    """Single triangle-level UV correspondence with full source traceability."""

    region: str
    source_face_idx: int
    target_face_idx: int
    source_vertex_indices: Tuple[int, int, int]
    source_uv_indices: Tuple[int, int, int]
    target_uv_indices: Tuple[int, int, int]
    source_uvs: NDArray[np.float32]  # shape (3, 2)
    target_uvs: NDArray[np.float32]  # shape (3, 2)


@dataclass
class UVRegionMapping:
    """UV mapping for a single anatomical region ('head' or 'body')."""

    region_name: str
    triangle_mappings: List[UVTriangleMapping]
    source_uv_count: int
    target_uv_count: int
    total_source_faces: int
    unmapped_source_faces: List[int] = field(default_factory=list)
    seam_edge_count: int = 0
    overlap_ratio: float = 0.0
    coverage_ratio: float = 0.0

    @property
    def mapped_face_count(self) -> int:
        return len(self.triangle_mappings)


@dataclass
class UVMappingData:
    """Resolution-independent UV mapping specification across regions."""

    source_name: str
    target_spec_name: str
    regions: Dict[str, UVRegionMapping] = field(default_factory=dict)

    def get_region(self, region_name: str) -> UVRegionMapping:
        if region_name not in self.regions:
            raise ValidationError(f"UVMappingData does not contain region '{region_name}'")
        return self.regions[region_name]


@dataclass(frozen=True)
class UVMappingReport:
    """Summary report for UVMappingData."""

    source_name: str
    target_spec_name: str
    region_summaries: Dict[str, str]
    is_valid: bool


def _triangle_2d_area(uv3: NDArray[np.float32]) -> float:
    e1 = uv3[1] - uv3[0]
    e2 = uv3[2] - uv3[0]
    return float(0.5 * abs(float(e1[0] * e2[1] - e1[1] * e2[0])))


def _count_uv_seam_edges(face_uv_indices: NDArray[np.int32]) -> int:
    """Count boundary/seam edges in UV space (edges appearing only once)."""
    ec: Counter[Tuple[int, int]] = Counter()
    for f in face_uv_indices:
        a, b, c = int(f[0]), int(f[1]), int(f[2])
        if a < 0 or b < 0 or c < 0:
            continue
        for u, v in ((a, b), (b, c), (c, a)):
            ec[(min(u, v), max(u, v))] += 1
    return sum(1 for cnt in ec.values() if cnt == 1)


def _rasterize_target_coverage_and_overlap(
    mappings: Sequence[UVTriangleMapping],
    grid_size: int = 128,
) -> Tuple[float, float]:
    """Compute target UV coverage and overlap ratios via barycentric rasterization."""
    if not mappings:
        return 0.0, 0.0
    hits = np.zeros((grid_size, grid_size), dtype=np.int32)
    for m in mappings:
        px = m.target_uvs[:, 0] * (grid_size - 1)
        py = (1.0 - m.target_uvs[:, 1]) * (grid_size - 1)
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
        hits[y0 : y1 + 1, x0 : x1 + 1] += inside.astype(np.int32)

    covered = int(np.sum(hits > 0))
    overlapped = int(np.sum(hits > 1))
    coverage = float(covered / (grid_size * grid_size))
    overlap = float(overlapped / covered) if covered > 0 else 0.0
    return coverage, overlap


class UVMappingEngine:
    """Engine for constructing, validating, and querying triangle-level UV mappings."""

    def build_region_mapping(
        self,
        source_mesh: MeshData,
        target_uvs: NDArray[np.float32],
        target_face_uv_indices: NDArray[np.int32],
        face_pairs: Sequence[Tuple[int, int]],
        region_name: str,
        skip_degenerate: bool = False,
    ) -> UVRegionMapping:
        """Build a UVRegionMapping from explicit (source_face_idx, target_face_idx) pairs."""
        if not source_mesh.has_uvs or source_mesh.face_uv_indices is None:
            raise ValidationError(f"Source mesh '{source_mesh.name}' has no UVs.")
        if target_uvs.ndim != 2 or target_uvs.shape[1] != 2:
            raise ValidationError("target_uvs must have shape (T, 2).")
        if target_face_uv_indices.ndim != 2 or target_face_uv_indices.shape[1] != 3:
            raise ValidationError("target_face_uv_indices must have shape (F_t, 3).")

        mappings: List[UVTriangleMapping] = []
        mapped_src_faces = set()

        for src_fi, tgt_fi in face_pairs:
            if src_fi < 0 or src_fi >= source_mesh.face_count:
                raise ValidationError(f"source_face_idx {src_fi} out of bounds.")
            if tgt_fi < 0 or tgt_fi >= target_face_uv_indices.shape[0]:
                raise ValidationError(f"target_face_idx {tgt_fi} out of bounds.")

            src_v = tuple(int(x) for x in source_mesh.face_vertex_indices[src_fi])
            src_uv_idx = tuple(int(x) for x in source_mesh.face_uv_indices[src_fi])
            tgt_uv_idx = tuple(int(x) for x in target_face_uv_indices[tgt_fi])

            if any(i < 0 or i >= source_mesh.uvs.shape[0] for i in src_uv_idx):
                raise ValidationError(f"Invalid source UV index on face {src_fi}: {src_uv_idx}")
            if any(i < 0 or i >= target_uvs.shape[0] for i in tgt_uv_idx):
                raise ValidationError(f"Invalid target UV index on face {tgt_fi}: {tgt_uv_idx}")

            src_uv3 = source_mesh.uvs[list(src_uv_idx)].astype(np.float32)
            tgt_uv3 = target_uvs[list(tgt_uv_idx)].astype(np.float32)

            if _triangle_2d_area(src_uv3) < 1e-10:
                if skip_degenerate:
                    continue
                raise ValidationError(f"Degenerate source UV triangle on face {src_fi}")
            if _triangle_2d_area(tgt_uv3) < 1e-10:
                if skip_degenerate:
                    continue
                raise ValidationError(f"Degenerate target UV triangle on face {tgt_fi}")

            mappings.append(
                UVTriangleMapping(
                    region=region_name,
                    source_face_idx=src_fi,
                    target_face_idx=tgt_fi,
                    source_vertex_indices=(src_v[0], src_v[1], src_v[2]),
                    source_uv_indices=(src_uv_idx[0], src_uv_idx[1], src_uv_idx[2]),
                    target_uv_indices=(tgt_uv_idx[0], tgt_uv_idx[1], tgt_uv_idx[2]),
                    source_uvs=src_uv3,
                    target_uvs=tgt_uv3,
                )
            )
            mapped_src_faces.add(src_fi)

        unmapped = [fi for fi in range(source_mesh.face_count) if fi not in mapped_src_faces]
        coverage, overlap = _rasterize_target_coverage_and_overlap(mappings)
        seam_edges = _count_uv_seam_edges(target_face_uv_indices)

        return UVRegionMapping(
            region_name=region_name,
            triangle_mappings=mappings,
            source_uv_count=int(source_mesh.uvs.shape[0]),
            target_uv_count=int(target_uvs.shape[0]),
            total_source_faces=source_mesh.face_count,
            unmapped_source_faces=unmapped,
            seam_edge_count=seam_edges,
            overlap_ratio=overlap,
            coverage_ratio=coverage,
        )


def validate_uv_mapping(mapping: UVMappingData, strict_unit_square: bool = True) -> None:
    """Validate all region mappings, UV coordinate bounds, and triangle areas."""
    if not mapping.regions:
        raise ValidationError("UVMappingData contains no regions.")

    for name, reg in mapping.regions.items():
        if not reg.triangle_mappings:
            raise ValidationError(f"Region '{name}' contains no triangle mappings.")
        seen_target_faces = set()
        for tri in reg.triangle_mappings:
            if tri.target_face_idx in seen_target_faces:
                raise ValidationError(
                    f"Duplicate target_face_idx {tri.target_face_idx} in region '{name}'"
                )
            seen_target_faces.add(tri.target_face_idx)
            if strict_unit_square:
                for arr_name, arr in (("source_uvs", tri.source_uvs), ("target_uvs", tri.target_uvs)):
                    if np.any(arr < 0.0) or np.any(arr > 1.0):
                        raise ValidationError(
                            f"{arr_name} out of [0, 1] range in region '{name}' face {tri.source_face_idx}"
                        )
            if _triangle_2d_area(tri.source_uvs) < 1e-10 or _triangle_2d_area(tri.target_uvs) < 1e-10:
                raise ValidationError(f"Degenerate UV triangle in region '{name}'")


def map_source_uv_to_target(
    mapping: UVMappingData,
    region_name: str,
    source_face_idx: int,
    barycentric: Tuple[float, float, float],
) -> Tuple[float, float]:
    """Interpolate a point inside a mapped source triangle to its target UV coordinate."""
    reg = mapping.get_region(region_name)
    w0, w1, w2 = barycentric
    if abs((w0 + w1 + w2) - 1.0) > 1e-3:
        raise ValidationError(f"Barycentric weights must sum to 1.0, got {w0 + w1 + w2}")

    for tri in reg.triangle_mappings:
        if tri.source_face_idx == source_face_idx:
            uv = w0 * tri.target_uvs[0] + w1 * tri.target_uvs[1] + w2 * tri.target_uvs[2]
            return float(uv[0]), float(uv[1])

    raise ValidationError(
        f"source_face_idx {source_face_idx} not mapped in region '{region_name}'"
    )


def generate_uv_mapping_report(mapping: UVMappingData) -> UVMappingReport:
    """Validate mapping and produce per-region coverage/overlap/unmapped summaries."""
    validate_uv_mapping(mapping, strict_unit_square=False)
    summaries: Dict[str, str] = {}
    for name, reg in mapping.regions.items():
        summaries[name] = (
            f"mapped={reg.mapped_face_count}/{reg.total_source_faces}, "
            f"unmapped={len(reg.unmapped_source_faces)}, "
            f"coverage={reg.coverage_ratio * 100:.1f}%, "
            f"overlap={reg.overlap_ratio * 100:.1f}%, "
            f"seam_edges={reg.seam_edge_count}"
        )
    return UVMappingReport(
        source_name=mapping.source_name,
        target_spec_name=mapping.target_spec_name,
        region_summaries=summaries,
        is_valid=True,
    )
