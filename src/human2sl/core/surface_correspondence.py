"""Surface Correspondence Engine: triangle closest-point projection, normal & roundtrip checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from human2sl.core.models import MeshData
from human2sl.logging_config import ValidationError


@dataclass(frozen=True)
class TriangleProjection:
    """Single target-face to source-triangle projection with barycentric coordinates."""

    target_face_idx: int
    source_face_idx: int
    target_point: NDArray[np.float32]
    projected_point: NDArray[np.float32]
    barycentric: Tuple[float, float, float]
    distance: float
    normal_angle_deg: float
    roundtrip_distance: float
    confidence: float
    is_valid: bool
    invalid_reason: str = ""


@dataclass(frozen=True)
class CorrespondenceReport:
    """Quality metrics for a single region's surface correspondence."""

    region: str
    total_target_faces: int
    valid_count: int
    invalid_count: int
    mean_error_m: float
    p95_error_m: float
    max_error_m: float
    mean_normal_angle_deg: float
    roundtrip_mean_error_m: float
    valid_coverage_ratio: float
    invalid_ratio: float


@dataclass
class SurfaceCorrespondence:
    """Complete surface correspondence result for one avatar region."""

    region: str
    projections: List[TriangleProjection]
    report: CorrespondenceReport
    invalid_face_indices: List[int] = field(default_factory=list)


def _closest_point_on_triangle(
    p: NDArray[np.float32],
    a: NDArray[np.float32],
    b: NDArray[np.float32],
    c: NDArray[np.float32],
) -> Tuple[NDArray[np.float32], Tuple[float, float, float]]:
    """Exact closest point on triangle (a, b, c) and its barycentric coords (w0, w1, w2)."""
    ab = b - a
    ac = c - a
    ap = p - a

    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return a, (1.0, 0.0, 0.0)

    bp = p - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return b, (0.0, 1.0, 0.0)

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / max(d1 - d3, 1e-12)
        return (a + v * ab).astype(np.float32), (1.0 - v, v, 0.0)

    cp = p - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return c, (0.0, 0.0, 1.0)

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / max(d2 - d6, 1e-12)
        return (a + w * ac).astype(np.float32), (1.0 - w, 0.0, w)

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-12)
        return (b + w * (c - b)).astype(np.float32), (0.0, 1.0 - w, w)

    denom = 1.0 / max(va + vb + vc, 1e-12)
    v = vb * denom
    w = vc * denom
    u = 1.0 - v - w
    pt = (u * a + v * b + w * c).astype(np.float32)
    return pt, (float(u), float(v), float(w))


def _face_centroids_and_normals(mesh: MeshData, orient_outward: bool = True) -> Tuple[NDArray[np.float32], NDArray[np.float32]]:
    tris = mesh.positions[mesh.face_vertex_indices]
    centroids = tris.mean(axis=1).astype(np.float32)
    fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    lengths = np.linalg.norm(fn, axis=1, keepdims=True)
    safe = np.where(lengths > 1e-8, lengths, 1.0)
    unit_fn = (fn / safe).astype(np.float32)
    if orient_outward and mesh.face_count >= 16:
        center = centroids.mean(axis=0)
        if float(np.sum((centroids - center) * unit_fn)) < 0.0:
            unit_fn = -unit_fn
    return centroids, unit_fn


class SurfaceCorrespondenceEngine:
    """Compute triangle-level surface correspondence with normal and roundtrip checks."""

    def __init__(
        self,
        max_distance_m: float = 0.05,
        max_normal_angle_deg: float = 65.0,
        max_roundtrip_m: float = 0.06,
        top_k_candidates: int = 16,
    ) -> None:
        self.max_distance_m = max_distance_m
        self.max_normal_angle_deg = max_normal_angle_deg
        self.max_roundtrip_m = max_roundtrip_m
        self.top_k_candidates = top_k_candidates

    def compute_correspondence(
        self,
        source_mesh: MeshData,
        target_mesh: MeshData,
        region: str,
        enforce_lr_symmetry: bool = False,
        lr_threshold_m: float = 0.03,
    ) -> SurfaceCorrespondence:
        """Project each target_mesh face onto source_mesh using exact triangle projection."""
        source_mesh.validate()
        target_mesh.validate()
        if source_mesh.face_count == 0 or target_mesh.face_count == 0:
            raise ValidationError("Source and target meshes must have faces.")

        src_c, src_n = _face_centroids_and_normals(source_mesh)
        tgt_c, tgt_n = _face_centroids_and_normals(target_mesh)
        src_tris = source_mesh.positions[source_mesh.face_vertex_indices]
        tgt_tris = target_mesh.positions[target_mesh.face_vertex_indices]

        min_dot = float(np.cos(np.radians(self.max_normal_angle_deg)))

        # Vectorized pairwise centroid distance & normal dot product
        dists = np.linalg.norm(tgt_c[:, None, :] - src_c[None, :, :], axis=2)
        dots = tgt_n @ src_n.T

        k = min(self.top_k_candidates, source_mesh.face_count)
        projections: List[TriangleProjection] = []
        invalid_indices: List[int] = []

        for t_idx in range(target_mesh.face_count):
            t_pt = tgt_c[t_idx]
            t_norm = tgt_n[t_idx]

            # Filter candidates by normal orientation (and optional L/R limb symmetry)
            dir_mask = dots[t_idx] >= min_dot
            if enforce_lr_symmetry:
                if t_pt[1] > lr_threshold_m:
                    dir_mask &= src_c[:, 1] >= -0.01
                elif t_pt[1] < -lr_threshold_m:
                    dir_mask &= src_c[:, 1] <= 0.01
            valid_dir = np.where(dir_mask)[0]
            if valid_dir.size == 0:
                best_any = int(np.argmin(dists[t_idx]))
                ang = float(np.degrees(np.arccos(np.clip(dots[t_idx, best_any], -1.0, 1.0))))
                projections.append(
                    TriangleProjection(
                        target_face_idx=t_idx,
                        source_face_idx=best_any,
                        target_point=t_pt,
                        projected_point=src_c[best_any],
                        barycentric=(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
                        distance=float(dists[t_idx, best_any]),
                        normal_angle_deg=ang,
                        roundtrip_distance=float(dists[t_idx, best_any]),
                        confidence=0.0,
                        is_valid=False,
                        invalid_reason="normal_mismatch",
                    )
                )
                invalid_indices.append(t_idx)
                continue

            cand_d = dists[t_idx, valid_dir]
            top_local = np.argpartition(cand_d, min(k - 1, cand_d.size - 1))[:k]
            cand_faces = valid_dir[top_local]

            best_sf = int(cand_faces[0])
            best_pt = t_pt
            best_bary = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
            best_dist = float("inf")

            for sf in cand_faces:
                tri = src_tris[int(sf)]
                cpt, bary = _closest_point_on_triangle(t_pt, tri[0], tri[1], tri[2])
                d = float(np.linalg.norm(cpt - t_pt))
                if d < best_dist:
                    best_dist = d
                    best_sf = int(sf)
                    best_pt = cpt
                    best_bary = bary

            ang = float(np.degrees(np.arccos(np.clip(dots[t_idx, best_sf], -1.0, 1.0))))

            # Roundtrip check: project best_pt back onto nearby target triangles
            rt_dists = np.linalg.norm(tgt_c - best_pt[None, :], axis=1)
            rt_k = min(8, target_mesh.face_count)
            rt_cands = np.argpartition(rt_dists, rt_k - 1)[:rt_k]
            rt_best = float("inf")
            for rf in rt_cands:
                rtri = tgt_tris[int(rf)]
                rpt, _ = _closest_point_on_triangle(best_pt, rtri[0], rtri[1], rtri[2])
                rd = float(np.linalg.norm(rpt - best_pt))
                if rd < rt_best:
                    rt_best = rd

            reason = ""
            is_valid = True
            if best_dist > self.max_distance_m:
                is_valid = False
                reason = "distance_exceeded"
            elif rt_best > self.max_roundtrip_m:
                is_valid = False
                reason = "roundtrip_mismatch"

            conf = float(
                max(0.0, 1.0 - best_dist / max(self.max_distance_m, 1e-6))
                * max(0.0, 1.0 - ang / max(self.max_normal_angle_deg, 1e-6))
            ) if is_valid else 0.0

            if not is_valid:
                invalid_indices.append(t_idx)

            projections.append(
                TriangleProjection(
                    target_face_idx=t_idx,
                    source_face_idx=best_sf,
                    target_point=t_pt,
                    projected_point=best_pt,
                    barycentric=best_bary,
                    distance=best_dist,
                    normal_angle_deg=ang,
                    roundtrip_distance=rt_best,
                    confidence=conf,
                    is_valid=is_valid,
                    invalid_reason=reason,
                )
            )

        valid_projs = [p for p in projections if p.is_valid]
        all_dists = np.array([p.distance for p in valid_projs], dtype=np.float32) if valid_projs else np.zeros(1, dtype=np.float32)
        all_angs = np.array([p.normal_angle_deg for p in valid_projs], dtype=np.float32) if valid_projs else np.zeros(1, dtype=np.float32)
        all_rt = np.array([p.roundtrip_distance for p in valid_projs], dtype=np.float32) if valid_projs else np.zeros(1, dtype=np.float32)

        total = target_mesh.face_count
        v_cnt = len(valid_projs)
        inv_cnt = total - v_cnt

        report = CorrespondenceReport(
            region=region,
            total_target_faces=total,
            valid_count=v_cnt,
            invalid_count=inv_cnt,
            mean_error_m=float(all_dists.mean()) if v_cnt else float("inf"),
            p95_error_m=float(np.percentile(all_dists, 95)) if v_cnt else float("inf"),
            max_error_m=float(all_dists.max()) if v_cnt else float("inf"),
            mean_normal_angle_deg=float(all_angs.mean()) if v_cnt else 180.0,
            roundtrip_mean_error_m=float(all_rt.mean()) if v_cnt else float("inf"),
            valid_coverage_ratio=float(v_cnt / total),
            invalid_ratio=float(inv_cnt / total),
        )
        return SurfaceCorrespondence(
            region=region,
            projections=projections,
            report=report,
            invalid_face_indices=invalid_indices,
        )


def validate_correspondence(
    corr: SurfaceCorrespondence,
    max_mean_error_m: float = 0.05,
    max_invalid_ratio: float = 0.5,
) -> None:
    """Validate that a SurfaceCorrespondence meets quality thresholds."""
    r = corr.report
    if r.valid_count == 0:
        raise ValidationError(f"Region '{corr.region}' has 0 valid surface projections.")
    if r.mean_error_m > max_mean_error_m:
        raise ValidationError(
            f"Region '{corr.region}' mean error {r.mean_error_m:.4f}m exceeds {max_mean_error_m:.4f}m."
        )
    if r.invalid_ratio > max_invalid_ratio:
        raise ValidationError(
            f"Region '{corr.region}' invalid ratio {r.invalid_ratio:.2%} exceeds {max_invalid_ratio:.2%}."
        )
