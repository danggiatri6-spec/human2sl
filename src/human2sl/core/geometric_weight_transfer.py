"""Geometry-aware cross-topology transfer of MakeHuman vertex weights.

The implementation follows the general strategy documented by Blender's
Data Transfer tools (closest source face + barycentric interpolation), but is
an independent NumPy implementation. It does not import Blender or copy its
source code.

Source and target meshes MUST already be expressed in the same coordinate
system and unit. The source weight indices must refer to source_mesh.positions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from human2sl.core.models import MeshData
from human2sl.core.surface_correspondence import _closest_point_on_triangle
from human2sl.core.weight_transfer import MakeHumanWeights
from human2sl.logging_config import ValidationError


@dataclass(frozen=True)
class WeightVertexProjection:
    target_vertex: int
    source_face: int
    barycentric: tuple[float, float, float]
    distance_m: float
    normal_angle_deg: float
    valid: bool
    reason: str = ""


@dataclass(frozen=True)
class GeometricWeightTransferReport:
    source_vertices: int
    source_faces: int
    target_vertices: int
    valid_vertices: int
    invalid_vertices: int
    coverage_ratio: float
    mean_distance_m: float
    p95_distance_m: float
    max_distance_m: float
    mean_normal_angle_deg: float
    invalid_reasons: dict[str, int]


@dataclass
class GeometricWeightTransferResult:
    weights: MakeHumanWeights
    projections: list[WeightVertexProjection]
    report: GeometricWeightTransferReport


@dataclass
class _BVHNode:
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    left: _BVHNode | None = None
    right: _BVHNode | None = None
    face_indices: NDArray[np.int32] | None = None


def _unit_face_normals(mesh: MeshData, orient_outward: bool) -> NDArray[np.float64]:
    tri = mesh.positions[mesh.face_vertex_indices].astype(np.float64)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1e-12
    normals[valid] /= lengths[valid, None]
    normals[~valid] = 0.0
    if orient_outward and np.count_nonzero(valid) >= 16:
        centroids = tri.mean(axis=1)
        center = mesh.positions.astype(np.float64).mean(axis=0)
        score = float(np.sum((centroids[valid] - center) * normals[valid]))
        if score < 0.0:
            normals *= -1.0
    return normals


def _vertex_normals(
    mesh: MeshData, face_normals: NDArray[np.float64]
) -> NDArray[np.float64]:
    result = np.zeros((mesh.vertex_count, 3), dtype=np.float64)
    tri = mesh.positions[mesh.face_vertex_indices].astype(np.float64)
    raw_area_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area_magnitudes = np.linalg.norm(raw_area_normals, axis=1)
    # Reuse the globally outward-corrected face directions so target vertex
    # normals and source face normals share the same orientation convention.
    area_normals = face_normals * area_magnitudes[:, None]
    for corner in range(3):
        np.add.at(result, mesh.face_vertex_indices[:, corner], area_normals)
    lengths = np.linalg.norm(result, axis=1)
    valid = lengths > 1e-12
    result[valid] /= lengths[valid, None]
    result[~valid] = 0.0
    return result


class _TriangleBVH:
    """AABB hierarchy with exact closest-point-on-triangle leaf queries."""

    def __init__(
        self,
        mesh: MeshData,
        face_normals: NDArray[np.float64],
        leaf_size: int = 8,
    ) -> None:
        self.mesh = mesh
        self.triangles = mesh.positions[mesh.face_vertex_indices].astype(np.float64)
        self.face_normals = face_normals
        self.face_lower = self.triangles.min(axis=1)
        self.face_upper = self.triangles.max(axis=1)
        self.centroids = self.triangles.mean(axis=1)
        self.leaf_size = max(2, int(leaf_size))
        usable = np.flatnonzero(np.linalg.norm(face_normals, axis=1) > 1e-12)
        if usable.size == 0:
            raise ValidationError("Source mesh has no non-degenerate triangles.")
        self.root = self._build(usable.astype(np.int32))

    def _build(self, indices: NDArray[np.int32]) -> _BVHNode:
        lower = self.face_lower[indices].min(axis=0)
        upper = self.face_upper[indices].max(axis=0)
        node = _BVHNode(lower=lower, upper=upper)
        if indices.size <= self.leaf_size:
            node.face_indices = indices
            return node
        spread = np.ptp(self.centroids[indices], axis=0)
        axis = int(np.argmax(spread))
        order = indices[np.argsort(self.centroids[indices, axis], kind="mergesort")]
        middle = order.size // 2
        if middle == 0 or middle == order.size:
            node.face_indices = indices
            return node
        node.left = self._build(order[:middle])
        node.right = self._build(order[middle:])
        return node

    @staticmethod
    def _point_aabb_distance_sq(
        point: NDArray[np.float64],
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
    ) -> float:
        delta = np.maximum(np.maximum(lower - point, point - upper), 0.0)
        return float(np.dot(delta, delta))

    def nearest(
        self,
        point: NDArray[np.float64],
        normal: NDArray[np.float64],
        min_normal_dot: float,
    ) -> tuple[int, NDArray[np.float64], tuple[float, float, float], float, float] | None:
        best_face = -1
        best_point = np.zeros(3, dtype=np.float64)
        best_bary = (0.0, 0.0, 0.0)
        best_dist_sq = float("inf")
        best_dot = -1.0

        def visit(node: _BVHNode) -> None:
            nonlocal best_face, best_point, best_bary, best_dist_sq, best_dot
            if self._point_aabb_distance_sq(point, node.lower, node.upper) > best_dist_sq:
                return
            if node.face_indices is not None:
                for face_idx_raw in node.face_indices:
                    face_idx = int(face_idx_raw)
                    dot = float(np.dot(normal, self.face_normals[face_idx]))
                    if dot < min_normal_dot:
                        continue
                    tri = self.triangles[face_idx]
                    closest, bary = _closest_point_on_triangle(
                        point.astype(np.float32),
                        tri[0].astype(np.float32),
                        tri[1].astype(np.float32),
                        tri[2].astype(np.float32),
                    )
                    delta = closest.astype(np.float64) - point
                    dist_sq = float(np.dot(delta, delta))
                    if dist_sq < best_dist_sq:
                        best_face = face_idx
                        best_point = closest.astype(np.float64)
                        best_bary = tuple(float(x) for x in bary)
                        best_dist_sq = dist_sq
                        best_dot = dot
                return

            children = [child for child in (node.left, node.right) if child is not None]
            children.sort(
                key=lambda child: self._point_aabb_distance_sq(
                    point, child.lower, child.upper
                )
            )
            for child in children:
                visit(child)

        visit(self.root)
        if best_face < 0:
            return None
        return best_face, best_point, best_bary, float(np.sqrt(best_dist_sq)), best_dot


def transfer_weights_across_topology(
    source_mesh: MeshData,
    target_mesh: MeshData,
    source_weights: MakeHumanWeights,
    *,
    max_distance_m: float = 0.06,
    max_normal_angle_deg: float = 65.0,
    min_weight: float = 1e-7,
    orient_source_outward: bool = True,
    orient_target_outward: bool = True,
) -> GeometricWeightTransferResult:
    """Project sparse source bone weights onto target vertices via exact triangle queries.

    Each target vertex is projected to the nearest *eligible source triangle*.
    The three source vertex weight vectors are interpolated using the closest
    point's barycentric coordinates. The spatial search is an AABB BVH, not a
    nearest-triangle-centroid shortlist, so the selected triangle is the true
    closest among triangles satisfying the normal-angle gate.

    Invalid projections remain unweighted; the later Bento transfer stage may
    apply its explicit root fallback. No fabricated local weights are added.
    """
    source_mesh.validate()
    target_mesh.validate()
    if source_mesh.vertex_count != source_weights.vertex_count:
        raise ValidationError(
            "MHW vertex domain does not match source mesh vertex count: "
            f"{source_weights.vertex_count} != {source_mesh.vertex_count}."
        )
    if source_mesh.face_count == 0 or target_mesh.vertex_count == 0:
        raise ValidationError("Source mesh must have faces and target mesh must have vertices.")
    if not np.isfinite(max_distance_m) or max_distance_m <= 0.0:
        raise ValidationError("max_distance_m must be a positive finite value.")
    if not 0.0 <= max_normal_angle_deg <= 180.0:
        raise ValidationError("max_normal_angle_deg must be in [0, 180].")
    if not 0.0 <= min_weight < 1.0:
        raise ValidationError("min_weight must be in [0, 1).")

    names = list(source_weights.groups)
    source_dense = np.zeros((source_mesh.vertex_count, len(names)), dtype=np.float64)
    source_sum = np.zeros(source_mesh.vertex_count, dtype=np.float64)
    for column, name in enumerate(names):
        indices, values = source_weights.groups[name]
        if indices.size:
            np.add.at(source_dense[:, column], indices, values.astype(np.float64))
            np.add.at(source_sum, indices, values.astype(np.float64))
    weighted = source_sum > 1e-12
    source_dense[weighted] /= source_sum[weighted, None]

    source_face_normals = _unit_face_normals(source_mesh, orient_source_outward)
    target_face_normals = _unit_face_normals(target_mesh, orient_target_outward)
    target_vertex_normals = _vertex_normals(target_mesh, target_face_normals)
    bvh = _TriangleBVH(source_mesh, source_face_normals)
    min_dot = float(np.cos(np.radians(max_normal_angle_deg)))

    target_dense = np.zeros((target_mesh.vertex_count, len(names)), dtype=np.float64)
    projections: list[WeightVertexProjection] = []
    reasons: dict[str, int] = {}
    valid_distances: list[float] = []
    valid_angles: list[float] = []

    for vertex_idx, point_raw in enumerate(target_mesh.positions):
        point = point_raw.astype(np.float64)
        normal = target_vertex_normals[vertex_idx]
        if float(np.linalg.norm(normal)) <= 1e-12:
            projections.append(WeightVertexProjection(
                vertex_idx, -1, (0.0, 0.0, 0.0), float("inf"), 180.0,
                False, "target_normal_degenerate"
            ))
            reasons["target_normal_degenerate"] = reasons.get("target_normal_degenerate", 0) + 1
            continue

        match = bvh.nearest(point, normal, min_dot)
        if match is None:
            projections.append(WeightVertexProjection(
                vertex_idx, -1, (0.0, 0.0, 0.0), float("inf"), 180.0,
                False, "no_normal_compatible_source_face"
            ))
            reason = "no_normal_compatible_source_face"
            reasons[reason] = reasons.get(reason, 0) + 1
            continue

        face_idx, projected, bary, distance, normal_dot = match
        angle = float(np.degrees(np.arccos(np.clip(normal_dot, -1.0, 1.0))))
        if distance > max_distance_m:
            projections.append(WeightVertexProjection(
                vertex_idx, face_idx, bary, distance, angle, False, "distance_exceeded"
            ))
            reasons["distance_exceeded"] = reasons.get("distance_exceeded", 0) + 1
            continue

        source_indices = source_mesh.face_vertex_indices[face_idx]
        interpolated = (
            source_dense[int(source_indices[0])] * bary[0]
            + source_dense[int(source_indices[1])] * bary[1]
            + source_dense[int(source_indices[2])] * bary[2]
        )
        total = float(interpolated.sum())
        if total > 1e-12:
            interpolated /= total
            interpolated[interpolated < min_weight] = 0.0
            post_trim = float(interpolated.sum())
            if post_trim > 1e-12:
                interpolated /= post_trim
            target_dense[vertex_idx] = interpolated
        projections.append(WeightVertexProjection(
            vertex_idx, face_idx, bary, distance, angle, True, ""
        ))
        valid_distances.append(distance)
        valid_angles.append(angle)

    groups: dict[str, tuple[NDArray[np.int32], NDArray[np.float32]]] = {}
    for column, name in enumerate(names):
        indices = np.flatnonzero(target_dense[:, column] > 0.0).astype(np.int32)
        values = target_dense[indices, column].astype(np.float32)
        groups[name] = (indices, values)

    valid_count = len(valid_distances)
    invalid_count = target_mesh.vertex_count - valid_count
    report = GeometricWeightTransferReport(
        source_vertices=source_mesh.vertex_count,
        source_faces=source_mesh.face_count,
        target_vertices=target_mesh.vertex_count,
        valid_vertices=valid_count,
        invalid_vertices=invalid_count,
        coverage_ratio=valid_count / target_mesh.vertex_count,
        mean_distance_m=float(np.mean(valid_distances)) if valid_count else float("inf"),
        p95_distance_m=float(np.percentile(valid_distances, 95)) if valid_count else float("inf"),
        max_distance_m=float(np.max(valid_distances)) if valid_count else float("inf"),
        mean_normal_angle_deg=float(np.mean(valid_angles)) if valid_count else float("inf"),
        invalid_reasons=reasons,
    )
    return GeometricWeightTransferResult(
        weights=MakeHumanWeights(groups=groups, vertex_count=target_mesh.vertex_count,
                                 metadata=dict(source_weights.metadata)),
        projections=projections,
        report=report,
    )
