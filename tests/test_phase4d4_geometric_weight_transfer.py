import numpy as np
import pytest

from human2sl.core.geometric_weight_transfer import transfer_weights_across_topology
from human2sl.core.models import MeshData
from human2sl.core.weight_transfer import MakeHumanWeights, load_makehuman_weights
from human2sl.logging_config import ValidationError


def _mesh(name, z, faces=None, reverse=False):
    positions = np.asarray([
        [0.0, 0.0, z],
        [1.0, 0.0, z],
        [1.0, 1.0, z],
        [0.0, 1.0, z],
    ], dtype=np.float32)
    face_indices = np.asarray(faces if faces is not None else [[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    if reverse:
        face_indices = face_indices[:, ::-1].copy()
    return MeshData(name=name, positions=positions, face_vertex_indices=face_indices)


def _weights():
    return MakeHumanWeights(
        groups={
            "bone_A": (np.asarray([0, 1], dtype=np.int32), np.asarray([1.0, 1.0], dtype=np.float32)),
            "bone_B": (np.asarray([2, 3], dtype=np.int32), np.asarray([1.0, 1.0], dtype=np.float32)),
        },
        vertex_count=4,
        metadata={"license": "fixture"},
    )


def test_cross_topology_transfer_uses_barycentric_interpolation_and_normalizes():
    source = _mesh("source", 0.0)
    target = _mesh("target", 0.01)
    result = transfer_weights_across_topology(source, target, _weights(), max_distance_m=0.05)

    assert result.report.valid_vertices == 4
    assert result.report.coverage_ratio == 1.0
    assert result.weights.vertex_count == 4
    assert result.weights.metadata["license"] == "fixture"

    groups = result.weights.groups
    a_indices, a_values = groups["bone_A"]
    b_indices, b_values = groups["bone_B"]
    a = np.zeros(4, dtype=np.float64)
    b = np.zeros(4, dtype=np.float64)
    a[a_indices] = a_values
    b[b_indices] = b_values
    np.testing.assert_allclose(a + b, np.ones(4), atol=1e-6)
    # Source and target topology are equal in this fixture, so each vertex
    # retains its original one-hot influence after barycentric projection.
    np.testing.assert_allclose(a, [1.0, 1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(b, [0.0, 0.0, 1.0, 1.0], atol=1e-6)


def test_cross_topology_transfer_rejects_normal_opposed_surface():
    source = _mesh("source", 0.0)
    target = _mesh("target", 0.01, reverse=True)
    result = transfer_weights_across_topology(
        source, target, _weights(), max_distance_m=0.05,
        max_normal_angle_deg=45.0, orient_source_outward=False,
        orient_target_outward=False,
    )
    assert result.report.valid_vertices == 0
    assert result.report.invalid_reasons["no_normal_compatible_source_face"] == 4


def test_cross_topology_transfer_keeps_distant_vertices_unweighted():
    source = _mesh("source", 0.0)
    target = _mesh("target", 0.2)
    result = transfer_weights_across_topology(source, target, _weights(), max_distance_m=0.05)
    assert result.report.valid_vertices == 0
    assert result.report.invalid_reasons["distance_exceeded"] == 4
    assert all(indices.size == 0 for indices, _ in result.weights.groups.values())


def test_cross_topology_transfer_requires_exact_source_vertex_domain():
    source = _mesh("source", 0.0)
    target = _mesh("target", 0.01)
    bad_weights = MakeHumanWeights(groups={}, vertex_count=3)
    with pytest.raises(ValidationError, match="vertex domain"):
        transfer_weights_across_topology(source, target, bad_weights)


def test_cross_topology_transfer_interpolates_weights_on_different_vertex_layout():
    source = _mesh("source", 0.0)
    target = MeshData(
        name="different_topology",
        positions=np.asarray([
            [0.50, 0.25, 0.01],
            [0.75, 0.25, 0.01],
            [0.50, 0.50, 0.01],
        ], dtype=np.float32),
        face_vertex_indices=np.asarray([[0, 1, 2]], dtype=np.int32),
    )
    result = transfer_weights_across_topology(
        source, target, _weights(), max_distance_m=0.05
    )
    assert result.report.valid_vertices == 3

    a_indices, a_values = result.weights.groups["bone_A"]
    b_indices, b_values = result.weights.groups["bone_B"]
    a = np.zeros(3, dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    a[a_indices] = a_values
    b[b_indices] = b_values
    np.testing.assert_allclose(a + b, np.ones(3), atol=1e-6)
    # The first target vertex projects to source face (0, 1, 2) with
    # barycentrics (0.5, 0.25, 0.25), hence A=0.75 and B=0.25.
    np.testing.assert_allclose([a[0], b[0]], [0.75, 0.25], atol=1e-5)


def test_real_makehuman_head_weights_transfer_to_official_sl_head_mesh():
    from pathlib import Path

    from human2sl.core.coordinate_engine import (
        CoordinateSystem,
        apply_transform_to_mesh,
        normalize_avatar_orientation,
    )
    from human2sl.core.mesh_engine import load_obj
    from human2sl.core.pose_normalization import normalize_pose_to_sl
    from human2sl.core.split_engine import split_head_and_body
    from human2sl.io.llm_loader import load_llm

    root = Path(__file__).resolve().parents[1]
    source_obj = root / "assets" / "reference" / "makehuman" / "base.obj"
    source_mhw = root / "tests" / "fixtures" / "makehuman" / "default_weights.mhw"
    target_llm = root / "assets" / "reference" / "sl_avatar" / "head" / "avatar_head.llm"

    source_full = load_obj(source_obj)
    split = split_head_and_body(source_full)
    assert split.head_mesh.source_vertex_indices is not None

    _, transform = normalize_avatar_orientation(
        source_full,
        CoordinateSystem.MAKEHUMAN_Y_UP,
        CoordinateSystem.SL_Z_UP,
    )
    source_head = apply_transform_to_mesh(split.head_mesh, transform)
    target_head = load_llm(target_llm)
    pose = normalize_pose_to_sl(source_head, target_head, "head")

    full_weights = load_makehuman_weights(source_mhw, vertex_count=source_full.vertex_count)
    original_to_local = np.full(source_full.vertex_count, -1, dtype=np.int32)
    original_to_local[split.head_mesh.source_vertex_indices] = np.arange(
        split.head_mesh.vertex_count, dtype=np.int32
    )

    head_groups = {}
    for name, (indices, values) in full_weights.groups.items():
        local_indices = original_to_local[indices]
        keep = local_indices >= 0
        head_groups[name] = (local_indices[keep], values[keep])

    head_weights = MakeHumanWeights(
        groups=head_groups,
        vertex_count=split.head_mesh.vertex_count,
        metadata=full_weights.metadata,
    )
    result = transfer_weights_across_topology(
        pose.normalized_mesh,
        target_head,
        head_weights,
        max_distance_m=0.06,
        max_normal_angle_deg=65.0,
    )

    assert result.report.valid_vertices > int(target_head.vertex_count * 0.80)
    assert result.report.invalid_vertices < int(target_head.vertex_count * 0.20)
    assert result.weights.vertex_count == target_head.vertex_count

    sums = np.zeros(target_head.vertex_count, dtype=np.float64)
    for indices, values in result.weights.groups.values():
        np.add.at(sums, indices, values)
    mapped = sums > 0.0
    assert np.allclose(sums[mapped], 1.0, atol=1e-5)
