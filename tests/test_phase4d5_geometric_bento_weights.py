import numpy as np
import pytest

from human2sl.core.coordinate_engine import CoordinateSystem
from human2sl.core.geometric_bento_weights import (
    build_bento_bind_segments,
    transfer_projected_weights_to_bento_geometrically,
)
from human2sl.core.models import MeshData
from human2sl.core.skeleton_engine import BentoBone, BentoSkeleton
from human2sl.core.skeleton_mapping import BoneMappingEntry, SkeletonMappingResult
from human2sl.core.weight_transfer import MakeHumanWeights
from human2sl.logging_config import ValidationError


def _skeleton():
    bones = {
        "mPelvis": BentoBone(
            name="mPelvis", parent=None, children=["mA", "mB"],
            local_transform=np.eye(4, dtype=np.float32),
            end=(0.0, 0.0, 0.1),
        ),
        "mA": BentoBone(
            name="mA", parent="mPelvis", children=[],
            local_transform=np.asarray([
                [1, 0, 0, 0.0], [0, 1, 0, 0.0],
                [0, 0, 1, 0.0], [0, 0, 0, 1],
            ], dtype=np.float32),
            end=(0.0, 1.0, 0.0),
        ),
        "mB": BentoBone(
            name="mB", parent="mPelvis", children=[],
            local_transform=np.asarray([
                [1, 0, 0, 0.1], [0, 1, 0, 0.0],
                [0, 0, 1, 0.0], [0, 0, 0, 1],
            ], dtype=np.float32),
            end=(0.0, 1.0, 0.0),
        ),
    }
    return BentoSkeleton(
        name="test", version="2", coordinate_system=CoordinateSystem.SL_Z_UP,
        bones=bones, root_bone="mPelvis",
    )


def _mapping(skeleton):
    entries = {
        "mA": BoneMappingEntry("mA", ("head",), "anatomical_position", 0.9, 0, 0, False),
        "mB": BoneMappingEntry("mB", ("head",), "anatomical_position", 0.9, 0, 0, False),
    }
    return SkeletonMappingResult(
        sl_skeleton=skeleton, mh_skeleton=skeleton, entries=entries,
        mapped_count=2, unmapped_count=0,
    )


def _weights(vertex_count):
    return MakeHumanWeights(
        groups={
            "head": (
                np.arange(vertex_count, dtype=np.int32),
                np.ones(vertex_count, dtype=np.float32),
            )
        },
        vertex_count=vertex_count,
    )


def test_bind_segments_use_global_transform_and_local_bone_end():
    segments = build_bento_bind_segments(_skeleton())
    np.testing.assert_allclose(segments["mA"].start, [0, 0, 0])
    np.testing.assert_allclose(segments["mA"].end, [0, 1, 0])
    np.testing.assert_allclose(segments["mB"].start, [0.1, 0, 0])
    np.testing.assert_allclose(segments["mB"].end, [0.1, 1, 0])


def test_geometric_fanout_prefers_nearest_bone_segment_and_normalizes():
    skeleton = _skeleton()
    mesh = MeshData(
        name="target",
        positions=np.asarray([[0.005, 0.5, 0], [0.095, 0.5, 0]], dtype=np.float32),
    )
    result = transfer_projected_weights_to_bento_geometrically(
        _weights(2), mesh, _mapping(skeleton), skeleton,
        distance_temperature_m=0.01, min_dominant_probability=0.60,
    )
    names = result.weights.bone_names
    indices = result.weights.vertex_bone_indices
    values = result.weights.vertex_bone_weights
    dense = np.zeros((2, len(names)), dtype=np.float64)
    for slot in range(indices.shape[1]):
        np.add.at(dense, (np.arange(2), indices[:, slot]), values[:, slot])
    assert dense[0, names.index("mA")] > dense[0, names.index("mB")]
    assert dense[1, names.index("mB")] > dense[1, names.index("mA")]
    np.testing.assert_allclose(dense.sum(axis=1), [1, 1], atol=1e-6)
    assert result.report.resolved_fanout_vertices == 2
    assert result.report.ambiguous_fanout_vertices == 0
    assert result.report.max_influences <= 4


def test_geometric_fanout_rejects_equal_distance_ambiguity_in_strict_mode():
    skeleton = _skeleton()
    mesh = MeshData(
        name="target",
        positions=np.asarray([[0.05, 0.5, 0]], dtype=np.float32),
    )
    with pytest.raises(ValidationError, match="ambiguous or out-of-range"):
        transfer_projected_weights_to_bento_geometrically(
            _weights(1), mesh, _mapping(skeleton), skeleton,
            distance_temperature_m=0.01, min_dominant_probability=0.60,
            strict=True,
        )


def test_non_strict_geometric_fanout_reports_ambiguity_and_uses_explicit_root_fallback():
    skeleton = _skeleton()
    mesh = MeshData(
        name="target",
        positions=np.asarray([[0.05, 0.5, 0]], dtype=np.float32),
    )
    result = transfer_projected_weights_to_bento_geometrically(
        _weights(1), mesh, _mapping(skeleton), skeleton,
        distance_temperature_m=0.01, min_dominant_probability=0.60,
        strict=False,
    )
    assert result.report.ambiguous_fanout_vertices == 1
    assert result.report.soft_assigned_fanout_vertices == 1
    assert result.unresolved["head"].tolist() == [0]
    assert result.report.vertices_root_fallback == 0
    dense = np.zeros(len(result.weights.bone_names), dtype=np.float64)
    for slot, bone_index in enumerate(result.weights.vertex_bone_indices[0]):
        dense[int(bone_index)] += float(result.weights.vertex_bone_weights[0, slot])
    assert dense[result.weights.bone_names.index("mA")] == pytest.approx(0.5, abs=1e-4)
    assert dense[result.weights.bone_names.index("mB")] == pytest.approx(0.5, abs=1e-4)
    assert dense[result.weights.bone_names.index("mPelvis")] == pytest.approx(0.0, abs=1e-6)


def test_geometric_fanout_requires_sl_bind_space_skeleton():
    skeleton = _skeleton()
    skeleton.coordinate_system = CoordinateSystem.MAKEHUMAN_Y_UP
    with pytest.raises(ValidationError, match="SL_Z_UP"):
        build_bento_bind_segments(skeleton)



def test_real_makehuman_head_fanout_is_resolved_against_official_bento_segments():
    from pathlib import Path

    from human2sl.core.coordinate_engine import (
        CoordinateSystem,
        apply_transform_to_mesh,
        normalize_avatar_orientation,
    )
    from human2sl.core.geometric_bento_weights import (
        transfer_projected_weights_to_bento_geometrically,
    )
    from human2sl.core.mesh_engine import load_obj
    from human2sl.core.pose_normalization import normalize_pose_to_sl
    from human2sl.core.skeleton_engine import (
        convert_skeleton_coordinate_system,
        load_makehuman_skeleton,
        load_sl_bento_skeleton,
    )
    from human2sl.core.skeleton_mapping import map_makehuman_to_sl_skeleton
    from human2sl.core.split_engine import split_head_and_body
    from human2sl.core.geometric_weight_transfer import transfer_weights_across_topology
    from human2sl.core.weight_transfer import load_makehuman_weights
    from human2sl.io.llm_loader import load_llm

    root = Path(__file__).resolve().parents[1]
    source_full = load_obj(root / "assets/reference/makehuman/base.obj")
    source_rig = load_makehuman_skeleton(
        root / "tests/fixtures/makehuman/default.mhskel", source_full
    )
    split = split_head_and_body(source_full)
    _, transform = normalize_avatar_orientation(
        source_full, CoordinateSystem.MAKEHUMAN_Y_UP, CoordinateSystem.SL_Z_UP
    )
    source_rig_sl = convert_skeleton_coordinate_system(source_rig, transform)
    target_skeleton = load_sl_bento_skeleton(
        root / "assets/reference/sl_avatar/avatar_skeleton.xml"
    )
    mapping = map_makehuman_to_sl_skeleton(source_rig_sl, target_skeleton)

    source_head = apply_transform_to_mesh(split.head_mesh, transform)
    target_head = load_llm(root / "assets/reference/sl_avatar/head/avatar_head.llm")
    pose = normalize_pose_to_sl(source_head, target_head, "head")
    full_weights = load_makehuman_weights(
        root / "tests/fixtures/makehuman/default_weights.mhw",
        vertex_count=source_full.vertex_count,
    )
    original_to_local = np.full(source_full.vertex_count, -1, dtype=np.int32)
    original_to_local[split.head_mesh.source_vertex_indices] = np.arange(
        split.head_mesh.vertex_count, dtype=np.int32
    )
    local_groups = {}
    for name, (indices, values) in full_weights.groups.items():
        local = original_to_local[indices]
        keep = local >= 0
        local_groups[name] = (local[keep], values[keep])
    local_weights = MakeHumanWeights(
        groups=local_groups, vertex_count=split.head_mesh.vertex_count,
        metadata=full_weights.metadata,
    )
    projected = transfer_weights_across_topology(
        pose.normalized_mesh, target_head, local_weights,
        max_distance_m=0.06, max_normal_angle_deg=65.0,
    )
    resolved = transfer_projected_weights_to_bento_geometrically(
        projected.weights, target_head, mapping, target_skeleton,
        strict=False,
    )

    assert resolved.report.fanout_group_count >= 1
    assert resolved.report.max_influences <= 4
    assert resolved.report.max_weight_sum_error < 1e-5
    assert resolved.weights.vertex_bone_indices.shape[0] == target_head.vertex_count
    assert resolved.report.resolved_fanout_vertices > 0
    sums = resolved.weights.vertex_bone_weights.sum(axis=1)
    np.testing.assert_allclose(sums, np.ones(target_head.vertex_count), atol=1e-5)


def test_anatomical_group_distance_gate_overrides_conservative_default():
    skeleton = _skeleton()
    mesh = MeshData(
        name="surface-offset",
        positions=np.asarray([[0.05, 0.5, 0.12]], dtype=np.float32),
    )
    result = transfer_projected_weights_to_bento_geometrically(
        _weights(1), mesh, _mapping(skeleton), skeleton,
        max_segment_distance_m=0.10,
        max_segment_distance_by_group_m={"head": 0.15},
        strict=False,
    )
    assert result.report.out_of_range_fanout_vertices == 0
    assert result.report.soft_assigned_fanout_vertices == 1
    assert result.report.groups[0].max_segment_distance_m == pytest.approx(0.15)
    assert result.report.vertices_root_fallback == 0
