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
    assert result.unresolved["head"].tolist() == [0]
    assert result.report.vertices_root_fallback == 1
    slot = int(np.argmax(result.weights.vertex_bone_weights[0]))
    assert result.weights.bone_names[
        int(result.weights.vertex_bone_indices[0, slot])
    ] == "mPelvis"


def test_geometric_fanout_requires_sl_bind_space_skeleton():
    skeleton = _skeleton()
    skeleton.coordinate_system = CoordinateSystem.MAKEHUMAN_Y_UP
    with pytest.raises(ValidationError, match="SL_Z_UP"):
        build_bento_bind_segments(skeleton)
