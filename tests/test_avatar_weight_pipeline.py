from types import SimpleNamespace

import numpy as np
import pytest

from human2sl.core.avatar_weight_pipeline import (
    remap_makehuman_weights_by_provenance,
    transfer_region_weights_from_makehuman,
)
from human2sl.core.coordinate_engine import CoordinateSystem
from human2sl.core.models import MeshData
from human2sl.core.skeleton_engine import BentoBone, BentoSkeleton
from human2sl.core.weight_transfer import MakeHumanWeights
from human2sl.logging_config import ValidationError


def _mesh(source_ids=(10, 11, 12)):
    return MeshData(
        name="region",
        positions=np.asarray([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32),
        face_vertex_indices=np.asarray([[0, 1, 2]], dtype=np.int32),
        source_vertex_indices=np.asarray(source_ids, dtype=np.int32),
    )


def _weights():
    return MakeHumanWeights(
        groups={
            "arm.L": (
                np.asarray([10, 11, 12], dtype=np.int32),
                np.asarray([1.0, 1.0, 1.0], dtype=np.float32),
            ),
            "unused.group": (
                np.asarray([13], dtype=np.int32),
                np.asarray([1.0], dtype=np.float32),
            ),
        },
        vertex_count=20,
        metadata={"version": 110},
    )


def _rig_and_mapping():
    bones = {
        "mPelvis": BentoBone(name="mPelvis", children=["mArmLeft", "mArmRight"]),
        "mArmLeft": BentoBone(
            name="mArmLeft", parent="mPelvis", bind_position=(-1.0, 0.0, 0.0),
            local_transform=np.asarray([[1,0,0,-1],[0,1,0,0],[0,0,1,0],[0,0,0,1]], dtype=np.float32),
            end=(0.0, 0.0, 0.0),
        ),
        "mArmRight": BentoBone(
            name="mArmRight", parent="mPelvis", bind_position=(1.0, 0.0, 0.0),
            local_transform=np.asarray([[1,0,0,1],[0,1,0,0],[0,0,1,0],[0,0,0,1]], dtype=np.float32),
            end=(0.0, 0.0, 0.0),
        ),
    }
    skeleton = BentoSkeleton(
        name="test", version="1", coordinate_system=CoordinateSystem.SL_Z_UP,
        bones=bones, root_bone="mPelvis",
    )
    mapping = SimpleNamespace(entries={
        "mArmLeft": SimpleNamespace(mapping_method="alias_match", mh_source_bones=("arm.L",)),
        "mArmRight": SimpleNamespace(mapping_method="alias_match", mh_source_bones=("arm.L",)),
    })
    return skeleton, mapping


def test_remap_weights_uses_original_source_vertex_ids_and_preserves_sparse_values():
    mesh = _mesh()
    remapped, report = remap_makehuman_weights_by_provenance(_weights(), mesh)

    indices, values = remapped.groups["arm.L"]
    np.testing.assert_array_equal(indices, [0, 1, 2])
    np.testing.assert_array_equal(values, [1.0, 1.0, 1.0])
    assert remapped.groups["unused.group"][0].size == 0
    assert remapped.vertex_count == 3
    assert remapped.metadata["version"] == 110
    assert report["source_vertex_count"] == 20
    assert report["source_weighted_mesh_vertices"] == 3
    assert report["mesh_vertices_without_source_weight"] == 0


def test_remap_rejects_missing_or_ambiguous_provenance():
    mesh = _mesh()
    mesh.source_vertex_indices = None
    with pytest.raises(ValidationError, match="no source_vertex_indices"):
        remap_makehuman_weights_by_provenance(_weights(), mesh)

    duplicate = _mesh((10, 10, 12))
    with pytest.raises(ValidationError, match="duplicate source vertex IDs"):
        remap_makehuman_weights_by_provenance(_weights(), duplicate)

    out_of_range = _mesh((10, 11, 99))
    with pytest.raises(ValidationError, match="outside the MHW vertex domain"):
        remap_makehuman_weights_by_provenance(_weights(), out_of_range)


def test_region_transfer_resolves_clear_fanout_and_reports_ambiguous_vertex():
    mesh = _mesh()
    skeleton, mapping = _rig_and_mapping()
    result = transfer_region_weights_from_makehuman(
        _weights(), mesh, mapping, skeleton, strict_fanout=False,
    )

    assert result.weights.vertex_bone_weights.shape == (3, 3)
    assert result.weights.bone_names == ["mArmLeft", "mArmRight", "mPelvis"]
    assert np.all(np.count_nonzero(result.weights.vertex_bone_weights > 1e-8, axis=1) == 1)
    assert result.resolution.report.resolved_fanout_vertices == 2
    assert result.resolution.report.ambiguous_fanout_vertices == 1
    assert result.resolution.unresolved["arm.L"].tolist() == [2]
    assert result.source_vertex_count == 20
    assert result.mapped_mesh_vertices == 3
    assert result.mesh_vertices_without_source_weight == 0
    assert np.allclose(result.weights.vertex_bone_weights.sum(axis=1), 1.0)
