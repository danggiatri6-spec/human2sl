import numpy as np
import pytest

from human2sl.core.models import WeightData
from human2sl.core.weight_engine import compact_weight_palette
from human2sl.logging_config import ValidationError
from human2sl.specs.sl_spec import SL_VIEWER_LEGACY_REQUIRED_JOINTS


def test_compacts_unused_bones_and_preserves_positive_influence_semantics():
    weights = WeightData(
        bone_names=["root", "hip", "unused", "chest", "also_unused"],
        vertex_bone_indices=np.array([[1, 3, 2, 0], [3, 1, 4, 0]], dtype=np.int32),
        vertex_bone_weights=np.array([[0.7, 0.2, 0.0, 0.1], [0.2, 0.7, 0.0, 0.1]], dtype=np.float32),
    )
    compact, remap = compact_weight_palette(weights)
    assert compact.bone_names == ["root", "hip", "chest"]
    assert remap == {0: 0, 1: 1, 3: 2}
    np.testing.assert_allclose(compact.vertex_bone_weights, weights.vertex_bone_weights)
    for row in range(weights.vertex_bone_indices.shape[0]):
        for slot in range(weights.vertex_bone_indices.shape[1]):
            if weights.vertex_bone_weights[row, slot] > 0:
                old_name = weights.bone_names[weights.vertex_bone_indices[row, slot]]
                new_name = compact.bone_names[compact.vertex_bone_indices[row, slot]]
                assert new_name == old_name
    assert np.all(compact.vertex_bone_indices >= 0)
    assert np.all(compact.vertex_bone_indices < len(compact.bone_names))


def test_compaction_keeps_stable_original_bone_order_not_vertex_encounter_order():
    weights = WeightData(
        bone_names=["a", "b", "c", "d"],
        vertex_bone_indices=np.array([[3, 1]], dtype=np.int32),
        vertex_bone_weights=np.array([[0.25, 0.75]], dtype=np.float32),
    )
    compact, remap = compact_weight_palette(weights)
    assert compact.bone_names == ["b", "d"]
    assert remap == {1: 0, 3: 1}
    np.testing.assert_array_equal(compact.vertex_bone_indices, [[1, 0]])


def test_zero_weight_slots_for_removed_bones_are_safe_placeholders():
    weights = WeightData(
        bone_names=["unused_first", "used"],
        vertex_bone_indices=np.array([[0, 1, 0, 0]], dtype=np.int32),
        vertex_bone_weights=np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
    )
    compact, _ = compact_weight_palette(weights)
    assert compact.bone_names == ["used"]
    assert compact.vertex_bone_indices.tolist() == [[0, 0, 0, 0]]
    assert compact.vertex_bone_weights.tolist() == [[0.0, 1.0, 0.0, 0.0]]


def test_exactly_110_used_joints_is_accepted_and_111_is_rejected():
    names = [f"joint_{i}" for i in range(111)]
    accepted = WeightData(
        bone_names=names,
        vertex_bone_indices=np.arange(110, dtype=np.int32).reshape(110, 1),
        vertex_bone_weights=np.ones((110, 1), dtype=np.float32),
    )
    compact, _ = compact_weight_palette(accepted, max_joints=110)
    assert len(compact.bone_names) == 110

    rejected = WeightData(
        bone_names=names,
        vertex_bone_indices=np.arange(111, dtype=np.int32).reshape(111, 1),
        vertex_bone_weights=np.ones((111, 1), dtype=np.float32),
    )
    with pytest.raises(ValidationError, match="111 skin joints"):
        compact_weight_palette(rejected, max_joints=110)


def test_empty_positive_influence_palette_is_rejected():
    weights = WeightData(
        bone_names=["root"],
        vertex_bone_indices=np.zeros((1, 1), dtype=np.int32),
        vertex_bone_weights=np.zeros((1, 1), dtype=np.float32),
    )
    with pytest.raises(ValidationError, match="no positive influences"):
        compact_weight_palette(weights)


def test_duplicate_names_and_invalid_indices_are_rejected():
    duplicate_names = WeightData(
        bone_names=["same", "same"],
        vertex_bone_indices=np.array([[0]], dtype=np.int32),
        vertex_bone_weights=np.array([[1.0]], dtype=np.float32),
    )
    with pytest.raises(ValidationError, match="duplicate"):
        compact_weight_palette(duplicate_names)

    invalid_index = WeightData(
        bone_names=["only"],
        vertex_bone_indices=np.array([[1]], dtype=np.int32),
        vertex_bone_weights=np.array([[1.0]], dtype=np.float32),
    )
    with pytest.raises(ValidationError, match="outside"):
        compact_weight_palette(invalid_index)



def test_required_viewer_legacy_bones_are_appended_without_fake_weights():
    weights = WeightData(
        bone_names=["mArmLeft", "mArmRight"],
        vertex_bone_indices=np.array([[0, 1, 0, 0]], dtype=np.int32),
        vertex_bone_weights=np.array([[0.6, 0.4, 0.0, 0.0]], dtype=np.float32),
    )
    compact, remap = compact_weight_palette(
        weights, required_bone_names=SL_VIEWER_LEGACY_REQUIRED_JOINTS,
    )
    assert compact.bone_names[:2] == ["mArmLeft", "mArmRight"]
    assert all(name in compact.bone_names for name in SL_VIEWER_LEGACY_REQUIRED_JOINTS)
    assert len(compact.bone_names) == 13
    assert remap == {0: 0, 1: 1}
    np.testing.assert_array_equal(compact.vertex_bone_weights, weights.vertex_bone_weights)
    assert compact.vertex_bone_indices[0, 0] == 0
    assert compact.vertex_bone_indices[0, 1] == 1


def test_required_viewer_bones_count_toward_110_joint_limit():
    names = [f"used_{i}" for i in range(100)]
    weights = WeightData(
        bone_names=names,
        vertex_bone_indices=np.arange(100, dtype=np.int32).reshape(100, 1),
        vertex_bone_weights=np.ones((100, 1), dtype=np.float32),
    )
    with pytest.raises(ValidationError, match="including required Viewer rig bones"):
        compact_weight_palette(
            weights, max_joints=110,
            required_bone_names=SL_VIEWER_LEGACY_REQUIRED_JOINTS,
        )
