import numpy as np
import pytest

from human2sl.core.coordinate_engine import CoordinateSystem
from human2sl.core.skeleton_engine import BentoBone, BentoSkeleton, _make_mat4
from human2sl.core.viewer_skinning import build_viewer_skin_joint_transforms
from human2sl.logging_config import ValidationError


def _skeleton():
    root = BentoBone(
        name="mPelvis", parent=None, children=["mTorso"],
        bind_position=(0, 0, 1), pivot=(0, 0, 1), support="base",
        local_transform=_make_mat4((0, 0, 1), (0, 0, 0)),
    )
    torso = BentoBone(
        name="mTorso", parent="mPelvis", children=["mFaceRoot"],
        bind_position=(0, 0, 0.2), pivot=(0, 0, 0.2), support="base",
        local_transform=_make_mat4((0, 0, 0.2), (0, 0, 0)),
    )
    face = BentoBone(
        name="mFaceRoot", parent="mTorso", children=["mFaceJaw"],
        bind_position=(0.1, 0, 0), pivot=(0.1, 0, 0), support="extended",
        local_transform=_make_mat4((0.1, 0, 0), (0, 0, 90)),
    )
    jaw = BentoBone(
        name="mFaceJaw", parent="mFaceRoot", children=[],
        bind_position=(0.05, 0, 0), pivot=(0.05, 0, 0), support="extended",
        local_transform=_make_mat4((0.05, 0, 0), (0, 0, 0)),
    )
    bones = {b.name: b for b in (root, torso, face, jaw)}
    return BentoSkeleton("test", "1", CoordinateSystem.SL_Z_UP, bones, "mPelvis")


def test_total_offset_only_counts_base_support_and_uses_ancestry():
    result = build_viewer_skin_joint_transforms(_skeleton(), ["mFaceJaw"])
    jaw = result["mFaceJaw"]
    # pelvis + torso; extended face/jaw pivots are not accumulated
    np.testing.assert_allclose(jaw.root_to_joint_skin_offset, [0, 0, -1.2])
    assert jaw.base_skeleton_ancestor == "mTorso"
    np.testing.assert_allclose(jaw.root_to_parent_joint_skin_offset, [0, 0, -1.2])


def test_pivot_is_rotated_before_being_added_to_matrix_translation():
    result = build_viewer_skin_joint_transforms(_skeleton(), ["mFaceRoot"])
    item = result["mFaceRoot"]
    expected = item.world_matrix.copy()
    expected[:3, 3] += item.world_matrix[:3, :3] @ item.root_to_joint_skin_offset
    np.testing.assert_allclose(item.pivot_corrected_matrix, expected, atol=1e-7)


def test_missing_joint_is_rejected():
    with pytest.raises(ValidationError, match="missing"):
        build_viewer_skin_joint_transforms(_skeleton(), ["not-a-joint"])


def test_non_sl_coordinate_system_is_rejected():
    skeleton = _skeleton()
    skeleton.coordinate_system = CoordinateSystem.MAKEHUMAN_Y_UP
    with pytest.raises(ValidationError, match="SL_Z_UP"):
        build_viewer_skin_joint_transforms(skeleton, ["mPelvis"])
