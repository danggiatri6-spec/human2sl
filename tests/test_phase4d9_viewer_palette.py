import numpy as np
import pytest

from human2sl.core.coordinate_engine import CoordinateSystem
from human2sl.core.skeleton_engine import BentoBone, BentoSkeleton, _make_mat4
from human2sl.core.viewer_palette import build_viewer_joint_palette
from human2sl.logging_config import ValidationError


def _bone(name, parent, children, pos, pivot, support="base", rot=(0, 0, 0)):
    return BentoBone(
        name=name, parent=parent, children=children, bind_position=pos,
        pivot=pivot, support=support, local_transform=_make_mat4(pos, rot),
    )


def _rig():
    nodes = [
        _bone("root", None, ["pelvis"], (0, 0, 0), (0, 0, 0)),
        _bone("pelvis", "root", ["torso"], (0, 0, 1), (0, 0, 1)),
        _bone("torso", "pelvis", ["faceRoot", "hipL", "hipR"], (0, 0, .2), (0, 0, .2)),
        _bone("faceRoot", "torso", ["jaw"], (.1, 0, 0), (.1, 0, 0), "extended", (0, 0, 90)),
        _bone("jaw", "faceRoot", [], (.05, 0, 0), (.05, 0, 0), "extended"),
        _bone("hipL", "torso", [], (.1, .1, -.1), (.1, .1, -.1)),
        _bone("hipR", "torso", [], (-.1, -.1, -.1), (-.1, -.1, -.1)),
    ]
    return BentoSkeleton("fixture", "1", CoordinateSystem.SL_Z_UP,
                         {b.name: b for b in nodes}, "root")


def test_depth_first_render_order_and_ancestor_insertion():
    palette = build_viewer_joint_palette(_rig(), ["hipR", "jaw", "hipL"])
    assert [(e.bone_name, e.skin_joint_name) for e in palette.entries] == [
        ("torso", None), ("jaw", "jaw"),
        ("torso", None), ("hipL", "hipL"),
        ("torso", None), ("hipR", "hipR"),
    ]
    assert palette.world_matrices.shape == (6, 4, 4)
    assert palette.skin_offsets.shape == (6, 3)


def test_consecutive_child_skin_joints_share_parent_render_entry():
    rig = _rig()
    rig.bones["torso"].children.remove("hipR")
    rig.bones["hipL"].children.append("hipR")
    rig.bones["hipR"].parent = "hipL"
    palette = build_viewer_joint_palette(rig, ["hipL", "hipR"])
    assert [(e.bone_name, e.skin_joint_name) for e in palette.entries] == [
        ("torso", None), ("hipL", "hipL"), ("hipR", "hipR")
    ]
    assert palette.skin_offsets.shape == (3, 3)


def test_110_limit_applies_to_mesh_skin_joints_not_helper_entries():
    palette = build_viewer_joint_palette(_rig(), ["jaw"], max_skin_joints=1)
    assert len(palette.entries) == 2
    with pytest.raises(ValidationError, match="skin joints"):
        build_viewer_joint_palette(_rig(), ["jaw", "hipL"], max_skin_joints=1)


def test_duplicate_or_missing_mesh_joint_names_are_rejected():
    with pytest.raises(ValidationError, match="duplicates"):
        build_viewer_joint_palette(_rig(), ["jaw", "jaw"])
    with pytest.raises(ValidationError, match="missing"):
        build_viewer_joint_palette(_rig(), ["not-present"])


def test_pivot_corrected_matrix_rotates_offset_before_translation():
    palette = build_viewer_joint_palette(_rig(), ["jaw"])
    for i in range(len(palette.entries)):
        expected = palette.world_matrices[i].copy()
        expected[:3, 3] += expected[:3, :3] @ palette.skin_offsets[i]
        np.testing.assert_allclose(palette.pivot_rotated_matrices[i], expected, atol=1e-6)


def test_viewer_owned_avatar_root_is_inserted_above_pelvis_skin_joint():
    rig = _rig()
    rig.bones["root"].pivot = (0.0, 0.0, 1.25)
    palette = build_viewer_joint_palette(rig, ["root"])
    assert [(entry.bone_name, entry.skin_joint_name) for entry in palette.entries] == [
        ("__viewer_avatar_root__", None),
        ("root", "root"),
    ]
    np.testing.assert_allclose(palette.world_matrices[0], np.eye(4), atol=1e-7)
    np.testing.assert_allclose(palette.skin_offsets[0], np.zeros(3), atol=1e-7)
    np.testing.assert_allclose(
        palette.skin_offsets[1],
        -np.asarray(rig.bones["root"].pivot, dtype=np.float64),
        atol=1e-7,
    )
    assert palette.world_matrices.shape[0] == palette.skin_offsets.shape[0] == 2
