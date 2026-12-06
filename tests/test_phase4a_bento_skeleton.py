"""Phase 4A Tests: Official SL Bento Skeleton (133 bones), Hierarchy, Matrices, and MH Mapping."""

from pathlib import Path

import numpy as np
import pytest

from human2sl.core.coordinate_engine import CoordinateSystem, Transform3D
from human2sl.core.mesh_engine import load_obj
from human2sl.core.skeleton_engine import (
    BentoBone,
    BentoSkeleton,
    convert_skeleton_coordinate_system,
    load_makehuman_skeleton,
    load_sl_bento_skeleton,
    validate_skeleton_for_sl,
)
from human2sl.core.skeleton_mapping import map_makehuman_to_sl_skeleton
from human2sl.logging_config import ValidationError

SL_SKEL_XML = Path("assets/reference/sl_avatar/avatar_skeleton.xml")
MH_DATA = Path(r"C:\Users\Administrator\3d-gen\vendor\mh\makehuman\data")
REAL_BASE_OBJ = MH_DATA / "3dobjs" / "base.obj"
REAL_MHSKEL = MH_DATA / "rigs" / "default.mhskel"


@pytest.mark.skipif(not SL_SKEL_XML.is_file(), reason="Official avatar_skeleton.xml not present")
def test_official_sl_bento_skeleton_count_hierarchy_and_matrices(tmp_path: Path) -> None:
    skel = load_sl_bento_skeleton(SL_SKEL_XML)
    assert skel.bone_count == 133
    assert len(skel.collision_volumes) == 26
    assert skel.root_bone == "mPelvis"
    assert validate_skeleton_for_sl(skel) == []

    # Verify Bento extended groups exist
    for bname in ("mHandThumb1Left", "mHandPinky3Right", "mFaceJaw", "mTail1", "mWing1Left", "mHindLimb1Left"):
        assert bname in skel.bones

    # Preorder traversal visits every bone once without cycles
    ordered = skel.traverse_preorder()
    assert len(ordered) == 133

    # Global transform of mHead must equal chain product from mPelvis
    chain = ["mPelvis", "mSpine1", "mSpine2", "mTorso", "mSpine3", "mSpine4", "mChest", "mNeck", "mHead"]
    mat = np.eye(4, dtype=np.float32)
    for b in chain:
        mat = mat @ skel.get_bone(b).local_transform
    assert np.allclose(mat, skel.get_bone("mHead").global_transform, atol=1e-5)

    # JSON save & reload roundtrip
    jpath = skel.to_json(tmp_path / "sl_bento.json")
    reloaded = BentoSkeleton.from_json(jpath)
    assert reloaded.bone_count == 133
    assert np.allclose(reloaded.get_bone("mHead").global_transform, mat, atol=1e-5)


def test_cycle_and_missing_parent_rejected() -> None:
    b1 = BentoBone(name="a", parent="b", children=["b"])
    b2 = BentoBone(name="b", parent="a", children=["a"])
    bad = BentoSkeleton("bad", "1.0", CoordinateSystem.SL_Z_UP, bones={"a": b1, "b": b2}, root_bone="a")
    with pytest.raises(ValidationError):
        bad.validate_hierarchy()


@pytest.mark.skipif(
    not (SL_SKEL_XML.is_file() and REAL_BASE_OBJ.is_file() and REAL_MHSKEL.is_file()),
    reason="Official SL XML or MakeHuman rig files not present",
)
def test_real_makehuman_skeleton_conversion_and_bento_mapping() -> None:
    sl_skel = load_sl_bento_skeleton(SL_SKEL_XML)
    mh_base = load_obj(REAL_BASE_OBJ)
    mh_skel = load_makehuman_skeleton(REAL_MHSKEL, mh_base)
    assert mh_skel.bone_count == 163

    # Reversible coordinate + unit transform
    r = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    tf = Transform3D(r, 0.112, np.zeros(3, dtype=np.float32), CoordinateSystem.MAKEHUMAN_Y_UP, CoordinateSystem.SL_Z_UP)
    mh_sl = convert_skeleton_coordinate_system(mh_skel, tf)
    mh_back = convert_skeleton_coordinate_system(mh_sl, tf.inverse())
    rt_err = max(
        float(np.linalg.norm(np.array(mh_back.bones[k].world_position) - np.array(mh_skel.bones[k].world_position)))
        for k in mh_skel.bones
    )
    assert rt_err < 1e-4

    # Align root pelvis to mPelvis and map
    delta = np.array(sl_skel.get_bone("mPelvis").world_position) - np.array(mh_sl.get_bone("root").world_position)
    tf_aligned = Transform3D(r, 0.112, delta.astype(np.float32), CoordinateSystem.MAKEHUMAN_Y_UP, CoordinateSystem.SL_Z_UP)
    mh_aligned = convert_skeleton_coordinate_system(mh_skel, tf_aligned)

    res = map_makehuman_to_sl_skeleton(mh_aligned, sl_skel)
    assert res.mapped_count == 65
    assert res.unmapped_count == 68
    assert res.entries["mPelvis"].mapping_method == "alias_match"
    assert res.entries["mHead"].source_reuse is True
    assert res.entries["mHandThumb1Left"].mapping_method == "alias_match"
    assert res.entries["mFootLeft"].mapping_method == "multi_source"
    # Creature bones honestly marked unmappable
    for creature_bone in ("mTail1", "mWing1Left", "mHindLimb1Left"):
        assert res.entries[creature_bone].mapping_method == "unmappable"
        assert res.entries[creature_bone].needs_manual_calibration is True


def test_coordinate_conversion_preserves_full_hierarchy_with_rotated_parent() -> None:
    from human2sl.core.skeleton_engine import _make_mat4

    root_local = _make_mat4((1.0, 2.0, 3.0), (0.0, 0.0, 90.0))
    child_local = _make_mat4((2.0, 0.0, 0.0), (0.0, 45.0, 0.0))
    root = BentoBone(name="root", children=["child"], local_transform=root_local)
    child = BentoBone(name="child", parent="root", local_transform=child_local)
    skel = BentoSkeleton(
        "rotated", "1.0", CoordinateSystem.MAKEHUMAN_Y_UP,
        bones={"root": root, "child": child}, root_bone="root"
    )
    skel.validate_hierarchy()
    skel.recompute_global_transforms()

    basis = np.array([[0, 0, 1], [-1, 0, 0], [0, 1, 0]], dtype=np.float32)
    tf = Transform3D(
        basis, 0.1, np.array([0.4, -0.2, 0.7], dtype=np.float32),
        CoordinateSystem.MAKEHUMAN_Y_UP, CoordinateSystem.SL_Z_UP
    )
    converted = convert_skeleton_coordinate_system(skel, tf)
    expected_child_pos = tf.apply(
        np.asarray([skel.bones["child"].world_position], dtype=np.float32)
    )[0]
    assert np.allclose(converted.bones["child"].world_position, expected_child_pos, atol=1e-5)
    assert not np.allclose(
        converted.bones["child"].local_transform[:3, 3],
        expected_child_pos - np.asarray(converted.bones["root"].world_position),
        atol=1e-4,
    )
    rebuilt = converted.bones["root"].global_transform @ converted.bones["child"].local_transform
    assert np.allclose(rebuilt, converted.bones["child"].global_transform, atol=2e-5)

    roundtrip = convert_skeleton_coordinate_system(converted, tf.inverse())
    assert np.allclose(
        roundtrip.bones["child"].global_transform,
        skel.bones["child"].global_transform,
        atol=2e-5,
    )
    assert np.allclose(
        converted.bones["child"].global_transform @ converted.bones["child"].inverse_bind_transform,
        np.eye(4),
        atol=2e-5,
    )


def test_rotation_error_is_relative_angle_not_euler_vector_length() -> None:
    from human2sl.core.skeleton_mapping import _rotation_error_degrees

    identity = np.eye(4, dtype=np.float32)
    rotated = np.eye(4, dtype=np.float32)
    angle = np.radians(30.0)
    rotated[:3, :3] = np.array([
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)
    assert _rotation_error_degrees(identity, identity) == pytest.approx(0.0, abs=1e-5)
    assert _rotation_error_degrees(identity, rotated) == pytest.approx(30.0, abs=1e-4)


def test_makehuman_missing_joint_is_rejected_not_origin_fallback(tmp_path: Path) -> None:
    from human2sl.core.skeleton_engine import load_makehuman_skeleton
    from human2sl.core.models import MeshData

    rig = {
        "name": "bad_rig",
        "bones": {"root": {"head": "missing", "tail": "tail", "parent": None}},
        "joints": {"tail": [0]}
    }
    rig_path = tmp_path / "bad.mhskel"
    rig_path.write_text(__import__("json").dumps(rig), encoding="utf-8")
    mesh = MeshData(name="fixture", positions=np.array([[0.0, 0.0, 0.0]], dtype=np.float32))
    with pytest.raises(ValidationError, match="no 'head' joint definition"):
        load_makehuman_skeleton(rig_path, mesh)


def test_arm_skeleton_pose_alignment_rotates_full_hand_subtree() -> None:
    from human2sl.core.skeleton_engine import _make_mat4
    from human2sl.core.skeleton_mapping import align_makehuman_arms_to_sl_t_pose

    source_bones = {
        "root": BentoBone(name="root", children=["upperarm01.L", "upperarm01.R"]),
        "upperarm01.L": BentoBone(
            name="upperarm01.L", parent="root", children=["lowerarm01.L"],
            local_transform=_make_mat4((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        ),
        "lowerarm01.L": BentoBone(
            name="lowerarm01.L", parent="upperarm01.L", children=["wrist.L"],
            local_transform=_make_mat4((1.0, -1.0, 0.0), (0.0, 0.0, 0.0))
        ),
        "wrist.L": BentoBone(
            name="wrist.L", parent="lowerarm01.L", children=["finger.L"],
            local_transform=_make_mat4((1.0, -1.0, 0.0), (0.0, 0.0, 0.0))
        ),
        "finger.L": BentoBone(
            name="finger.L", parent="wrist.L",
            local_transform=_make_mat4((0.2, 0.0, 0.0), (0.0, 0.0, 0.0))
        ),
        "upperarm01.R": BentoBone(
            name="upperarm01.R", parent="root", children=["lowerarm01.R"],
            local_transform=_make_mat4((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        ),
        "lowerarm01.R": BentoBone(
            name="lowerarm01.R", parent="upperarm01.R", children=["wrist.R"],
            local_transform=_make_mat4((1.0, 1.0, 0.0), (0.0, 0.0, 0.0))
        ),
        "wrist.R": BentoBone(
            name="wrist.R", parent="lowerarm01.R",
            local_transform=_make_mat4((1.0, 1.0, 0.0), (0.0, 0.0, 0.0))
        ),
    }
    source = BentoSkeleton(
        "mh_fixture", "1.0", CoordinateSystem.SL_Z_UP,
        bones=source_bones, root_bone="root"
    )
    source.validate_hierarchy()
    source.recompute_global_transforms()

    target_bones = {
        "root": BentoBone(name="root", children=[
            "mShoulderLeft", "mWristLeft", "mShoulderRight", "mWristRight"
        ]),
        "mShoulderLeft": BentoBone(name="mShoulderLeft", parent="root"),
        "mWristLeft": BentoBone(
            name="mWristLeft", parent="root",
            local_transform=_make_mat4((2.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        ),
        "mShoulderRight": BentoBone(name="mShoulderRight", parent="root"),
        "mWristRight": BentoBone(
            name="mWristRight", parent="root",
            local_transform=_make_mat4((2.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        ),
    }
    target = BentoSkeleton(
        "sl_fixture", "1.0", CoordinateSystem.SL_Z_UP,
        bones=target_bones, root_bone="root"
    )
    target.validate_hierarchy()
    target.recompute_global_transforms()

    aligned, angles = align_makehuman_arms_to_sl_t_pose(source, target)
    for side, wrist in (("Left", "wrist.L"), ("Right", "wrist.R")):
        shoulder = "upperarm01.L" if side == "Left" else "upperarm01.R"
        vec = (
            np.asarray(aligned.bones[wrist].world_position)
            - np.asarray(aligned.bones[shoulder].world_position)
        )
        assert vec[0] > 0
        assert abs(float(vec[1])) < 1e-5
        assert angles[side] > 0
    # The finger remains a descendant of the rotated arm and its segment length is preserved.
    before_len = np.linalg.norm(
        np.asarray(source.bones["finger.L"].world_position)
        - np.asarray(source.bones["wrist.L"].world_position)
    )
    after_len = np.linalg.norm(
        np.asarray(aligned.bones["finger.L"].world_position)
        - np.asarray(aligned.bones["wrist.L"].world_position)
    )
    assert after_len == pytest.approx(before_len, abs=1e-5)
    # Alignment is non-destructive.
    assert np.allclose(source.bones["wrist.L"].world_position, (2.0, -2.0, 0.0))
