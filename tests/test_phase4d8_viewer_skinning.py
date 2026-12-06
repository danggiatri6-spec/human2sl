import struct
import numpy as np
import pytest
from human2sl.core.coordinate_engine import CoordinateSystem
from human2sl.core.models import MeshData
from human2sl.core.skeleton_engine import BentoBone, BentoSkeleton, _make_mat4
from human2sl.core.viewer_skinning import (
    base_skeleton_ancestor, build_classic_viewer_skinning_palette,
    total_skin_offset, transform_llm_mesh_positions,
)
from human2sl.io.llm_loader import load_llm, _mesh_object_transform
from human2sl.logging_config import ValidationError


def _skeleton():
    bones = {
        "mPelvis": BentoBone(name="mPelvis", parent=None, children=["mHipLeft"],
            bind_position=(0, 0, 1), pivot=(0, 0, 1), end=(0, 0, 0.2),
            support="base", local_transform=_make_mat4((0, 0, 1), (0, 0, 0))),
        "mHipLeft": BentoBone(name="mHipLeft", parent="mPelvis", children=["mKneeLeft"],
            bind_position=(0.1, 0, -0.2), pivot=(0.1, 0, 0.8), end=(0, 0, -0.3),
            support="base", local_transform=_make_mat4((0.1, 0, -0.2), (0, 0, 0))),
        "mKneeLeft": BentoBone(name="mKneeLeft", parent="mHipLeft", children=[],
            bind_position=(0, 0, -0.3), pivot=(0.1, 0, 0.5), end=(0, 0, -0.3),
            support="base", local_transform=_make_mat4((0, 0, -0.3), (0, 0, 0))),
    }
    return BentoSkeleton(name="test", version="1", coordinate_system=CoordinateSystem.SL_Z_UP,
        bones=bones, root_bone="mPelvis")


def test_total_skin_offset_and_base_ancestor():
    skeleton = _skeleton()
    np.testing.assert_allclose(total_skin_offset(skeleton, "mKneeLeft"), [0.2, 0, 2.3])
    assert base_skeleton_ancestor(skeleton, skeleton.bones["mKneeLeft"]).name == "mHipLeft"


def test_classic_palette_has_parent_and_child_pivot_corrected_matrices():
    palette = build_classic_viewer_skinning_palette(_skeleton(), ["mKneeLeft"])
    assert [entry.bone_name for entry in palette] == ["mHipLeft", "mKneeLeft"]
    assert [entry.pivot_kind for entry in palette] == [
        "root_to_parent_joint_skin_offset", "root_to_joint_skin_offset"]
    np.testing.assert_allclose(palette[1].matrix[:3, 3], [-0.1, 0, -1.8], atol=1e-6)


def test_classic_palette_preserves_repeated_joint_names():
    palette = build_classic_viewer_skinning_palette(_skeleton(), ["mKneeLeft", "mKneeLeft"])
    assert [entry.bone_name for entry in palette] == [
        "mHipLeft", "mKneeLeft", "mHipLeft", "mKneeLeft"]


def test_mesh_object_transform_scale_rotation_translation():
    mesh = MeshData(name="mesh", positions=np.asarray([[1, 0, 0]], dtype=np.float32),
        object_transform=_mesh_object_transform([2, 3, 4], [0, 0, np.pi / 2], [2, 1, 1]))
    np.testing.assert_allclose(transform_llm_mesh_positions(mesh), [[2, 5, 4]], atol=1e-6)


def _synthetic_llm(path):
    payload = bytearray(b"Linden Binary Mesh 1.0\x00\x00")
    payload += struct.pack("<BB", 1, 0)
    payload += struct.pack("<3f", 2, 3, 4)
    payload += struct.pack("<3f", 0, 0, np.pi / 2)
    payload += struct.pack("<B", 0)
    payload += struct.pack("<3f", 2, 1, 1)
    payload += struct.pack("<H", 1)
    payload += struct.pack("<3f", 1, 0, 0)
    payload += struct.pack("<3f", 0, 0, 1)
    payload += struct.pack("<3f", 0, 1, 0)
    payload += struct.pack("<2f", 0.5, 0.5)
    payload += struct.pack("<f", 2.25)
    payload += struct.pack("<H", 0)
    payload += struct.pack("<H", 1)
    name = b"mKneeLeft\x00"
    payload += name + bytes(64 - len(name))
    path.write_bytes(payload)


def test_llm_loader_preserves_transform_packed_weight_and_joint_names(tmp_path):
    path = tmp_path / "sample.llm"
    _synthetic_llm(path)
    mesh = load_llm(path)
    assert mesh.skin_joint_names == ["mKneeLeft"]
    np.testing.assert_allclose(mesh.legacy_skin_weights, [2.25])
    np.testing.assert_allclose(transform_llm_mesh_positions(mesh), [[2, 5, 4]], atol=1e-6)
    assert mesh.llm_rotation_order == 0


def test_palette_rejects_unknown_joint_names():
    with pytest.raises(ValidationError, match="missing skeleton joints"):
        build_classic_viewer_skinning_palette(_skeleton(), ["missing"])
