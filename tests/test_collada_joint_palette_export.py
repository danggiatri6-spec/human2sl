import pytest
import xml.etree.ElementTree as ET

import numpy as np

from human2sl.core.coordinate_engine import CoordinateSystem
from human2sl.core.collada_viewer_audit import audit_collada_skin_for_viewer
from human2sl.core.export_engine import SLExportPackage, export_sl_collada
from human2sl.core.models import MeshData, WeightData
from human2sl.core.skeleton_engine import BentoBone, BentoSkeleton
from human2sl.specs.sl_spec import SL_MAX_JOINTS_PER_MESH_OBJECT


def _skeleton():
    parents = {
        "mPelvis": None,
        "mTorso": "mPelvis",
        "mChest": "mTorso",
        "mNeck": "mChest",
        "mHead": "mNeck",
        "mHipRight": "mPelvis",
        "mKneeRight": "mHipRight",
        "mFootRight": "mKneeRight",
        "mHipLeft": "mPelvis",
        "mKneeLeft": "mHipLeft",
        "mFootLeft": "mKneeLeft",
        "unused_joint": "mHead",
    }
    children = {name: [] for name in parents}
    for name, parent in parents.items():
        if parent is not None:
            children[parent].append(name)
    bones = {
        name: BentoBone(
            name=name, parent=parents[name], children=children[name],
            bind_position=(0.0, 0.0, float(i) * 0.1),
            pivot=(0.0, 0.0, float(i) * 0.1),
        )
        for i, name in enumerate(parents)
    }
    rig = BentoSkeleton("export_fixture", "1", CoordinateSystem.SL_Z_UP, bones, "mPelvis")
    rig.recompute_global_transforms()
    return rig

def test_collada_export_writes_compact_joint_names_and_remapped_vertex_indices(tmp_path):
    mesh = MeshData(
        name="one_vertex",
        positions=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        face_vertex_indices=np.zeros((0, 3), dtype=np.int32),
    )
    weights = WeightData(
        bone_names=["mTorso", "mChest", "mNeck", "mHead", "unused_joint"],
        vertex_bone_indices=np.array([[0, 1, 2, 3]], dtype=np.int32),
        vertex_bone_weights=np.array([[0.6, 0.0, 0.0, 0.4]], dtype=np.float32),
    )
    package = SLExportPackage(
        mesh=mesh, skeleton=_skeleton(), weights=weights,
        output_dir=tmp_path, asset_name="compact_palette",
    )
    path = export_sl_collada(package)
    audit = audit_collada_skin_for_viewer(path)
    assert audit["skinned"] is True
    assert audit["controllers"][0]["joint_count"] == 11
    assert audit["controllers"][0]["legacy_rig_ready"] is True
    assert audit["controllers"][0]["scene_joint_mapping_complete"] is True
    assert audit["controllers"][0]["scene_joint_count"] == 12
    assert audit["controllers"][0]["joint_position_scene_gate_passed"] is False
    assert audit["controllers"][0]["max_positive_influences"] == 2
    assert audit["controllers"][0]["max_bind_identity_error"] < 2e-4
    assert audit["viewer_import_verified"] is False
    root = ET.parse(path).getroot()
    ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}

    joint_array = root.find(".//c:Name_array[@id='compact_palette_skin_joints_arr']", ns)
    assert joint_array is not None
    assert joint_array.attrib["count"] == "11"
    joint_names = joint_array.text.split()
    assert joint_names[:2] == ["mTorso", "mHead"]
    assert all(name in joint_names for name in (
        "mPelvis", "mTorso", "mChest", "mNeck", "mHead",
        "mHipRight", "mKneeRight", "mFootRight",
        "mHipLeft", "mKneeLeft", "mFootLeft",
    ))

    joint_input = root.find(".//c:vertex_weights/c:input[@semantic='JOINT']", ns)
    assert joint_input is not None
    v_text = root.find(".//c:vertex_weights/c:v", ns)
    assert v_text is not None
    pairs = np.asarray([int(x) for x in v_text.text.split()], dtype=np.int32).reshape(-1, 2)
    assert pairs[:, 0].tolist() == [0, 3, 4, 1]
    assert int(pairs[:, 0].max()) < int(joint_array.attrib["count"])

    # Export compacts a copy; the caller's original palette remains untouched.
    assert package.weights.bone_names == ["mTorso", "mChest", "mNeck", "mHead", "unused_joint"]
    assert SL_MAX_JOINTS_PER_MESH_OBJECT == 110



def test_viewer_audit_rejects_corrupted_inverse_bind_matrix(tmp_path):
    mesh = MeshData(
        name="one_vertex",
        positions=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        face_vertex_indices=np.zeros((0, 3), dtype=np.int32),
    )
    weights = WeightData(
        bone_names=["mTorso", "mHead"],
        vertex_bone_indices=np.array([[0, 0, 0, 1]], dtype=np.int32),
        vertex_bone_weights=np.array([[0.2, 0.3, 0.0, 0.5]], dtype=np.float32),
    )
    path = export_sl_collada(SLExportPackage(
        mesh=mesh, skeleton=_skeleton(), weights=weights,
        output_dir=tmp_path, asset_name="bad_ibm",
    ))
    tree = ET.parse(path)
    ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
    ibm = tree.find(".//c:float_array[@id='bad_ibm_skin_ibm_arr']", ns)
    assert ibm is not None
    values = ibm.text.split()
    values[0] = str(float(values[0]) + 0.5)
    ibm.text = " ".join(values)
    tree.write(path, encoding="utf-8", xml_declaration=True)

    import pytest
    from human2sl.logging_config import ValidationError

    with pytest.raises(ValidationError, match="inverse-bind"):
        audit_collada_skin_for_viewer(path)


def test_viewer_audit_rejects_vertex_weights_stream_count_mismatch(tmp_path):
    mesh = MeshData(
        name="one_vertex",
        positions=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        face_vertex_indices=np.zeros((0, 3), dtype=np.int32),
    )
    weights = WeightData(
        bone_names=["mTorso", "mHead"],
        vertex_bone_indices=np.array([[0, 0, 0, 1]], dtype=np.int32),
        vertex_bone_weights=np.array([[0.2, 0.3, 0.0, 0.5]], dtype=np.float32),
    )
    path = export_sl_collada(SLExportPackage(
        mesh=mesh, skeleton=_skeleton(), weights=weights,
        output_dir=tmp_path, asset_name="bad_stream",
    ))
    tree = ET.parse(path)
    ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
    vcount = tree.find(".//c:vertex_weights/c:vcount", ns)
    assert vcount is not None
    vcount.text = "3"
    tree.write(path, encoding="utf-8", xml_declaration=True)

    import pytest
    from human2sl.logging_config import ValidationError

    with pytest.raises(ValidationError, match="vcount"):
        audit_collada_skin_for_viewer(path)



def test_viewer_audit_requires_transform_sid_on_joint_nodes(tmp_path):
    import pytest
    from human2sl.logging_config import ValidationError

    mesh = MeshData(
        name="one_vertex",
        positions=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        face_vertex_indices=np.zeros((0, 3), dtype=np.int32),
    )
    weights = WeightData(
        bone_names=["mTorso", "mHead"],
        vertex_bone_indices=np.array([[0, 0, 0, 1]], dtype=np.int32),
        vertex_bone_weights=np.array([[0.2, 0.3, 0.0, 0.5]], dtype=np.float32),
    )
    path = export_sl_collada(SLExportPackage(
        mesh=mesh, skeleton=_skeleton(), weights=weights,
        output_dir=tmp_path, asset_name="bad_joint_sid",
    ))
    tree = ET.parse(path)
    ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
    node = tree.find(".//c:node[@id='unused_joint']/c:matrix", ns)
    assert node is not None
    node.attrib["sid"] = "matrix"
    tree.write(path, encoding="utf-8", xml_declaration=True)

    with pytest.raises(ValidationError, match="scene joint 'unused_joint'"):
        audit_collada_skin_for_viewer(path)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("unit", "meter=1"),
        ("up_axis", "Z_UP"),
        ("bind_shape", "identity bind_shape_matrix"),
    ],
)
def test_viewer_audit_rejects_non_sl_bind_space_metadata(tmp_path, mutation, message):
    import pytest
    from human2sl.logging_config import ValidationError

    mesh = MeshData(
        name="one_vertex",
        positions=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        face_vertex_indices=np.zeros((0, 3), dtype=np.int32),
    )
    weights = WeightData(
        bone_names=["mTorso", "mHead"],
        vertex_bone_indices=np.array([[0, 0, 0, 1]], dtype=np.int32),
        vertex_bone_weights=np.array([[0.2, 0.3, 0.0, 0.5]], dtype=np.float32),
    )
    path = export_sl_collada(SLExportPackage(
        mesh=mesh, skeleton=_skeleton(), weights=weights,
        output_dir=tmp_path, asset_name=f"bad_{mutation}",
    ))
    tree = ET.parse(path)
    ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
    if mutation == "unit":
        tree.find(".//c:asset/c:unit", ns).attrib["meter"] = "0.01"
    elif mutation == "up_axis":
        tree.find(".//c:asset/c:up_axis", ns).text = "Y_UP"
    else:
        bind = tree.find(".//c:bind_shape_matrix", ns)
        values = bind.text.split()
        values[12] = "0.25"
        bind.text = " ".join(values)
    tree.write(path, encoding="utf-8", xml_declaration=True)

    with pytest.raises(ValidationError, match=message):
        audit_collada_skin_for_viewer(path)


def test_viewer_audit_rejects_positive_weight_on_null_joint_slot(tmp_path):
    import pytest
    from human2sl.logging_config import ValidationError

    mesh = MeshData(
        name="one_vertex",
        positions=np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        face_vertex_indices=np.zeros((0, 3), dtype=np.int32),
    )
    weights = WeightData(
        bone_names=["mTorso", "mHead"],
        vertex_bone_indices=np.array([[0, 0, 0, 1]], dtype=np.int32),
        vertex_bone_weights=np.array([[0.2, 0.3, 0.0, 0.5]], dtype=np.float32),
    )
    path = export_sl_collada(SLExportPackage(
        mesh=mesh, skeleton=_skeleton(), weights=weights,
        output_dir=tmp_path, asset_name="positive_null_joint",
    ))
    tree = ET.parse(path)
    ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
    stream = tree.find(".//c:vertex_weights/c:v", ns)
    values = stream.text.split()
    values[0] = "-1"
    stream.text = " ".join(values)
    tree.write(path, encoding="utf-8", xml_declaration=True)

    with pytest.raises(ValidationError, match="positive weight to a null JOINT"):
        audit_collada_skin_for_viewer(path)
