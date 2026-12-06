import xml.etree.ElementTree as ET

import numpy as np

from human2sl.core.coordinate_engine import CoordinateSystem
from human2sl.core.export_engine import SLExportPackage, export_sl_collada
from human2sl.core.models import MeshData, WeightData
from human2sl.core.skeleton_engine import BentoBone, BentoSkeleton
from human2sl.specs.sl_spec import SL_MAX_JOINTS_PER_MESH_OBJECT


def _skeleton():
    names = ["mPelvis", "mTorso", "mChest", "mNeck", "mHead", "unused_joint"]
    parents = [None, "mPelvis", "mTorso", "mChest", "mNeck", "mHead"]
    children = {
        "mPelvis": ["mTorso"], "mTorso": ["mChest"], "mChest": ["mNeck"],
        "mNeck": ["mHead"], "mHead": ["unused_joint"], "unused_joint": [],
    }
    bones = {
        name: BentoBone(
            name=name, parent=parents[i], children=children[name],
            bind_position=(0.0, 0.0, float(i) * 0.1),
            pivot=(0.0, 0.0, float(i) * 0.1),
        )
        for i, name in enumerate(names)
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
    root = ET.parse(path).getroot()
    ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}

    joint_array = root.find(".//c:Name_array[@id='compact_palette_skin_joints_arr']", ns)
    assert joint_array is not None
    assert joint_array.attrib["count"] == "2"
    assert joint_array.text.split() == ["mTorso", "mHead"]

    joint_input = root.find(".//c:vertex_weights/c:input[@semantic='JOINT']", ns)
    assert joint_input is not None
    v_text = root.find(".//c:vertex_weights/c:v", ns)
    assert v_text is not None
    pairs = np.asarray([int(x) for x in v_text.text.split()], dtype=np.int32).reshape(-1, 2)
    assert pairs[:, 0].tolist() == [0, 0, 0, 1]
    assert int(pairs[:, 0].max()) < int(joint_array.attrib["count"])

    # Export compacts a copy; the caller's original palette remains untouched.
    assert package.weights.bone_names == ["mTorso", "mChest", "mNeck", "mHead", "unused_joint"]
    assert SL_MAX_JOINTS_PER_MESH_OBJECT == 110
