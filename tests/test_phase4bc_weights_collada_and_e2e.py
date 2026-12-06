"""Tests for Bento Weight Engine, Collada DAE Exporter, and MainWindow End-to-End Export."""

import os
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from human2sl.app.main_window import MainWindow
from human2sl.core.export_engine import COLLADA_NS, SLExportPackage, export_sl_collada, validate_collada_dae
from human2sl.core.skeleton_engine import load_sl_bento_skeleton
from human2sl.core.texture_engine import create_checker_texture
from human2sl.core.weight_engine import compute_bento_weights, compute_mapped_bento_weights, validate_weights_for_sl
from human2sl.core.skeleton_mapping import prepare_makehuman_to_sl_rig
from human2sl.io.llm_loader import load_llm

FIXTURE_OBJ = Path(__file__).parent / "fixtures" / "sample_head.obj"
SL_SKEL_XML = Path("assets/reference/sl_avatar/avatar_skeleton.xml")
SL_HEAD_LLM = Path("assets/reference/sl_avatar/head/avatar_head.llm")


def test_bento_weight_computation_and_collada_export(tmp_path: Path) -> None:
    skel = load_sl_bento_skeleton(SL_SKEL_XML)
    sl_head = load_llm(SL_HEAD_LLM)

    weights = compute_bento_weights(sl_head, skel, max_influences=4, mapped_only=False)
    validate_weights_for_sl(weights)
    assert weights.vertex_bone_indices.shape == (sl_head.vertex_count, 4)
    assert np.allclose(weights.vertex_bone_weights.sum(axis=1), 1.0, atol=1e-4)

    pkg = SLExportPackage(
        mesh=sl_head,
        diffuse_texture=create_checker_texture(1024, 64),
        skeleton=skel,
        weights=weights,
        output_dir=tmp_path,
        asset_name="sl_head_rigged",
    )
    dae_path = export_sl_collada(pkg)
    validate_collada_dae(dae_path)

    root = ET.parse(dae_path).getroot()
    ns = {"c": COLLADA_NS}
    assert root.find("c:library_controllers/c:controller/c:skin", ns) is not None
    assert (tmp_path / "sl_head_rigged_diffuse.png").is_file()


def test_main_window_end_to_end_export_sl_package(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    assert window._sl_skeleton is not None
    window.load_obj_file(FIXTURE_OBJ)
    exported = window.export_sl_package(tmp_path)

    assert len(exported) == 2
    for dae in exported:
        assert dae.is_file() and dae.suffix == ".dae"
        validate_collada_dae(dae)
    window.close()
    app.processEvents()


def test_collada_matrix_serialization_uses_column_major_order(tmp_path: Path) -> None:
    from human2sl.core.export_engine import _fmt_collada_matrix

    matrix = np.array([
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0],
        [13.0, 14.0, 15.0, 16.0],
    ], dtype=np.float32)
    serialized = np.fromstring(_fmt_collada_matrix(matrix), sep=" ")
    assert np.array_equal(serialized, matrix.T.reshape(-1))


def test_mapped_weight_api_requires_mapping_and_exports_target_skeleton() -> None:
    from human2sl.core.coordinate_engine import CoordinateSystem
    from human2sl.core.skeleton_engine import BentoBone, BentoSkeleton, _make_mat4

    source_bones = {
        "root": BentoBone(name="root", children=["upperarm01.L", "upperarm01.R"]),
        "upperarm01.L": BentoBone(
            name="upperarm01.L", parent="root", children=["wrist.L"],
            local_transform=_make_mat4((0.0, -1.0, 0.0), (0.0, 0.0, 0.0))
        ),
        "wrist.L": BentoBone(
            name="wrist.L", parent="upperarm01.L",
            local_transform=_make_mat4((1.0, -1.0, 0.0), (0.0, 0.0, 0.0))
        ),
        "upperarm01.R": BentoBone(
            name="upperarm01.R", parent="root", children=["wrist.R"],
            local_transform=_make_mat4((0.0, 1.0, 0.0), (0.0, 0.0, 0.0))
        ),
        "wrist.R": BentoBone(
            name="wrist.R", parent="upperarm01.R",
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
    mapping = prepare_makehuman_to_sl_rig(source, target)
    assert mapping.mapped_count == 4
    assert mapping.arm_alignment_degrees.keys() == {"Left", "Right"}

    mesh = load_llm(SL_HEAD_LLM)
    weights = compute_mapped_bento_weights(mesh, mapping, max_influences=4)
    validate_weights_for_sl(weights)
    assert weights.vertex_bone_indices.shape == (mesh.vertex_count, 4)
    assert set(weights.bone_names) == {"mShoulderLeft", "mWristLeft", "mShoulderRight", "mWristRight"}


def test_mapped_rig_to_collada_export_pipeline(tmp_path: Path) -> None:
    from human2sl.core.coordinate_engine import CoordinateSystem
    from human2sl.core.export_engine import export_mapped_sl_collada
    from human2sl.core.skeleton_engine import BentoBone, BentoSkeleton, _make_mat4

    source_bones = {
        "root": BentoBone(name="root", children=["upperarm01.L", "upperarm01.R"]),
        "upperarm01.L": BentoBone(
            name="upperarm01.L", parent="root", children=["wrist.L"],
            local_transform=_make_mat4((0.0, -1.0, 0.0), (0.0, 0.0, 0.0))
        ),
        "wrist.L": BentoBone(
            name="wrist.L", parent="upperarm01.L",
            local_transform=_make_mat4((1.0, -1.0, 0.0), (0.0, 0.0, 0.0))
        ),
        "upperarm01.R": BentoBone(
            name="upperarm01.R", parent="root", children=["wrist.R"],
            local_transform=_make_mat4((0.0, 1.0, 0.0), (0.0, 0.0, 0.0))
        ),
        "wrist.R": BentoBone(
            name="wrist.R", parent="upperarm01.R",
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
    mapping = prepare_makehuman_to_sl_rig(source, target)
    mesh = load_llm(SL_HEAD_LLM)
    dae = export_mapped_sl_collada(
        mesh, mapping, tmp_path, asset_name="mapped_rig_test"
    )
    validate_collada_dae(dae)
    root = ET.parse(dae).getroot()
    ns = {"c": COLLADA_NS}
    assert root.find("c:library_controllers/c:controller/c:skin", ns) is not None


def test_weight_validation_rejects_out_of_range_bone_indices() -> None:
    from human2sl.core.models import WeightData
    from human2sl.logging_config import ValidationError

    bad = WeightData(
        bone_names=["mPelvis"],
        vertex_bone_indices=np.array([[0, 1]], dtype=np.int32),
        vertex_bone_weights=np.array([[0.5, 0.5]], dtype=np.float32),
    )
    with pytest.raises(ValidationError, match="outside the bone_names array"):
        validate_weights_for_sl(bad)
