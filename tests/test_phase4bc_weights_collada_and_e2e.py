"""Tests for Bento Weight Engine, Collada DAE Exporter, and MainWindow End-to-End Export."""

import os
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication

from human2sl.app.main_window import MainWindow
from human2sl.core.export_engine import COLLADA_NS, SLExportPackage, export_sl_collada, validate_collada_dae
from human2sl.core.skeleton_engine import load_sl_bento_skeleton
from human2sl.core.texture_engine import create_checker_texture
from human2sl.core.weight_engine import compute_bento_weights, validate_weights_for_sl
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
