"""Tests for the local Viewer import evidence collector."""

import xml.etree.ElementTree as ET

from human2sl.core.viewer_import_evidence import (
    COLLADA_NS,
    build_viewer_import_evidence,
)


def _write_fixture_logs(tmp_path, *, fatal=False, missing_model=False):
    dae = tmp_path / "region.dae"
    root = ET.Element(f"{{{COLLADA_NS}}}COLLADA")
    library = ET.SubElement(root, f"{{{COLLADA_NS}}}library_controllers")
    ET.SubElement(library, f"{{{COLLADA_NS}}}controller", id="head")
    ET.SubElement(library, f"{{{COLLADA_NS}}}controller", id="body")
    ET.ElementTree(root).write(dae, encoding="utf-8", xml_declaration=True)

    viewer = tmp_path / "SecondLife.log"
    viewer.write_text(
        "Collada Importer Version: 1.5\nDae version 1.4.1\n"
        + ("Skinning disabled due to unknown joints\n" if fatal else ""),
        encoding="utf-8",
    )
    importer = tmp_path / "region_importer.txt"
    models = "Model name: head\nSkin Weights count: 10\n"
    if not missing_model:
        models += "Model name: body\nSkin Weights count: 20\n"
    importer.write_text(
        "Importing: region.dae\n" + models
        + "Positions for model: head face 0\nWeights for model: head\n",
        encoding="utf-8",
    )
    return dae, viewer, importer


def test_viewer_import_log_evidence_passes_when_all_captures_match(tmp_path):
    paths = _write_fixture_logs(tmp_path)
    report = build_viewer_import_evidence(*paths, viewer_build="test-build")
    assert report["viewer_import_log_checks_passed"] is True
    assert report["dae_controller_count"] == 2
    assert report["viewer_model_count"] == 2
    assert report["checks"]["skin_weights_present_for_every_model"] is True
    assert report["viewer_import_verified"] is False
    assert report["server_upload_verified"] is False


def test_viewer_import_log_evidence_rejects_missing_model_capture(tmp_path):
    paths = _write_fixture_logs(tmp_path, missing_model=True)
    report = build_viewer_import_evidence(*paths)
    assert report["viewer_import_log_checks_passed"] is False
    assert report["checks"]["model_count_matches_dae"] is False


def test_viewer_import_log_evidence_rejects_fatal_rig_warnings(tmp_path):
    paths = _write_fixture_logs(tmp_path, fatal=True)
    report = build_viewer_import_evidence(*paths)
    assert report["viewer_import_log_checks_passed"] is False
    assert "Skinning disabled due to unknown joints" in report["fatal_markers"]
