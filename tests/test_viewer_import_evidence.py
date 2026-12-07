"""Tests for the local Viewer import evidence collector."""

import xml.etree.ElementTree as ET

from human2sl.core.viewer_import_evidence import (
    COLLADA_NS,
    build_viewer_import_evidence,
)


def _write_fixture_logs(
    tmp_path, *, model_count=2, captured_models=None, fatal=False, imported_name="region.dae"
):
    dae = tmp_path / "region.dae"
    root = ET.Element(f"{{{COLLADA_NS}}}COLLADA")
    library = ET.SubElement(root, f"{{{COLLADA_NS}}}library_controllers")
    for index in range(model_count):
        ET.SubElement(library, f"{{{COLLADA_NS}}}controller", id=f"mesh_{index}")
    ET.ElementTree(root).write(dae, encoding="utf-8", xml_declaration=True)

    viewer = tmp_path / "SecondLife.log"
    viewer.write_text(
        "Collada Importer Version: 1.5\nDae version 1.4.1\n"
        + ("Skinning disabled due to unknown joints\n" if fatal else ""),
        encoding="utf-8",
    )
    importer = tmp_path / "region_importer.txt"
    captured_models = model_count if captured_models is None else captured_models
    models = "".join(
        f"Model name: mesh_{index}\nSkin Weights count: {10 + index}\n"
        for index in range(captured_models)
    )
    debug = ""
    for index in range(min(model_count, 5)):
        debug += (
            f"Model: mesh_{index} face 0 has 3 vertices and 3 indices\n"
            f"Positions for model: mesh_{index} face 0\n"
            "0,0,0 1,0,0 0,1,0\n"
            f"Indices for model: mesh_{index} face 0\n0 1 2\n"
            f"Weights for model: mesh_{index}\n"
            + "".join(
                f"Vertex: {vertex} Weights: 0:1.0\n"
                for vertex in range(10 + index)
            )
        )
    if model_count > 5:
        debug += "Too many models, stopping at 5.\n"
    importer.write_text(
        f"Importing: C:/SLTest/{imported_name}\n" + models + debug,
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
    assert report["checks"]["face_position_index_streams_consistent"] is True
    assert report["checks"]["skin_weight_map_entries_match_dump"] is True
    assert report["checks"]["imported_dae_name_matches_input"] is True
    assert report["viewer_import_verified"] is False
    assert report["server_upload_verified"] is False


def test_viewer_import_log_evidence_rejects_missing_model_capture(tmp_path):
    paths = _write_fixture_logs(tmp_path, captured_models=1)
    report = build_viewer_import_evidence(*paths)
    assert report["viewer_import_log_checks_passed"] is False
    assert report["checks"]["model_count_matches_dae"] is False


def test_viewer_import_log_evidence_rejects_fatal_rig_warnings(tmp_path):
    paths = _write_fixture_logs(tmp_path, fatal=True)
    report = build_viewer_import_evidence(*paths)
    assert report["viewer_import_log_checks_passed"] is False
    assert "Skinning disabled due to unknown joints" in report["fatal_markers"]


def test_viewer_import_log_evidence_rejects_wrong_dae_name(tmp_path):
    paths = _write_fixture_logs(tmp_path, imported_name="different.dae")
    report = build_viewer_import_evidence(*paths)
    assert report["viewer_import_log_checks_passed"] is False
    assert report["checks"]["imported_dae_name_matches_input"] is False


def test_viewer_debug_dump_five_model_cap_is_handled_for_many_components(tmp_path):
    paths = _write_fixture_logs(tmp_path, model_count=32)
    report = build_viewer_import_evidence(*paths)
    assert report["viewer_import_log_checks_passed"] is True
    assert report["dae_controller_count"] == 32
    assert report["expected_debug_sections"] == 5
    assert report["debug_position_sections"] == 5
    assert report["debug_weight_sections"] == 5
    assert report["debug_dump_truncated_at_five_models"] is True
    assert report["checks"]["skin_weight_map_entries_match_dump"] is True


def test_viewer_debug_dump_requires_all_five_sections_when_many_models(tmp_path):
    paths = _write_fixture_logs(tmp_path, model_count=32)
    importer = paths[2]
    text = importer.read_text(encoding="utf-8")
    text = text.replace("Positions for model: mesh_4 face 0\n", "")
    importer.write_text(text, encoding="utf-8")
    report = build_viewer_import_evidence(*paths)
    assert report["viewer_import_log_checks_passed"] is False
    assert report["checks"]["debug_geometry_dump_present"] is False


def test_viewer_debug_dump_rejects_face_index_count_not_triangular(tmp_path):
    paths = _write_fixture_logs(tmp_path)
    importer = paths[2]
    text = importer.read_text(encoding="utf-8").replace(
        "has 3 vertices and 3 indices", "has 3 vertices and 4 indices"
    )
    importer.write_text(text, encoding="utf-8")
    report = build_viewer_import_evidence(*paths)
    assert report["viewer_import_log_checks_passed"] is False
    assert report["checks"]["face_position_index_streams_consistent"] is False


def test_viewer_debug_dump_rejects_weight_entry_count_mismatch(tmp_path):
    paths = _write_fixture_logs(tmp_path)
    importer = paths[2]
    text = importer.read_text(encoding="utf-8")
    text = text.replace("Vertex: 9 Weights: 0:1.0\n", "")
    importer.write_text(text, encoding="utf-8")
    report = build_viewer_import_evidence(*paths)
    assert report["viewer_import_log_checks_passed"] is False
    assert report["checks"]["skin_weight_map_entries_match_dump"] is False
