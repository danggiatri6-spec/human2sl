"""Tests for re-laying out MakeHuman UVs to the Second Life UV atlas and exporting 3 SL parts."""

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication

from human2sl.app.main_window import MainWindow, resolve_sl_ref_dir
from human2sl.core.export_engine import validate_collada_dae
from human2sl.core.uv_relayout import relayout_uvs_to_sl
from human2sl.io.llm_loader import load_llm


def _sl_meshes():
    ref = resolve_sl_ref_dir()
    return (
        load_llm(ref / "head" / "avatar_head.llm"),
        load_llm(ref / "upper" / "avatar_upper_body.llm"),
        load_llm(ref / "lower" / "avatar_lower_body.llm"),
    )


def test_relayout_assigns_sl_uvs_per_region() -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    split = window._prealigned_split
    assert split is not None
    sl_head, sl_upper, sl_lower = _sl_meshes()

    head_parts, head_rep = relayout_uvs_to_sl(split.head_mesh, {"head": sl_head})
    body_parts, body_rep = relayout_uvs_to_sl(split.body_mesh, {"upper": sl_upper, "lower": sl_lower})

    assert set(head_parts) == {"head"}
    assert set(body_parts) == {"upper", "lower"}
    for part in (*head_parts.values(), *body_parts.values()):
        part.validate()
        assert part.has_uvs and part.has_normals
        assert float(part.uvs.min()) >= 0.0 and float(part.uvs.max()) <= 1.0
    assert head_rep.mean_match_distance_m < 0.02
    assert body_rep.mean_match_distance_m < 0.05

    # Relaid-out UVs must stay inside the SL region's own UV bounding area.
    for name, sl in (("upper", sl_upper), ("lower", sl_lower)):
        lo, hi = sl.uvs.min(axis=0), sl.uvs.max(axis=0)
        uvs = body_parts[name].uvs
        assert np.all(uvs >= lo - 1e-4) and np.all(uvs <= hi + 1e-4)
    window.close()
    app.processEvents()


def test_builtin_export_produces_three_sl_parts(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    exported = window.export_sl_package(tmp_path)
    names = sorted(p.name for p in exported if p.suffix == ".dae")
    assert names == ["avatar_head.dae", "avatar_lower.dae", "avatar_upper.dae"]
    diagnostics_dir = tmp_path / "weight-diagnostics"
    assert {p.name for p in diagnostics_dir.glob("*.json")} == {
        "avatar_head-weights.json", "avatar_upper-weights.json", "avatar_lower-weights.json",
    }
    import json
    for report_path in diagnostics_dir.glob("*.json"):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["source_provenance"]["transfer_method"] == "exact_source_vertex_provenance_plus_bento_bind_space_fanout"
        assert report["source_provenance"]["mesh_vertices_without_source_weight"] == 0
    for dae in exported:
        validate_collada_dae(dae)
    window.close()
    app.processEvents()
