"""Smoke test for standalone Qt desktop application, 3D + UV loading, and Head/Body split."""

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from human2sl.app.main_window import MainWindow

FIXTURE_OBJ = Path(__file__).parent / "fixtures" / "sample_head.obj"


def test_main_window_loads_obj_splits_and_analyzes_uv_offscreen() -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.load_obj_file(FIXTURE_OBJ)

    assert window._mesh is not None
    assert window._mesh.vertex_count == 13
    assert window._uv_map is not None
    assert window._uv_map.uv_count == 16
    assert "Vertices: 13" in window.info_label.text()

    window.run_head_body_split()
    assert window._split is not None
    assert window._uv_report is not None
    assert "[Head]" in window.analysis_label.text()

    window.close()
    app.processEvents()


def test_export_requires_confirmation_before_approximate_weights(tmp_path, monkeypatch) -> None:
    from PySide6.QtWidgets import QMessageBox

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.load_obj_file(FIXTURE_OBJ)
    monkeypatch.setattr(
        "human2sl.app.main_window.QFileDialog.getExistingDirectory",
        lambda *args, **kwargs: str(tmp_path),
    )
    monkeypatch.setattr(
        "human2sl.app.main_window.QMessageBox.question",
        lambda *args, **kwargs: QMessageBox.StandardButton.No,
    )
    called = []
    monkeypatch.setattr(window, "export_sl_package", lambda path: called.append(path) or [])

    window._on_export_sl()

    assert called == []
    window.close()
    app.processEvents()


def test_export_can_continue_after_explicit_approximate_weight_consent(tmp_path, monkeypatch) -> None:
    from PySide6.QtWidgets import QMessageBox

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.load_obj_file(FIXTURE_OBJ)
    monkeypatch.setattr(
        "human2sl.app.main_window.QFileDialog.getExistingDirectory",
        lambda *args, **kwargs: str(tmp_path),
    )
    monkeypatch.setattr(
        "human2sl.app.main_window.QMessageBox.question",
        lambda *args, **kwargs: QMessageBox.StandardButton.Yes,
    )
    monkeypatch.setattr(
        "human2sl.app.main_window.QMessageBox.information",
        lambda *args, **kwargs: QMessageBox.StandardButton.Ok,
    )
    called = []
    monkeypatch.setattr(window, "export_sl_package", lambda path: called.append(path) or [])

    window._on_export_sl()

    assert called == [str(tmp_path)]
    window.close()
    app.processEvents()
