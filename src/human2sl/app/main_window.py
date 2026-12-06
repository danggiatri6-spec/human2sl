"""Main desktop window for human2sl (UI layer separated from core engines)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QImage, QPixmap
from PySide6.QtWidgets import (
    QDockWidget,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from human2sl.core.mesh_engine import load_obj
from human2sl.core.models import MeshData, TextureData, UVMapData
from human2sl.core.texture_engine import create_checker_texture, load_texture
from human2sl.core.uv_engine import analyze_uv_stats, extract_uv_map, render_uv_layout_image
from human2sl.logging_config import Human2SLError
from human2sl.preview.gl_viewport import GLViewport

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """Standalone Windows desktop window hosting 3D viewport and UV/model inspector."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("human2sl - Offline MakeHuman to Second Life Converter")
        self.resize(1200, 780)

        self._mesh: Optional[MeshData] = None
        self._uv_map: Optional[UVMapData] = None
        self._texture: Optional[TextureData] = None

        self.viewport = GLViewport(self)
        self.setCentralWidget(self.viewport)

        self._build_uv_dock()
        self._build_actions_and_menus()
        self.statusBar().showMessage("Ready (Offline Mode - Zero External 3D Dependencies)")

    def _build_uv_dock(self) -> None:
        dock = QDockWidget("UV Layout & Model Info", self)
        dock.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.LeftDockWidgetArea)

        container = QWidget(dock)
        layout = QVBoxLayout(container)

        self.info_label = QLabel("No model loaded.", container)
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)

        self.uv_preview_label = QLabel("UV Preview", container)
        self.uv_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.uv_preview_label.setMinimumSize(320, 320)
        self.uv_preview_label.setStyleSheet("background-color: #181c24; color: #8a94a6;")
        layout.addWidget(self.uv_preview_label)
        layout.addStretch(1)

        dock.setWidget(container)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

    def _build_actions_and_menus(self) -> None:
        toolbar = QToolBar("Main Toolbar", self)
        self.addToolBar(toolbar)

        file_menu = self.menuBar().addMenu("&File")
        view_menu = self.menuBar().addMenu("&View")

        open_obj_act = QAction("Load OBJ...", self)
        open_obj_act.triggered.connect(self._on_open_obj)
        file_menu.addAction(open_obj_act)
        toolbar.addAction(open_obj_act)

        open_tex_act = QAction("Load Texture...", self)
        open_tex_act.triggered.connect(self._on_open_texture)
        file_menu.addAction(open_tex_act)
        toolbar.addAction(open_tex_act)

        toolbar.addSeparator()

        for label, preset in [("Front", "front"), ("Back", "back"), ("Side", "side"), ("Reset", "reset")]:
            act = QAction(label, self)
            act.triggered.connect(lambda _checked=False, p=preset: self.viewport.set_view_preset(p))
            view_menu.addAction(act)
            toolbar.addAction(act)

        wire_act = QAction("Wireframe", self)
        wire_act.setCheckable(True)
        wire_act.toggled.connect(self.viewport.set_wireframe)
        view_menu.addAction(wire_act)
        toolbar.addAction(wire_act)

        checker_act = QAction("UV Checker", self)
        checker_act.setCheckable(True)
        checker_act.toggled.connect(self._on_toggle_checker)
        view_menu.addAction(checker_act)
        toolbar.addAction(checker_act)

    def load_obj_file(self, path: str | Path) -> None:
        """Load an OBJ file into the core Mesh/UV engines and update 3D + UV previews."""
        mesh = load_obj(path)
        self._mesh = mesh
        self.viewport.set_mesh(mesh)

        if mesh.has_uvs:
            self._uv_map = extract_uv_map(mesh)
            stats = analyze_uv_stats(self._uv_map)
            uv_img = render_uv_layout_image(self._uv_map, size=320)
            qimg = QImage(
                uv_img.pixels.data,
                uv_img.width,
                uv_img.height,
                uv_img.width * 4,
                QImage.Format.Format_RGBA8888,
            ).copy()
            self.uv_preview_label.setPixmap(QPixmap.fromImage(qimg))
            self.info_label.setText(
                f"Model: {mesh.name}\n"
                f"Vertices: {mesh.vertex_count} | Faces: {mesh.face_count}\n"
                f"UVs: {stats.uv_count} | U: [{stats.u_range[0]:.2f}, {stats.u_range[1]:.2f}] "
                f"V: [{stats.v_range[0]:.2f}, {stats.v_range[1]:.2f}]"
            )
        else:
            self._uv_map = None
            self.uv_preview_label.setText("No UVs in mesh")
            self.info_label.setText(
                f"Model: {mesh.name}\nVertices: {mesh.vertex_count} | Faces: {mesh.face_count}\nUVs: None"
            )

        self.statusBar().showMessage(f"Loaded {Path(path).name}")

    def load_texture_file(self, path: str | Path) -> None:
        """Load an image texture and bind it to the 3D viewport."""
        tex = load_texture(path)
        self._texture = tex
        self.viewport.set_texture(tex)
        self.statusBar().showMessage(f"Loaded texture {Path(path).name} ({tex.width}x{tex.height})")

    def _on_open_obj(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open Wavefront OBJ", "", "Wavefront OBJ (*.obj);;All Files (*)"
        )
        if not file_path:
            return
        try:
            self.load_obj_file(file_path)
        except Human2SLError as exc:
            logger.exception("Failed to load OBJ")
            QMessageBox.critical(self, "Load Error", str(exc))

    def _on_open_texture(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open Texture", "", "Images (*.png *.jpg *.jpeg *.tga *.bmp);;All Files (*)"
        )
        if not file_path:
            return
        try:
            self.load_texture_file(file_path)
        except Human2SLError as exc:
            logger.exception("Failed to load texture")
            QMessageBox.critical(self, "Texture Error", str(exc))

    def _on_toggle_checker(self, enabled: bool) -> None:
        if enabled:
            self.viewport.set_texture(create_checker_texture(512, 32))
        else:
            self.viewport.set_texture(self._texture)
