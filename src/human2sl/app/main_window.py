"""Main desktop window for human2sl (UI layer separated from core engines)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDockWidget,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from human2sl.core.avatar_weight_pipeline import transfer_region_weights_from_makehuman
from human2sl.core.coordinate_engine import CoordinateSystem, apply_transform_to_mesh, normalize_avatar_orientation
from human2sl.core.export_engine import SLExportPackage, export_sl_collada, validate_collada_dae
from human2sl.core.mesh_engine import compute_vertex_normals, extract_group, load_obj
from human2sl.core.models import MeshData, TextureData, UVMapData
from human2sl.core.pose_normalization import normalize_full_body_to_sl, normalize_pose_to_sl
from human2sl.core.skeleton_engine import (
    BentoSkeleton, convert_skeleton_coordinate_system, load_makehuman_skeleton, load_sl_bento_skeleton,
)
from human2sl.core.skin_pipeline import run_full_avatar_skin_pipeline
from human2sl.core.split_engine import HeadBodySplitResult, split_head_and_body
from human2sl.core.texture_engine import create_checker_texture, load_texture
from human2sl.core.uv_analysis import (
    UVAnalysisReport,
    analyze_split_uvs,
    format_uv_analysis_report,
    render_head_body_uv_map,
)
from human2sl.core.uv_engine import analyze_uv_stats, extract_uv_map, render_uv_layout_image
from human2sl.core.uv_relayout import relayout_uvs_to_sl
from human2sl.core.weight_diagnostics import build_weight_diagnostic_report, write_weight_diagnostic_report
from human2sl.core.weight_engine import compute_bento_weights
from human2sl.core.weight_transfer import load_makehuman_weights
from human2sl.core.skeleton_mapping import map_makehuman_to_sl_skeleton
from human2sl.io.llm_loader import load_llm
from human2sl.io.makehuman_importer import import_makehuman_obj
from human2sl.logging_config import Human2SLError
from human2sl.preview.gl_viewport import GLViewport

logger = logging.getLogger(__name__)


def _resolve_asset_dir(subpath: str) -> Path:
    """Locate bundled reference assets in both dev and frozen PyInstaller builds."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        candidate = Path(sys._MEIPASS) / "assets" / "reference" / subpath
        if candidate.is_dir():
            return candidate
    return Path(__file__).resolve().parents[3] / "assets" / "reference" / subpath


def resolve_sl_ref_dir() -> Path:
    return _resolve_asset_dir("sl_avatar")


def resolve_mh_ref_dir() -> Path:
    return _resolve_asset_dir("makehuman")


class MainWindow(QMainWindow):
    """Standalone Windows desktop window hosting 3D viewport, UV inspector, and SL export."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("human2sl - Offline MakeHuman to Second Life Converter")
        self.resize(1240, 800)

        self._obj_path: Optional[Path] = None
        self._target_paths: Optional[List[Path]] = None
        self._tex_path: Optional[Path] = None
        self._mesh: Optional[MeshData] = None
        self._uv_map: Optional[UVMapData] = None
        self._split: Optional[HeadBodySplitResult] = None
        self._uv_report: Optional[UVAnalysisReport] = None
        self._texture: Optional[TextureData] = None
        self._sl_skeleton: Optional[BentoSkeleton] = None
        self._z_up_aligned: bool = False
        self._prealigned_split: Optional[HeadBodySplitResult] = None
        self._source_mesh_full: Optional[MeshData] = None
        self._source_transform = None
        fixture_root = Path(sys._MEIPASS) if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS") else Path(__file__).resolve().parents[3]
        fixture_dir = fixture_root / "tests" / "fixtures" / "makehuman"
        self._mhw_path: Optional[Path] = fixture_dir / "default_weights.mhw" if (fixture_dir / "default_weights.mhw").is_file() else None
        self._mhskel_path: Optional[Path] = fixture_dir / "default.mhskel" if (fixture_dir / "default.mhskel").is_file() else None

        self.viewport = GLViewport(self)
        self.setCentralWidget(self.viewport)

        self._build_uv_dock()
        self._build_actions_and_menus()
        self._load_default_sl_skeleton()
        self.load_builtin_makehuman_body("Female")
        self.statusBar().showMessage("Ready: Built-in MakeHuman body loaded. Import a MakeHuman skin to convert!")

    def _load_default_sl_skeleton(self) -> None:
        skel_xml = resolve_sl_ref_dir() / "avatar_skeleton.xml"
        if skel_xml.is_file():
            try:
                self._sl_skeleton = load_sl_bento_skeleton(skel_xml)
                self.viewport.set_skeleton(self._sl_skeleton)
            except Exception:
                logger.exception("Failed to load bundled SL Bento skeleton")

    def _build_uv_dock(self) -> None:
        dock = QDockWidget("UV Layout & Analysis", self)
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

        self.analysis_label = QLabel("", container)
        self.analysis_label.setWordWrap(True)
        self.analysis_label.setStyleSheet("font-family: Consolas, monospace; font-size: 11px;")
        layout.addWidget(self.analysis_label)
        layout.addStretch(1)

        dock.setWidget(container)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

    def _build_actions_and_menus(self) -> None:
        toolbar = QToolBar("Main Toolbar", self)
        self.addToolBar(toolbar)

        file_menu = self.menuBar().addMenu("&File")
        model_menu = self.menuBar().addMenu("&Model")
        view_menu = self.menuBar().addMenu("&View")

        open_tex_act = QAction("Import MakeHuman Skin...", self)
        open_tex_act.triggered.connect(self._on_open_texture)
        file_menu.addAction(open_tex_act)
        toolbar.addAction(open_tex_act)

        self.preset_combo = QComboBox(self)
        self.preset_combo.addItems(["Female", "Male"])
        self.preset_combo.currentTextChanged.connect(self.load_builtin_makehuman_body)
        toolbar.addWidget(self.preset_combo)

        export_act = QAction("Convert to SL Skin + Mesh Head...", self)
        export_act.triggered.connect(self._on_export_sl)
        file_menu.addAction(export_act)
        toolbar.addAction(export_act)

        open_obj_act = QAction("Load Custom OBJ...", self)
        open_obj_act.triggered.connect(self._on_open_obj)
        file_menu.addAction(open_obj_act)

        open_weights_act = QAction("Load MakeHuman Weights (.mhw)...", self)
        open_weights_act.triggered.connect(self._on_open_mhw)
        file_menu.addAction(open_weights_act)

        open_rig_act = QAction("Load MakeHuman Skeleton (.mhskel)...", self)
        open_rig_act.triggered.connect(self._on_open_mhskel)
        file_menu.addAction(open_rig_act)

        toolbar.addSeparator()

        split_act = QAction("Split Head/Body", self)
        split_act.triggered.connect(self.run_head_body_split)
        model_menu.addAction(split_act)
        toolbar.addAction(split_act)

        self.mode_combo = QComboBox(self)
        self.mode_combo.addItems(["Original", "Combined", "Head", "Body"])
        self.mode_combo.currentTextChanged.connect(
            lambda txt: self.viewport.set_display_mode(txt.lower())
        )
        toolbar.addWidget(self.mode_combo)

        seam_act = QAction("Neck Seam", self)
        seam_act.setCheckable(True)
        seam_act.toggled.connect(self.viewport.set_show_neck_seam)
        view_menu.addAction(seam_act)
        toolbar.addAction(seam_act)

        skel_act = QAction("Skeleton", self)
        skel_act.setCheckable(True)
        skel_act.setChecked(True)
        skel_act.toggled.connect(self.viewport.set_show_skeleton)
        view_menu.addAction(skel_act)
        toolbar.addAction(skel_act)

        toolbar.addSeparator()

        for label, preset in [
            ("Front", "front"),
            ("Back", "back"),
            ("Side", "side"),
            ("Face", "face"),
            ("Reset", "reset"),
        ]:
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

    def _set_uv_pixmap(self, tex: TextureData) -> None:
        qimg = QImage(
            tex.pixels.data,
            tex.width,
            tex.height,
            tex.width * 4,
            QImage.Format.Format_RGBA8888,
        ).copy()
        self.uv_preview_label.setPixmap(QPixmap.fromImage(qimg))

    def _align_makehuman_to_sl_tpose(self, raw_mesh: MeshData) -> tuple[MeshData, Optional[HeadBodySplitResult]]:
        """Convert MakeHuman Y-up A-pose mesh to SL Z-up T-pose matching BentoSkeleton."""
        orientation_source = self._source_mesh_full if self._source_mesh_full is not None else raw_mesh
        _, tf = normalize_avatar_orientation(
            orientation_source, CoordinateSystem.MAKEHUMAN_Y_UP, CoordinateSystem.SL_Z_UP
        )
        self._source_transform = tf
        split_hb = split_head_and_body(raw_mesh)
        mh_head = apply_transform_to_mesh(split_hb.head_mesh, tf)
        mh_body = apply_transform_to_mesh(split_hb.body_mesh, tf)

        sl_ref = resolve_sl_ref_dir()
        head_llm = sl_ref / "head" / "avatar_head.llm"
        upper_llm = sl_ref / "upper" / "avatar_upper_body.llm"
        lower_llm = sl_ref / "lower" / "avatar_lower_body.llm"
        if head_llm.is_file() and upper_llm.is_file() and lower_llm.is_file():
            head_sl = normalize_pose_to_sl(mh_head, load_llm(head_llm), "head").normalized_mesh
            body_sl = normalize_full_body_to_sl(mh_body, load_llm(upper_llm), load_llm(lower_llm))
        else:
            head_sl = mh_head
            body_sl = mh_body

        base_zup = apply_transform_to_mesh(raw_mesh, tf)
        new_pos = base_zup.positions.copy()
        if split_hb.head_mesh.source_vertex_indices is not None:
            new_pos[split_hb.head_mesh.source_vertex_indices] = head_sl.positions
        if split_hb.body_mesh.source_vertex_indices is not None:
            new_pos[split_hb.body_mesh.source_vertex_indices] = body_sl.positions

        aligned = MeshData(
            name=f"{raw_mesh.name}_sl_tpose",
            positions=new_pos,
            uvs=base_zup.uvs.copy(),
            normals=base_zup.normals.copy(),
            face_vertex_indices=base_zup.face_vertex_indices.copy(),
            face_uv_indices=base_zup.face_uv_indices.copy() if base_zup.face_uv_indices is not None else None,
            face_normal_indices=base_zup.face_normal_indices.copy() if base_zup.face_normal_indices is not None else None,
            group_names=list(base_zup.group_names),
        )
        aligned = compute_vertex_normals(aligned)
        aligned_split = HeadBodySplitResult(
            source_mesh=aligned,
            head_mesh=head_sl,
            body_mesh=body_sl,
            neck_y=split_hb.neck_y,
            neck_boundary=split_hb.neck_boundary,
        )
        return aligned, aligned_split

    def load_builtin_makehuman_body(self, preset: str = "Female") -> None:
        """Load the bundled MakeHuman base body + gender target aligned to SL Bento T-pose."""
        mh_dir = resolve_mh_ref_dir()
        base_obj = mh_dir / "base.obj"
        if not base_obj.is_file():
            return
        target_name = "african-male-young.target" if preset.lower() == "male" else "african-female-young.target"
        target_path = mh_dir / target_name
        targets = [target_path] if target_path.is_file() else None
        full_bundle = import_makehuman_obj(base_obj, target_paths=targets, body_group_only=False)
        bundle = import_makehuman_obj(base_obj, target_paths=targets, body_group_only=True)
        self._source_mesh_full = full_bundle.mesh
        self._obj_path = base_obj
        self._target_paths = targets
        aligned, aligned_split = self._align_makehuman_to_sl_tpose(bundle.mesh)
        self._apply_loaded_mesh(aligned, f"Built-in MakeHuman ({preset})", z_up_aligned=True, prealigned_split=aligned_split)

    def load_obj_file(self, path: str | Path) -> None:
        """Load an OBJ file into the core Mesh/UV engines and update 3D + UV previews."""
        self._obj_path = Path(path)
        self._target_paths = None
        raw_mesh = load_obj(path)
        self._source_mesh_full = raw_mesh
        self._source_transform = None
        # A custom OBJ invalidates the bundled fixture rig/weights until the user
        # explicitly loads matching files for this exact source vertex domain.
        self._mhw_path = None
        self._mhskel_path = None
        mesh = extract_group(raw_mesh, "body") if "body" in raw_mesh.group_names else raw_mesh
        self._apply_loaded_mesh(mesh, Path(path).name, z_up_aligned=False)

    def _apply_loaded_mesh(
        self,
        mesh: MeshData,
        label: str,
        z_up_aligned: bool = False,
        prealigned_split: Optional[HeadBodySplitResult] = None,
    ) -> None:
        self._mesh = mesh
        self._split = None
        self._prealigned_split = prealigned_split
        self._uv_report = None
        self._z_up_aligned = z_up_aligned
        self.analysis_label.setText("")
        self.mode_combo.setCurrentText("Original")
        self.viewport.set_z_up_mode(z_up_aligned)
        self.viewport.set_mesh(mesh)

        if mesh.has_uvs:
            self._uv_map = extract_uv_map(mesh)
            stats = analyze_uv_stats(self._uv_map)
            self._set_uv_pixmap(render_uv_layout_image(self._uv_map, size=320))
            self.info_label.setText(
                f"Model: {label}\n"
                f"Vertices: {mesh.vertex_count} | Faces: {mesh.face_count}\n"
                f"UVs: {stats.uv_count} | U: [{stats.u_range[0]:.2f}, {stats.u_range[1]:.2f}] "
                f"V: [{stats.v_range[0]:.2f}, {stats.v_range[1]:.2f}]"
            )
        else:
            self._uv_map = None
            self.uv_preview_label.setText("No UVs in mesh")
            self.info_label.setText(
                f"Model: {label}\nVertices: {mesh.vertex_count} | Faces: {mesh.face_count}\nUVs: None"
            )
        self.statusBar().showMessage(f"Loaded {label}")

    def run_head_body_split(self) -> None:
        """Split current mesh into Head/Body, run UV analysis, and update previews."""
        if self._mesh is None:
            return
        try:
            split = self._prealigned_split if self._prealigned_split is not None else split_head_and_body(self._mesh)
            self._split = split
            self.viewport.set_split_result(split)
            self.mode_combo.setCurrentText("Combined")

            if split.head_mesh.has_uvs and split.body_mesh.has_uvs:
                report = analyze_split_uvs(split)
                self._uv_report = report
                self._set_uv_pixmap(render_head_body_uv_map(split, size=320))
                self.analysis_label.setText(format_uv_analysis_report(report))

            self.statusBar().showMessage(
                f"Split complete: Head={split.head_mesh.face_count} faces, "
                f"Body={split.body_mesh.face_count} faces, "
                f"Neck Seam={split.neck_boundary.boundary_vertex_count} verts"
            )
        except Human2SLError as exc:
            logger.exception("Head/Body split failed")
            QMessageBox.critical(self, "Split Error", str(exc))

    def load_texture_file(self, path: str | Path) -> None:
        """Load an image texture and bind it to the 3D viewport."""
        self._tex_path = Path(path)
        tex = load_texture(path)
        self._texture = tex
        self.viewport.set_texture(tex)
        self.statusBar().showMessage(f"Loaded texture {Path(path).name} ({tex.width}x{tex.height})")

    def export_sl_package(self, output_dir: str | Path) -> List[Path]:
        """Export rigged Collada .dae meshes and (if texture loaded) 6 SL skin PNGs."""
        if self._mesh is None:
            raise Human2SLError("Load a MakeHuman/OBJ model before exporting.")

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        exported: List[Path] = []
        sl_ref = resolve_sl_ref_dir()

        if self._split is None:
            self._split = (
                self._prealigned_split
                if self._prealigned_split is not None
                else split_head_and_body(self._mesh)
            )

        if self._z_up_aligned:
            head_sl = self._split.head_mesh
            body_sl = self._split.body_mesh
        else:
            orientation_source = self._source_mesh_full if self._source_mesh_full is not None else self._mesh
            _, tf = normalize_avatar_orientation(
                orientation_source, CoordinateSystem.MAKEHUMAN_Y_UP, CoordinateSystem.SL_Z_UP
            )
            self._source_transform = tf
            head_sl = apply_transform_to_mesh(self._split.head_mesh, tf)
            body_sl = apply_transform_to_mesh(self._split.body_mesh, tf)

        head_tex = self._texture
        body_tex = self._texture
        region_tex: dict = {}
        if self._obj_path is not None and self._tex_path is not None and (sl_ref / "head" / "avatar_head.llm").is_file():
            skin_set = run_full_avatar_skin_pipeline(
                self._obj_path, self._tex_path, sl_ref_dir=sl_ref, target_paths=self._target_paths
            )
            manifest = skin_set.save_project(out / "skins")
            exported.append(manifest)
            head_tex = skin_set.regions["head"].texture_1024_final
            body_tex = skin_set.regions["upper"].texture_1024_final
            region_tex = {
                name: skin_set.regions[name].texture_1024_final for name in ("head", "upper", "lower")
            }

        sl_layout_ready = (
            self._z_up_aligned
            and (sl_ref / "head" / "avatar_head.llm").is_file()
            and (sl_ref / "upper" / "avatar_upper_body.llm").is_file()
            and (sl_ref / "lower" / "avatar_lower_body.llm").is_file()
        )
        if sl_layout_ready:
            # Re-lay out MakeHuman UVs to the SL head / upper / lower UV atlases so the
            # exported meshes sample the SL-layout skin textures directly.
            head_regions, _ = relayout_uvs_to_sl(head_sl, {"head": load_llm(sl_ref / "head" / "avatar_head.llm")})
            body_regions, _ = relayout_uvs_to_sl(
                body_sl,
                {
                    "upper": load_llm(sl_ref / "upper" / "avatar_upper_body.llm"),
                    "lower": load_llm(sl_ref / "lower" / "avatar_lower_body.llm"),
                },
            )
            all_regions = {**head_regions, **body_regions}
            parts = [
                (f"avatar_{name}", all_regions[name], region_tex.get(name, self._texture))
                for name in ("head", "upper", "lower")
                if name in all_regions
            ]
        else:
            parts = [
                ("avatar_head", head_sl, head_tex),
                ("avatar_body", body_sl, body_tex),
            ]

        real_weight_mapping = None
        source_weights = None
        if bool(self._mhw_path) != bool(self._mhskel_path):
            raise Human2SLError("请同时加载匹配的 MakeHuman .mhw 权重文件和 .mhskel 骨架文件。")
        if self._mhw_path and self._mhskel_path:
            if self._source_mesh_full is None:
                raise Human2SLError("缺少完整源 OBJ 顶点域，无法安全匹配 MakeHuman 权重。")
            if self._source_transform is None:
                raise Human2SLError("缺少 MakeHuman 到 SL 的坐标变换，无法转换源骨架。")
            if self._sl_skeleton is None:
                raise Human2SLError("Second Life Bento skeleton is unavailable; cannot map MakeHuman weights.")
            source_weights = load_makehuman_weights(
                self._mhw_path, vertex_count=self._source_mesh_full.vertex_count
            )
            source_rig = load_makehuman_skeleton(self._mhskel_path, self._source_mesh_full)
            source_rig_sl = convert_skeleton_coordinate_system(source_rig, self._source_transform)
            real_weight_mapping = map_makehuman_to_sl_skeleton(source_rig_sl, self._sl_skeleton)

        for part_name, part_mesh, part_tex in parts:
            if self._sl_skeleton is None:
                weights = None
            elif source_weights is not None and real_weight_mapping is not None:
                transfer = transfer_region_weights_from_makehuman(
                    source_weights, part_mesh, real_weight_mapping, self._sl_skeleton,
                    strict_fanout=False,
                )
                weights = transfer.weights
                diagnostic = build_weight_diagnostic_report(transfer.resolution, part_mesh)
                diagnostic["source_provenance"] = {
                    "source_vertex_count": transfer.source_vertex_count,
                    "mapped_mesh_vertices": transfer.mapped_mesh_vertices,
                    "unmapped_mesh_vertices": transfer.unmapped_mesh_vertices,
                    "source_weighted_mesh_vertices": transfer.source_weighted_mesh_vertices,
                    "mesh_vertices_without_source_weight": transfer.mesh_vertices_without_source_weight,
                    "source_weight_file": self._mhw_path.name if self._mhw_path else None,
                    "source_skeleton_file": self._mhskel_path.name if self._mhskel_path else None,
                    "transfer_method": "exact_source_vertex_provenance_plus_bento_bind_space_fanout",
                }
                diagnostics_dir = out / "weight-diagnostics"
                json_path = diagnostics_dir / f"{part_name}-weights.json"
                markdown_path = diagnostics_dir / f"{part_name}-weights.md"
                write_weight_diagnostic_report(diagnostic, json_path, markdown_path)
            else:
                weights = compute_bento_weights(part_mesh, self._sl_skeleton, mapped_only=False)
            pkg = SLExportPackage(
                mesh=part_mesh,
                diffuse_texture=part_tex,
                skeleton=self._sl_skeleton,
                weights=weights,
                output_dir=out,
                asset_name=part_name,
            )
            dae = export_sl_collada(pkg)
            validate_collada_dae(dae)
            exported.append(dae)

        mode = "authentic MakeHuman MHW" if source_weights is not None else "approximate fallback weights"
        self.statusBar().showMessage(f"Exported {len(exported)} SL assets to {out} ({mode})")
        return exported

    def _on_export_sl(self) -> None:
        if self._mesh is None:
            QMessageBox.warning(self, "No Model", "Please load a MakeHuman OBJ model first.")
            return
        out_dir = QFileDialog.getExistingDirectory(self, "Select Second Life Export Directory")
        if not out_dir:
            return

        has_mhw = bool(self._mhw_path)
        has_mhskel = bool(self._mhskel_path)
        if has_mhw != has_mhskel:
            QMessageBox.warning(
                self,
                "Incomplete MakeHuman Rig",
                "Authentic MakeHuman weights require both a matching .mhw and .mhskel file. "
                "Load the missing file before exporting.",
            )
            return
        if not has_mhw:
            choice = QMessageBox.question(
                self,
                "Approximate Weights",
                "No MakeHuman .mhw/.mhskel pair is loaded. The export will use approximate "
                "distance-based weights, which may deform poorly in Second Life. "
                "For best results, load the matching source files.\n\nContinue with approximate weights?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if choice != QMessageBox.StandardButton.Yes:
                return
        try:
            files = self.export_sl_package(out_dir)
            QMessageBox.information(
                self,
                "Export Complete",
                "Exported Second Life assets:\n" + "\n".join(str(p) for p in files),
            )
        except Human2SLError as exc:
            logger.exception("SL Export failed")
            QMessageBox.critical(self, "Export Error", str(exc))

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

    def _on_open_mhw(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open MakeHuman Weight File", "", "MakeHuman Weights (*.mhw *.jsonw);;All Files (*)"
        )
        if file_path:
            self._mhw_path = Path(file_path)
            self.statusBar().showMessage(f"Loaded MakeHuman weights: {self._mhw_path.name}")

    def _on_open_mhskel(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open MakeHuman Skeleton", "", "MakeHuman Skeleton (*.mhskel);;All Files (*)"
        )
        if file_path:
            self._mhskel_path = Path(file_path)
            self.statusBar().showMessage(f"Loaded MakeHuman skeleton: {self._mhskel_path.name}")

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
