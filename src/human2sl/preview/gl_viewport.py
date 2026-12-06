"""Real-time OpenGL 3D viewport widget for human2sl."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from OpenGL import GL
from OpenGL.GLU import gluLookAt, gluPerspective
from PySide6.QtCore import QPoint, Qt
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from human2sl.core.models import MeshData, TextureData
from human2sl.core.skeleton_engine import BentoSkeleton
from human2sl.core.split_engine import HeadBodySplitResult


class GLViewport(QOpenGLWidget):
    """Independent 3D viewport supporting orbit, pan, zoom, head/body modes, skeleton, and neck seam."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._mesh: Optional[MeshData] = None
        self._split: Optional[HeadBodySplitResult] = None
        self._skeleton: Optional[BentoSkeleton] = None
        self._show_skeleton: bool = True
        self._display_mode: str = "original"  # original | head | body | combined
        self._show_neck_seam: bool = False

        self._texture: Optional[TextureData] = None
        self._gl_tex_id: Optional[int] = None
        self._texture_dirty: bool = False

        self._wireframe: bool = False
        self._show_grid: bool = True
        self._z_up_mode: bool = False

        # Orbit camera state
        self._yaw: float = 25.0
        self._pitch: float = 15.0
        self._distance: float = 3.0
        self._target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self._last_pos: Optional[QPoint] = None

    def set_mesh(self, mesh: MeshData) -> None:
        """Load a MeshData object and frame the camera on its bounding box."""
        self._mesh = mesh
        self._split = None
        self._display_mode = "original"
        self._frame_mesh(mesh)
        self.update()

    def set_split_result(self, split: Optional[HeadBodySplitResult]) -> None:
        """Attach HeadBodySplitResult for head/body/combined/neck-seam preview."""
        self._split = split
        if split is not None:
            self._display_mode = "combined"
        self.update()

    def set_display_mode(self, mode: str) -> None:
        """Set display mode: 'original', 'head', 'body', or 'combined'."""
        if mode in ("original", "head", "body", "combined"):
            self._display_mode = mode
            self.update()

    def set_show_neck_seam(self, enabled: bool) -> None:
        self._show_neck_seam = enabled
        self.update()

    def set_skeleton(self, skeleton: Optional[BentoSkeleton]) -> None:
        """Attach a BentoSkeleton for 3D bone hierarchy rendering."""
        self._skeleton = skeleton
        self.update()

    def set_z_up_mode(self, enabled: bool) -> None:
        """Enable SL Z-up -> OpenGL Y-up display transform for mesh and skeleton."""
        self._z_up_mode = bool(enabled)
        if self._mesh is not None:
            self._frame_mesh(self._mesh)
        self.update()

    def set_show_skeleton(self, enabled: bool) -> None:
        self._show_skeleton = enabled
        self.update()

    def _frame_mesh(self, mesh: MeshData, zoom_factor: float = 1.6) -> None:
        bmin, bmax = mesh.bounding_box()
        if self._z_up_mode:
            bmin_gl = np.array([-bmax[1], bmin[2], bmin[0]], dtype=np.float32)
            bmax_gl = np.array([-bmin[1], bmax[2], bmax[0]], dtype=np.float32)
            bmin, bmax = bmin_gl, bmax_gl
        center = (bmin + bmax) * 0.5
        extent = float(np.linalg.norm(bmax - bmin))
        self._target = center.astype(np.float32)
        self._distance = max(extent * zoom_factor, 0.3)

    def set_texture(self, texture: Optional[TextureData]) -> None:
        """Bind a TextureData buffer to the 3D mesh."""
        self._texture = texture
        self._texture_dirty = True
        self.update()

    def set_wireframe(self, enabled: bool) -> None:
        self._wireframe = enabled
        self.update()

    def set_view_preset(self, preset: str) -> None:
        """Snap camera to 'front', 'back', 'side', 'face', or 'reset'."""
        presets = {
            "front": (0.0, 5.0),
            "back": (180.0, 5.0),
            "side": (90.0, 5.0),
            "reset": (25.0, 15.0),
        }
        if preset == "face":
            self._yaw, self._pitch = (10.0, 5.0)
            target_mesh = self._split.head_mesh if self._split is not None else self._mesh
            if target_mesh is not None:
                self._frame_mesh(target_mesh, zoom_factor=1.4)
            self.update()
        elif preset in presets:
            self._yaw, self._pitch = presets[preset]
            if preset == "reset" and self._mesh is not None:
                self._frame_mesh(self._mesh)
            self.update()

    # --- OpenGL lifecycle ---

    def initializeGL(self) -> None:
        GL.glClearColor(0.12, 0.14, 0.18, 1.0)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_LIGHTING)
        GL.glEnable(GL.GL_LIGHT0)
        GL.glEnable(GL.GL_COLOR_MATERIAL)
        GL.glColorMaterial(GL.GL_FRONT_AND_BACK, GL.GL_AMBIENT_AND_DIFFUSE)
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, [2.0, 4.0, 5.0, 1.0])
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_DIFFUSE, [0.95, 0.95, 0.95, 1.0])
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_AMBIENT, [0.35, 0.35, 0.38, 1.0])

    def resizeGL(self, w: int, h: int) -> None:
        GL.glViewport(0, 0, max(w, 1), max(h, 1))
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadIdentity()
        aspect = max(w, 1) / max(h, 1)
        gluPerspective(45.0, aspect, 0.05, 200.0)
        GL.glMatrixMode(GL.GL_MODELVIEW)

    def paintGL(self) -> None:
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glLoadIdentity()

        yaw_r = math.radians(self._yaw)
        pitch_r = math.radians(self._pitch)
        eye_x = self._target[0] + self._distance * math.cos(pitch_r) * math.sin(yaw_r)
        eye_y = self._target[1] + self._distance * math.sin(pitch_r)
        eye_z = self._target[2] + self._distance * math.cos(pitch_r) * math.cos(yaw_r)

        gluLookAt(
            eye_x,
            eye_y,
            eye_z,
            float(self._target[0]),
            float(self._target[1]),
            float(self._target[2]),
            0.0,
            1.0,
            0.0,
        )

        if self._show_grid:
            self._draw_grid()

        if self._texture_dirty:
            self._upload_texture()
            self._texture_dirty = False

        if self._z_up_mode:
            GL.glPushMatrix()
            sl_to_gl = np.array(
                [
                    [0.0, 0.0, 1.0, 0.0],
                    [-1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )
            GL.glMultMatrixf(sl_to_gl)

        if self._split is not None and self._display_mode != "original":
            if self._display_mode in ("body", "combined"):
                self._draw_mesh(self._split.body_mesh, color=(0.70, 0.80, 0.92))
            if self._display_mode in ("head", "combined"):
                self._draw_mesh(self._split.head_mesh, color=(0.95, 0.82, 0.68))
            if self._show_neck_seam:
                self._draw_neck_seam(self._split)
        elif self._mesh is not None and self._mesh.face_count > 0:
            self._draw_mesh(self._mesh, color=(0.88, 0.85, 0.82))

        if self._show_skeleton and self._skeleton is not None:
            if not self._z_up_mode:
                GL.glPushMatrix()
                sl_to_gl = np.array(
                    [
                        [0.0, 0.0, 1.0, 0.0],
                        [-1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                    dtype=np.float32,
                )
                GL.glMultMatrixf(sl_to_gl)
                self._draw_skeleton(self._skeleton)
                GL.glPopMatrix()
            else:
                self._draw_skeleton(self._skeleton)

        if self._z_up_mode:
            GL.glPopMatrix()

    def _upload_texture(self) -> None:
        if self._gl_tex_id is not None:
            GL.glDeleteTextures([self._gl_tex_id])
            self._gl_tex_id = None
        if self._texture is None:
            return

        tex_id = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, tex_id)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        flipped = np.flipud(self._texture.pixels)
        GL.glTexImage2D(
            GL.GL_TEXTURE_2D,
            0,
            GL.GL_RGBA,
            self._texture.width,
            self._texture.height,
            0,
            GL.GL_RGBA,
            GL.GL_UNSIGNED_BYTE,
            flipped,
        )
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        self._gl_tex_id = tex_id

    def _draw_grid(self) -> None:
        GL.glDisable(GL.GL_LIGHTING)
        GL.glColor3f(0.28, 0.31, 0.36)
        GL.glBegin(GL.GL_LINES)
        for i in range(-5, 6):
            val = i * 0.25
            GL.glVertex3f(val, 0.0, -1.25)
            GL.glVertex3f(val, 0.0, 1.25)
            GL.glVertex3f(-1.25, 0.0, val)
            GL.glVertex3f(1.25, 0.0, val)
        GL.glEnd()
        GL.glEnable(GL.GL_LIGHTING)

    def _draw_skeleton(self, skeleton: BentoSkeleton) -> None:
        GL.glDisable(GL.GL_LIGHTING)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glLineWidth(2.0)
        GL.glColor3f(1.0, 0.85, 0.20)
        GL.glBegin(GL.GL_LINES)
        for bone in skeleton.bones.values():
            if bone.parent is not None and bone.parent in skeleton.bones:
                p_pos = skeleton.bones[bone.parent].world_position
                c_pos = bone.world_position
                GL.glVertex3f(*p_pos)
                GL.glVertex3f(*c_pos)
        GL.glEnd()

        GL.glPointSize(5.0)
        GL.glColor3f(0.20, 0.95, 1.0)
        GL.glBegin(GL.GL_POINTS)
        for bone in skeleton.bones.values():
            GL.glVertex3f(*bone.world_position)
        GL.glEnd()
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_LIGHTING)

    def _draw_neck_seam(self, split: HeadBodySplitResult) -> None:
        pts = split.neck_boundary.positions
        if pts.shape[0] == 0:
            return
        GL.glDisable(GL.GL_LIGHTING)
        GL.glPointSize(6.0)
        GL.glColor3f(0.15, 0.95, 0.85)
        GL.glBegin(GL.GL_POINTS)
        for p in pts:
            GL.glVertex3fv(p)
        GL.glEnd()
        GL.glEnable(GL.GL_LIGHTING)

    def _draw_mesh(self, mesh: MeshData, color=(0.88, 0.85, 0.82)) -> None:
        use_tex = self._gl_tex_id is not None and mesh.has_uvs
        if use_tex:
            GL.glEnable(GL.GL_TEXTURE_2D)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._gl_tex_id)
            GL.glColor3f(1.0, 1.0, 1.0)
        else:
            GL.glDisable(GL.GL_TEXTURE_2D)
            GL.glColor3f(*color)

        GL.glPolygonMode(
            GL.GL_FRONT_AND_BACK, GL.GL_LINE if self._wireframe else GL.GL_FILL
        )

        pos = mesh.positions
        uvs = mesh.uvs
        norms = mesh.normals
        has_uvs = mesh.has_uvs and mesh.face_uv_indices is not None
        has_norms = mesh.has_normals and mesh.face_normal_indices is not None

        GL.glBegin(GL.GL_TRIANGLES)
        for f_idx in range(mesh.face_count):
            for c in range(3):
                vi = int(mesh.face_vertex_indices[f_idx, c])
                if has_norms:
                    ni = int(mesh.face_normal_indices[f_idx, c])
                    if ni >= 0:
                        GL.glNormal3fv(norms[ni])
                if has_uvs:
                    ti = int(mesh.face_uv_indices[f_idx, c])
                    if ti >= 0:
                        GL.glTexCoord2fv(uvs[ti])
                GL.glVertex3fv(pos[vi])
        GL.glEnd()

        GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
        if use_tex:
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            GL.glDisable(GL.GL_TEXTURE_2D)

    # --- Mouse interaction ---

    def mousePressEvent(self, event) -> None:
        self._last_pos = event.position().toPoint()

    def mouseMoveEvent(self, event) -> None:
        if self._last_pos is None:
            return
        cur = event.position().toPoint()
        dx = cur.x() - self._last_pos.x()
        dy = cur.y() - self._last_pos.y()
        self._last_pos = cur

        if event.buttons() & Qt.MouseButton.LeftButton:
            self._yaw = (self._yaw - dx * 0.5) % 360.0
            self._pitch = max(-85.0, min(85.0, self._pitch + dy * 0.5))
            self.update()
        elif event.buttons() & (Qt.MouseButton.RightButton | Qt.MouseButton.MiddleButton):
            scale = self._distance * 0.002
            self._target[0] -= dx * scale
            self._target[1] += dy * scale
            self.update()

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        factor = 0.9 if delta > 0 else 1.1
        self._distance = max(0.2, min(100.0, self._distance * factor))
        self.update()
