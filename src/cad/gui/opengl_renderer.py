"""Standalone STEP-surface and TET4 renderer built on PySide6 OpenGL."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QCloseEvent,
    QMouseEvent,
    QOpenGLContext,
    QSurfaceFormat,
    QWheelEvent,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from cad.meshing.mesh_data import MeshData

from .opengl_camera import OrbitCamera, ViewPreset
from .opengl_geometry import (
    MeshDisplayMode,
    PreparedRenderScene,
    SceneTransform,
    TetrahedralGeometry,
    TriangleGeometry,
)
from .opengl_resources import OpenGLMeshResources


class OpenGLTriangleWidget(QOpenGLWidget):
    """Show geometry triangles and TET4 topology in independent scene layers."""

    initialization_failed = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        requested_format = QSurfaceFormat()
        requested_format.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
        requested_format.setVersion(3, 3)
        requested_format.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        requested_format.setDepthBufferSize(24)
        requested_format.setSamples(0)
        self.setFormat(requested_format)

        self._geometry_source: tuple[np.ndarray, np.ndarray] | None = None
        self._mesh_source: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._geometry_data: TriangleGeometry | None = None
        self._mesh_data: TetrahedralGeometry | None = None
        self._prepared_scene: PreparedRenderScene | None = None
        self._scene_transform = SceneTransform.from_arrays()
        self._resources: OpenGLMeshResources | None = None
        self._initialized = False
        self._error_message: str | None = None
        self._error_emitted = False
        self._show_geometry = True
        self._show_mesh = True
        self._show_geometry_edges = False
        self._mesh_mode = MeshDisplayMode.SOLID
        self._camera = OrbitCamera()
        self._drag_button: Qt.MouseButton | None = None
        self._last_mouse_position = None
        self.setMinimumSize(320, 240)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    @property
    def error_message(self) -> str | None:
        return self._error_message

    @property
    def resources_initialized(self) -> bool:
        return self._resources is not None and self._resources.initialized

    @property
    def resources_released(self) -> bool:
        return self._resources is None or self._resources.released

    @property
    def mesh_geometry(self) -> TetrahedralGeometry | None:
        return self._mesh_data

    @property
    def geometry_visible(self) -> bool:
        return self._show_geometry

    @property
    def mesh_visible(self) -> bool:
        return self._show_mesh

    @property
    def geometry_edges_visible(self) -> bool:
        return self._show_geometry_edges

    @property
    def mesh_display_mode(self) -> MeshDisplayMode:
        return self._mesh_mode

    @property
    def camera(self) -> OrbitCamera:
        return self._camera

    def set_geometry(self, coordinates, triangles) -> None:
        """Accept the indexed surface arrays returned by ``gmsh_preview``."""
        source = (
            np.array(coordinates, dtype=np.float64, copy=True),
            np.array(triangles, copy=True),
        )
        geometry, mesh, transform = self._prepare_scene(source, self._mesh_source)
        self._prepared_scene = None
        self._geometry_source = source
        self._geometry_data = geometry
        self._mesh_data = mesh
        self._scene_transform = transform
        self._update_camera_bounds()
        self._upload_scene()
        self.update()

    def set_mesh(
        self,
        node_tags: MeshData | NDArray | None,
        node_coordinates: NDArray | None = None,
        tetrahedra: NDArray | None = None,
    ) -> None:
        """Set MeshData or its three arrays; clear the mesh by passing ``None``."""
        if isinstance(node_tags, MeshData):
            if node_coordinates is not None or tetrahedra is not None:
                raise ValueError("Pass either MeshData or separate mesh arrays, not both.")
            mesh = node_tags
            node_tags, node_coordinates, tetrahedra = (
                mesh.node_tags,
                mesh.node_coordinates,
                mesh.tetrahedra,
            )
        if node_tags is None and node_coordinates is None and tetrahedra is None:
            source = None
        elif node_tags is None or node_coordinates is None or tetrahedra is None:
            raise ValueError("Provide node tags, coordinates and TET4 connectivity together.")
        else:
            source = (
                np.array(node_tags, copy=True),
                np.array(node_coordinates, dtype=np.float64, copy=True),
                np.array(tetrahedra, copy=True),
            )
        geometry, mesh, transform = self._prepare_scene(self._geometry_source, source)
        self._prepared_scene = None
        self._mesh_source = source
        self._geometry_data = geometry
        self._mesh_data = mesh
        self._scene_transform = transform
        self._update_camera_bounds()
        self._upload_scene()
        self.update()

    def set_mesh_display_mode(self, mode: MeshDisplayMode | str) -> None:
        try:
            self._mesh_mode = MeshDisplayMode(mode)
        except ValueError as exc:
            choices = ", ".join(item.value for item in MeshDisplayMode)
            raise ValueError(f"Unsupported mesh display mode; choose {choices}.") from exc
        self.update()

    def set_geometry_edges_visible(self, visible: bool) -> None:
        self._show_geometry_edges = bool(visible)
        self.update()

    def set_visibility(self, geometry: bool, mesh: bool) -> None:
        self._show_geometry = bool(geometry)
        self._show_mesh = bool(mesh)
        self.update()

    def reset_view(self) -> None:
        self.reset_camera()

    def reset_camera(self) -> None:
        self._camera.reset_camera()
        self.update()

    def fit_model(self) -> None:
        self._camera.fit_model()
        self.update()

    def set_view_preset(self, preset: ViewPreset | str) -> None:
        self._camera.set_preset(preset)
        self.update()

    def clear_geometry(self) -> None:
        self._prepared_scene = None
        geometry, mesh, transform = self._prepare_scene(None, self._mesh_source)
        self._geometry_source = None
        self._geometry_data = geometry
        self._mesh_data = mesh
        self._scene_transform = transform
        self._update_camera_bounds()
        self._upload_scene()
        self.update()

    def clear_mesh(self) -> None:
        if self._prepared_scene is not None:
            self._prepared_scene = self._prepared_scene.without_mesh()
            self._geometry_data = self._prepared_scene.geometry
            self._mesh_data = None
            self._scene_transform = self._prepared_scene.transform
            self._camera.set_model_bounds(
                self._prepared_scene.camera_center,
                self._prepared_scene.camera_radius,
            )
            self._upload_scene(replace_geometry=False, replace_mesh=True)
            self.update()
            return
        self.set_mesh(None)

    def set_prepared_scene(self, scene: PreparedRenderScene) -> None:
        """Install worker-prepared CPU data; this method performs no topology work."""
        if QThread.currentThread() != self.thread():
            raise RuntimeError("Prepared scenes must be installed on the widget's GUI thread.")
        if not isinstance(scene, PreparedRenderScene):
            raise TypeError("scene must be a PreparedRenderScene.")
        geometry_changed = self._geometry_data is not scene.geometry
        mesh_changed = self._mesh_data is not scene.mesh
        self._prepared_scene = scene
        self._geometry_source = None
        self._mesh_source = None
        self._geometry_data = scene.geometry
        self._mesh_data = scene.mesh
        self._scene_transform = scene.transform
        self._camera.set_model_bounds(scene.camera_center, scene.camera_radius)
        self._upload_scene(
            replace_geometry=geometry_changed,
            replace_mesh=mesh_changed,
        )
        self.update()

    def clear(self) -> None:
        self._geometry_source = None
        self._mesh_source = None
        self._prepared_scene = None
        self._geometry_data = None
        self._mesh_data = None
        self._scene_transform = SceneTransform.from_arrays()
        self._update_camera_bounds()
        self._upload_scene()
        self.update()

    def initializeGL(self) -> None:
        context = self.context()
        if context is None or not context.isValid():
            self._set_error("OpenGL context could not be initialized by Qt/Windows.")
            return

        context.aboutToBeDestroyed.connect(
            self._release_resources, Qt.ConnectionType.DirectConnection
        )
        resources = OpenGLMeshResources()
        try:
            resources.initialize(context)
            self._resources = resources
            self._initialized = True
            resources.upload_scene(self._geometry_data, self._mesh_data)
        except (RuntimeError, ValueError) as exc:
            self._resources = resources
            self._set_error(f"OpenGL renderer initialization failed: {exc}")

    def resizeGL(self, width: int, height: int) -> None:
        context = self.context()
        if context is None or not context.isValid():
            return
        ratio = self.devicePixelRatioF()
        context.functions().glViewport(0, 0, round(width * ratio), round(height * ratio))

    def paintGL(self) -> None:
        context = self.context()
        if context is None or not context.isValid():
            self._report_missing_context()
            return

        functions = context.functions()
        functions.glEnable(0x0B71)  # GL_DEPTH_TEST
        functions.glDepthFunc(0x0203)  # GL_LEQUAL for coincident layer surfaces/edges
        functions.glClearColor(0.055, 0.071, 0.09, 1.0)
        functions.glClear(0x00004000 | 0x00000100)  # GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT
        if self._error_message is not None or self._resources is None:
            return
        try:
            self._resources.draw(
                self._projection_matrix(),
                show_geometry=self._show_geometry,
                show_geometry_edges=self._show_geometry_edges,
                show_mesh=self._show_mesh,
                mesh_mode=self._mesh_mode,
                axis_vertices=self._camera.axis_vertices(),
            )
        except (RuntimeError, ValueError) as exc:
            self._set_error(f"OpenGL render failed: {exc}")

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(250, self._report_missing_context)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._release_resources()
        super().closeEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            self._drag_button = event.button()
            self._last_mouse_position = event.position().toPoint()
            self.setCursor(
                Qt.CursorShape.ClosedHandCursor
                if self._drag_button == Qt.MouseButton.LeftButton
                else Qt.CursorShape.SizeAllCursor
            )
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_button is None or self._last_mouse_position is None:
            super().mouseMoveEvent(event)
            return
        position = event.position().toPoint()
        delta = position - self._last_mouse_position
        self._last_mouse_position = position
        if self._drag_button == Qt.MouseButton.LeftButton:
            self._camera.rotate_pixels(delta.x(), delta.y(), self.width(), self.height())
        else:
            self._camera.pan_pixels(delta.x(), delta.y(), self.height())
        self.update()
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == self._drag_button:
            self._drag_button = None
            self._last_mouse_position = None
            self.unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta:
            self._camera.zoom(delta)
            self.update()
            event.accept()
            return
        super().wheelEvent(event)

    def _prepare_scene(
        self,
        geometry_source: tuple[np.ndarray, np.ndarray] | None,
        mesh_source: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    ) -> tuple[TriangleGeometry | None, TetrahedralGeometry | None, SceneTransform]:
        coordinate_sets = []
        if geometry_source is not None:
            coordinate_sets.append(geometry_source[0])
        if mesh_source is not None:
            coordinate_sets.append(mesh_source[1])
        transform = SceneTransform.from_arrays(*coordinate_sets)
        geometry = (
            TriangleGeometry.from_arrays(*geometry_source, transform)
            if geometry_source is not None
            else None
        )
        mesh = (
            TetrahedralGeometry.from_arrays(*mesh_source, transform)
            if mesh_source is not None
            else None
        )
        return geometry, mesh, transform

    def _update_camera_bounds(self) -> None:
        coordinate_sets = []
        if self._geometry_source is not None and self._geometry_source[0].size:
            coordinate_sets.append(self._scene_transform.apply(self._geometry_source[0]))
        if self._mesh_source is not None and self._mesh_source[1].size:
            coordinate_sets.append(self._scene_transform.apply(self._mesh_source[1]))
        points = np.concatenate(coordinate_sets, axis=0) if coordinate_sets else np.empty((0, 3))
        self._camera.set_model_points(points)

    def _upload_scene(
        self, *, replace_geometry: bool = True, replace_mesh: bool = True
    ) -> None:
        if not self._initialized or self._resources is None:
            return
        if QThread.currentThread() != self.thread():
            raise RuntimeError("OpenGL buffers may only be updated on the widget's GUI thread.")
        try:
            self.makeCurrent()
            if QOpenGLContext.currentContext() is not self.context():
                raise RuntimeError("OpenGL context could not be made current for upload.")
            self._resources.upload_scene(
                self._geometry_data,
                self._mesh_data,
                replace_geometry=replace_geometry,
                replace_mesh=replace_mesh,
            )
        except (RuntimeError, ValueError) as exc:
            self._set_error(f"OpenGL scene upload failed: {exc}")
        finally:
            current = QOpenGLContext.currentContext()
            if current is self.context():
                self.doneCurrent()

    def _projection_matrix(self):
        projection = self._camera.projection_matrix(self.width(), self.height())
        return projection * self._camera.view_matrix()

    def _report_missing_context(self) -> None:
        if self.isVisible() and not self.isValid() and not self._initialized:
            self._set_error(
                "OpenGL context is unavailable. Check the Qt OpenGL runtime, Windows "
                "application-control policy, and graphics driver."
            )

    def _release_resources(self) -> None:
        resources = self._resources
        if resources is None or resources.released:
            return
        if QThread.currentThread() != self.thread():
            self._set_error("OpenGL resources cannot be released outside the widget's GUI thread.")
            return
        context = self.context()
        if context is None or not context.isValid():
            self._set_error("OpenGL context ended before renderer resources were released.")
            return
        self.makeCurrent()
        if QOpenGLContext.currentContext() is not context:
            self._set_error("OpenGL context could not be made current for resource cleanup.")
            return
        try:
            try:
                resources.release()
            except RuntimeError as exc:
                self._set_error(f"OpenGL resource cleanup failed: {exc}")
        finally:
            self.doneCurrent()
        if not resources.released:
            return
        self._resources = None
        self._initialized = False

    def _set_error(self, message: str) -> None:
        self._error_message = message
        if not self._error_emitted:
            self._error_emitted = True
            self.initialization_failed.emit(message)
        self.update()
