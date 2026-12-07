"""Application viewer adapter backed by the standalone PySide6 OpenGL widget."""

from __future__ import annotations

import numpy as np

from cad.meshing.mesh_data import MeshData

from .opengl_geometry import PreparedRenderScene
from .opengl_renderer import OpenGLTriangleWidget


class MeshViewer(OpenGLTriangleWidget):
    """Keep the application's viewer API while delegating all drawing to OpenGL."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._geometry_points = np.empty((0, 3), dtype=np.float64)
        self._geometry_faces = np.empty((0, 3), dtype=np.int64)
        self._mesh: MeshData | None = None

    @property
    def available(self) -> bool:
        return self.resources_initialized

    def set_geometry_source(self, points: np.ndarray, triangles: np.ndarray) -> None:
        """Retain worker-owned CPU preview arrays without preparing topology here."""
        self._geometry_points = points
        self._geometry_faces = triangles

    def set_mesh_source(self, mesh: MeshData) -> None:
        self._mesh = mesh

    def set_geometry(self, points: np.ndarray, triangles: np.ndarray) -> None:
        self._geometry_points = np.asarray(points, dtype=np.float64)
        self._geometry_faces = np.asarray(triangles, dtype=np.int64)
        super().set_geometry(self._geometry_points, self._geometry_faces)

    def set_mesh(self, mesh: MeshData | None) -> None:
        self._mesh = mesh
        super().set_mesh(mesh)

    def set_prepared_scene(self, scene: PreparedRenderScene) -> None:
        super().set_prepared_scene(scene)
        self._mesh = None

    def clear_mesh(self) -> None:
        self._mesh = None
        super().clear_mesh()

    def clear(self) -> None:
        self._geometry_points = np.empty((0, 3), dtype=np.float64)
        self._geometry_faces = np.empty((0, 3), dtype=np.int64)
        self._mesh = None
        super().clear()
