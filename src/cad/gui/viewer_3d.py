"""PyVista/VTK viewport embedded in a PySide6 widget."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

try:
    import pyvista as pv
    from pyvistaqt import QtInteractor
    _VIEWER_IMPORT_ERROR: Exception | None = None
except Exception as exc:
    pv = None
    QtInteractor = None
    _VIEWER_IMPORT_ERROR = exc

from cad.meshing.mesh_data import MeshData


class MeshViewer(QWidget):
    """Render imported surface triangles and first-order tetrahedra."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._geometry_points = np.empty((0, 3), dtype=np.float64)
        self._geometry_faces = np.empty((0, 3), dtype=np.int64)
        self._mesh: MeshData | None = None
        self._show_geometry = True
        self._show_mesh = True
        self._plotter = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        if QtInteractor is None:
            message = (
                "PyVista 3D display is unavailable in this environment.\n"
                f"{type(_VIEWER_IMPORT_ERROR).__name__}: {_VIEWER_IMPORT_ERROR}"
            )
            self._fallback = QLabel(message)
            self._fallback.setWordWrap(True)
            self._fallback.setStyleSheet("color: #aeb8c4; padding: 24px;")
            layout.addWidget(self._fallback)
        else:
            self._plotter = QtInteractor(self)
            self._plotter.set_background("#202833")
            layout.addWidget(self._plotter.interactor)

    @property
    def available(self) -> bool:
        return self._plotter is not None

    def set_geometry(self, points: np.ndarray, triangles: np.ndarray) -> None:
        self._geometry_points = np.asarray(points, dtype=np.float64).reshape((-1, 3))
        self._geometry_faces = np.asarray(triangles, dtype=np.int64).reshape((-1, 3))
        self._render()

    def set_mesh(self, mesh: MeshData | None) -> None:
        self._mesh = mesh
        self._render()

    def set_visibility(self, geometry: bool, mesh: bool) -> None:
        self._show_geometry = geometry
        self._show_mesh = mesh
        self._render()

    def reset_view(self) -> None:
        if self._plotter is not None:
            self._plotter.reset_camera()
            self._plotter.render()

    def clear(self) -> None:
        self._geometry_points = np.empty((0, 3), dtype=np.float64)
        self._geometry_faces = np.empty((0, 3), dtype=np.int64)
        self._mesh = None
        self._render()

    def _render(self) -> None:
        if self._plotter is None:
            return
        self._plotter.clear()
        if self._show_geometry and self._geometry_points.size and self._geometry_faces.size:
            faces = np.column_stack(
                (np.full(self._geometry_faces.shape[0], 3), self._geometry_faces)
            ).astype(np.int64, copy=False).ravel()
            surface = pv.PolyData(self._geometry_points, faces)
            self._plotter.add_mesh(surface, color="#aebdca", opacity=0.28, show_edges=False)
        if self._show_mesh and self._mesh is not None:
            mesh = self._mesh
            order = np.argsort(mesh.node_tags)
            sorted_tags = mesh.node_tags[order]
            indices = np.searchsorted(sorted_tags, mesh.tetrahedra)
            cells = np.column_stack(
                (np.full(mesh.element_count, 4, dtype=np.int64), indices)
            ).ravel()
            cell_types = np.full(mesh.element_count, pv.CellType.TETRA, dtype=np.uint8)
            grid = pv.UnstructuredGrid(cells, cell_types, mesh.node_coordinates[order])
            self._plotter.add_mesh(grid, color="#4aa3df", show_edges=True, opacity=0.88)
        if self._geometry_points.size or self._mesh is not None:
            self._plotter.reset_camera()
        self._plotter.render()
