"""Background Gmsh worker and main PySide6 application window."""

from __future__ import annotations

import numpy as np
import gmsh
from PySide6.QtCore import QObject, QThread, Signal, Slot, Qt
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QFileDialog, QLabel, QMainWindow, QMessageBox, QMenu,
    QSplitter, QToolBar, QToolButton, QVBoxLayout, QWidget,
)

from cad.geometry.step_importer import ImportedGeometry, StepImporter
from cad.meshing.mesh_data import MeshData
from cad.meshing.mesh_generator import MeshGenerationError, MeshGenerator
from cad.meshing.mesh_settings import MeshSettings
from cad.export import BdfExporter, CdbExporter, InpExporter, MshExporter
from .settings_panel import ResultPanel, SettingsPanel
from .viewer_3d import MeshViewer


class ModelWorker(QObject):
    geometry_ready = Signal(object, object, object)
    mesh_ready = Signal(object)
    status_changed = Signal(str)
    error_occurred = Signal(str)
    export_ready = Signal(object)
    shutdown_finished = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._importer: StepImporter | None = None
        self._geometry: ImportedGeometry | None = None

    @Slot(str)
    def load_step(self, path: str) -> None:
        self._close_model()
        self.status_changed.emit("Importing STEP geometry…")
        try:
            self._importer = StepImporter()
            self._geometry = self._importer.import_step(path)
            points = np.empty((0, 3), dtype=np.float64)
            triangles = np.empty((0, 3), dtype=np.int64)
            try:
                gmsh.model.setCurrent(self._geometry.model_name)
                extents = self._geometry.report.extents or (1.0, 1.0, 1.0)
                gmsh.option.setNumber("Mesh.MeshSizeMax", max(extents) / 35.0)
                gmsh.model.mesh.generate(2)
                points, triangles = self._surface_triangles()
            except Exception as exc:
                self.status_changed.emit(f"Geometry loaded; surface preview unavailable: {exc}")
            self.geometry_ready.emit(self._geometry, points, triangles)
            self.status_changed.emit(
                "Geometry imported and checked"
                if self._geometry.report.passes_basic_checks
                else "; ".join(self._geometry.report.errors)
            )
        except Exception as exc:
            self._close_model()
            self.error_occurred.emit(str(exc))

    @Slot(object)
    def generate_mesh(self, settings: MeshSettings) -> None:
        if self._importer is None or self._geometry is None:
            self.error_occurred.emit("Import a STEP part before generating a mesh.")
            return
        self.status_changed.emit("Generating 3D TET4 mesh…")
        try:
            mesh = MeshGenerator().generate(self._geometry, settings)
            self.mesh_ready.emit(mesh)
            self.status_changed.emit(
                f"Mesh ready: {mesh.node_count:,} nodes, {mesh.element_count:,} TET4 elements"
            )
        except MeshGenerationError as exc:
            self.error_occurred.emit(str(exc))
        except Exception as exc:
            self.error_occurred.emit(f"Unexpected meshing error: {exc}")

    @Slot(object, str, str)
    def export_mesh(self, mesh: MeshData, file_format: str, path: str) -> None:
        exporters = {
            "msh": MshExporter,
            "cdb": CdbExporter,
            "inp": InpExporter,
            "bdf": BdfExporter,
        }
        try:
            result = exporters[file_format].export(mesh, path)
            self.export_ready.emit(result)
            self.status_changed.emit(f"Exported {result.file_format}: {result.path}")
        except Exception as exc:
            self.error_occurred.emit(str(exc))

    @Slot()
    def clear_model(self) -> None:
        self._close_model()
        self.status_changed.emit("Model cleared")

    @Slot()
    def shutdown(self) -> None:
        self._close_model()
        self.shutdown_finished.emit()
        QThread.currentThread().quit()

    def _close_model(self) -> None:
        if self._importer is not None:
            self._importer.close()
        self._importer = None
        self._geometry = None

    @staticmethod
    def _surface_triangles() -> tuple[np.ndarray, np.ndarray]:
        node_tags, coordinates, _ = gmsh.model.mesh.getNodes()
        tags = np.asarray(node_tags, dtype=np.int64)
        points = np.asarray(coordinates, dtype=np.float64).reshape((-1, 3))
        order = np.argsort(tags)
        sorted_tags = tags[order]
        element_types, _, nodes_by_type = gmsh.model.mesh.getElements(2)
        triangle_parts: list[np.ndarray] = []
        for element_type, raw_nodes in zip(element_types, nodes_by_type):
            name, dim, _, count, _, _ = gmsh.model.mesh.getElementProperties(int(element_type))
            if dim != 2:
                continue
            connectivity = np.asarray(raw_nodes, dtype=np.int64).reshape((-1, count))
            indices = np.searchsorted(sorted_tags, connectivity)
            if count == 3:
                triangle_parts.append(indices)
            elif count == 4:
                triangle_parts.append(indices[:, (0, 1, 2)])
                triangle_parts.append(indices[:, (0, 2, 3)])
        triangles = (np.concatenate(triangle_parts, axis=0) if triangle_parts
                     else np.empty((0, 3), dtype=np.int64))
        return points[order], triangles


class MainWindow(QMainWindow):
    open_requested = Signal(str)
    mesh_requested = Signal(object)
    export_requested = Signal(object, str, str)
    clear_requested = Signal()
    shutdown_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("3D Mesh Generator")
        self.resize(1280, 820)
        self._geometry: ImportedGeometry | None = None
        self._mesh: MeshData | None = None

        self.viewer = MeshViewer()
        self.settings = SettingsPanel()
        self.results = ResultPanel()
        self._build_toolbar()
        self._build_layout()
        self._connect_worker()

        self.settings.generate_requested.connect(self._start_meshing)
        self.statusBar().showMessage("Ready")

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("CAD and mesh tools", self)
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        open_action = toolbar.addAction("Open CAD")
        open_action.triggered.connect(self._open_step)
        self.generate_action = toolbar.addAction("Generate Mesh")
        self.generate_action.setEnabled(False)
        self.generate_action.triggered.connect(lambda: self._start_meshing())
        self.export_button = QToolButton(self)
        self.export_button.setText("Export Mesh")
        self.export_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.export_button.setEnabled(False)
        export_menu = QMenu(self.export_button)
        for file_format, label in (
            ("msh", "Gmsh MSH (*.msh)"),
            ("cdb", "ANSYS MAPDL CDB (*.cdb)"),
            ("inp", "Abaqus INP (*.inp)"),
            ("bdf", "Nastran BDF (*.bdf)"),
        ):
            action = export_menu.addAction(label)
            action.triggered.connect(
                lambda checked=False, kind=file_format: self._request_export(kind)
            )
        self.export_button.setMenu(export_menu)
        toolbar.addWidget(self.export_button)
        reset_action = toolbar.addAction("Reset View")
        reset_action.triggered.connect(self.viewer.reset_view)
        clear_action = toolbar.addAction("Clear Model")
        clear_action.triggered.connect(self._clear_model)

    def _build_layout(self) -> None:
        side = QWidget()
        side_layout = QVBoxLayout(side)
        self.show_geometry_checkbox = QCheckBox("Show geometry")
        self.show_geometry_checkbox.setChecked(True)
        self.show_geometry_checkbox.setEnabled(False)
        self.show_mesh_checkbox = QCheckBox("Show mesh")
        self.show_mesh_checkbox.setChecked(True)
        self.show_mesh_checkbox.setEnabled(False)
        self.show_geometry_checkbox.toggled.connect(self._update_visibility)
        self.show_mesh_checkbox.toggled.connect(self._update_visibility)
        side_layout.addWidget(self.settings)
        side_layout.addWidget(self.show_geometry_checkbox)
        side_layout.addWidget(self.show_mesh_checkbox)
        side_layout.addWidget(self.results)
        side_layout.addStretch(1)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.viewer)
        splitter.addWidget(side)
        splitter.setSizes([900, 340])
        self.setCentralWidget(splitter)

    def _connect_worker(self) -> None:
        self._thread = QThread(self)
        self._worker = ModelWorker()
        self._worker.moveToThread(self._thread)
        self.open_requested.connect(self._worker.load_step, Qt.ConnectionType.QueuedConnection)
        self.mesh_requested.connect(self._worker.generate_mesh, Qt.ConnectionType.QueuedConnection)
        self.export_requested.connect(self._worker.export_mesh, Qt.ConnectionType.QueuedConnection)
        self.clear_requested.connect(self._worker.clear_model, Qt.ConnectionType.QueuedConnection)
        self.shutdown_requested.connect(self._worker.shutdown, Qt.ConnectionType.QueuedConnection)
        self._worker.geometry_ready.connect(self._on_geometry_ready)
        self._worker.mesh_ready.connect(self._on_mesh_ready)
        self._worker.export_ready.connect(self._on_export_ready)
        self._worker.status_changed.connect(self._on_status)
        self._worker.error_occurred.connect(self._on_error)
        self._thread.start()

    def _open_step(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open STEP part", "", "STEP files (*.step *.stp)"
        )
        if not path:
            return
        self._mesh = None
        self._geometry = None
        self.viewer.clear()
        self.settings.set_geometry_loaded(False)
        self.generate_action.setEnabled(False)
        self.export_button.setEnabled(False)
        self.results.set_status("Importing geometry…")
        self.open_requested.emit(path)

    def _start_meshing(self, settings: MeshSettings | None = None) -> None:
        try:
            if settings is None:
                settings = MeshSettings(
                    self.settings.size_box.value(),
                    self.settings.algorithm_box.currentData(),
                )
            self._mesh = None
            self.export_button.setEnabled(False)
            self.results.set_status("Generating TET4 mesh…")
            self.mesh_requested.emit(settings)
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid mesh settings", str(exc))

    def _on_geometry_ready(
        self, geometry: ImportedGeometry, points: np.ndarray, triangles: np.ndarray
    ) -> None:
        self._geometry = geometry
        self._mesh = None
        self.viewer.set_geometry(points, triangles)
        self.results.set_geometry(str(geometry.source_path), geometry.report)
        self.settings.set_geometry_loaded(geometry.report.passes_basic_checks)
        self.generate_action.setEnabled(geometry.report.passes_basic_checks)
        self.show_geometry_checkbox.setEnabled(True)
        self.show_geometry_checkbox.setChecked(True)
        self.show_mesh_checkbox.setEnabled(False)
        self.show_mesh_checkbox.setChecked(False)

    def _on_mesh_ready(self, mesh: MeshData) -> None:
        self._mesh = mesh
        self.viewer.set_mesh(mesh)
        self.results.set_mesh(mesh)
        self.export_button.setEnabled(True)
        self.show_mesh_checkbox.setEnabled(True)
        self.show_mesh_checkbox.setChecked(True)

    def _update_visibility(self) -> None:
        self.viewer.set_visibility(
            self.show_geometry_checkbox.isChecked(),
            self.show_mesh_checkbox.isChecked(),
        )

    def _request_export(self, file_format: str) -> None:
        if self._mesh is None:
            return
        formats = {
            "msh": ("Gmsh MSH (*.msh)", ".msh"),
            "cdb": ("ANSYS MAPDL CDB (*.cdb)", ".cdb"),
            "inp": ("Abaqus INP (*.inp)", ".inp"),
            "bdf": ("Nastran BDF (*.bdf)", ".bdf"),
        }
        file_filter, extension = formats[file_format]
        path, _ = QFileDialog.getSaveFileName(
            self, "Export mesh", f"mesh{extension}", file_filter
        )
        if not path:
            return
        if not path.casefold().endswith(extension):
            path += extension
        self.export_requested.emit(self._mesh, file_format, path)
        self.statusBar().showMessage(f"Exporting {extension}…")

    def _on_export_ready(self, result) -> None:
        message = f"Exported {result.file_format}: {result.path}"
        self.statusBar().showMessage(message)
        self.results.set_status(message)

    def _on_status(self, message: str) -> None:
        self.statusBar().showMessage(message)
        self.results.set_status(message)

    def _on_error(self, message: str) -> None:
        self.statusBar().showMessage("Operation failed")
        self.results.set_status(message)
        QMessageBox.critical(self, "CAD meshing error", message)

    def _clear_model(self) -> None:
        self.clear_requested.emit()
        self._geometry = None
        self._mesh = None
        self.viewer.clear()
        self.results.clear()
        self.settings.set_geometry_loaded(False)
        self.generate_action.setEnabled(False)
        self.export_button.setEnabled(False)
        self.show_geometry_checkbox.setChecked(False)
        self.show_geometry_checkbox.setEnabled(False)
        self.show_mesh_checkbox.setChecked(False)
        self.show_mesh_checkbox.setEnabled(False)

    def closeEvent(self, event) -> None:
        if self._thread.isRunning():
            self.shutdown_requested.emit()
            self._thread.wait()
        event.accept()


def main() -> int:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    return app.exec()


