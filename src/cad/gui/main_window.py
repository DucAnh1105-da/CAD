"""Background Gmsh worker and main PySide6 application window."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QMainWindow,
    QMenu,
    QMessageBox,
    QSplitter,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from cad.export import (
    BdfExporter,
    CdbExporter,
    InpExporter,
    MeshExportError,
    MshExporter,
)
from cad.geometry.step_importer import (
    GeometryImportError,
    ImportedGeometry,
    StepImporter,
)
from cad.meshing.mesh_data import MeshData
from cad.meshing.mesh_generator import MeshGenerationError, MeshGenerator
from cad.meshing.mesh_settings import MeshSettings

from .gmsh_preview import SurfacePreviewError, generate_surface_preview
from .opengl_camera import ViewPreset
from .opengl_geometry import MeshDisplayMode, PreparedRenderScene
from .settings_panel import ResultPanel, SettingsPanel
from .viewer_3d import MeshViewer


class ModelWorker(QObject):
    geometry_ready = Signal(object, object, object)
    mesh_ready = Signal(object, object)
    render_scene_ready = Signal(int, object)
    status_changed = Signal(str)
    error_occurred = Signal(str)
    export_ready = Signal(object)
    shutdown_finished = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._importer: StepImporter | None = None
        self._geometry: ImportedGeometry | None = None
        self._preview_points = np.empty((0, 3), dtype=np.float64)
        self._preview_triangles = np.empty((0, 3), dtype=np.int64)
        self._scene_generation = 0

    @Slot(str)
    def load_step(self, path: str) -> None:
        self._scene_generation += 1
        self._close_model()
        self.status_changed.emit("Importing STEP geometry…")
        import_succeeded = False
        try:
            self._importer = StepImporter()
            self._geometry = self._importer.import_step(path)
            points = np.empty((0, 3), dtype=np.float64)
            triangles = np.empty((0, 3), dtype=np.int64)
            try:
                points, triangles = generate_surface_preview(self._geometry)
            except SurfacePreviewError as exc:
                self.status_changed.emit(f"Geometry loaded; surface preview unavailable: {exc}")
            self._preview_points = np.array(points, dtype=np.float64, copy=True)
            self._preview_triangles = np.array(triangles, dtype=np.int64, copy=True)
            scene = PreparedRenderScene.from_arrays(
                self._preview_points, self._preview_triangles
            )
            self.render_scene_ready.emit(self._scene_generation, scene)
            self.geometry_ready.emit(self._geometry, points, triangles)
            self.status_changed.emit(
                "Geometry imported and checked"
                if self._geometry.report.passes_basic_checks
                else "; ".join(self._geometry.report.errors)
            )
            import_succeeded = True
        except (GeometryImportError, RuntimeError, ValueError) as exc:
            self.error_occurred.emit(str(exc))
        finally:
            # Also release Gmsh state if an unexpected exception escapes this worker slot.
            if not import_succeeded:
                self._close_model()

    @Slot(object)
    def generate_mesh(self, settings: MeshSettings) -> None:
        if self._importer is None or self._geometry is None:
            self.error_occurred.emit("Import a STEP part before generating a mesh.")
            return
        self.status_changed.emit("Generating 3D TET4 mesh…")
        try:
            mesh, report = MeshGenerator().generate_with_report(self._geometry, settings)
            scene = PreparedRenderScene.from_arrays(
                self._preview_points,
                self._preview_triangles,
                mesh.node_tags,
                mesh.node_coordinates,
                mesh.tetrahedra,
            )
            self.render_scene_ready.emit(self._scene_generation, scene)
            self.mesh_ready.emit(mesh, report)
            self.status_changed.emit(
                f"Mesh ready: {mesh.node_count:,} nodes, {mesh.element_count:,} TET4 elements"
            )
        except (MeshGenerationError, ValueError) as exc:
            self.error_occurred.emit(str(exc))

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
        except (KeyError, MeshExportError, OSError, ValueError) as exc:
            self.error_occurred.emit(str(exc))

    @Slot()
    def clear_model(self) -> None:
        self._scene_generation += 1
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
        self._preview_points = np.empty((0, 3), dtype=np.float64)
        self._preview_triangles = np.empty((0, 3), dtype=np.int64)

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
        self._scene_generation = 0
        self._awaiting_geometry = False
        self._pending_render_scene: PreparedRenderScene | None = None
        self._pending_render_generation: int | None = None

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
        fit_action = toolbar.addAction("Fit Model")
        fit_action.triggered.connect(self.viewer.fit_model)
        toolbar.addWidget(QComboBox())
        self.mesh_mode_combo = toolbar.widgetForAction(toolbar.actions()[-1])
        self.mesh_mode_combo.setToolTip("Mesh display mode")
        self.mesh_mode_combo.addItems([mode.value for mode in MeshDisplayMode])
        self.mesh_mode_combo.currentTextChanged.connect(self.viewer.set_mesh_display_mode)
        toolbar.addWidget(QComboBox())
        self.view_preset_combo = toolbar.widgetForAction(toolbar.actions()[-1])
        self.view_preset_combo.setToolTip("Camera view")
        self.view_preset_combo.addItems([preset.value for preset in ViewPreset])
        self.view_preset_combo.currentTextChanged.connect(self.viewer.set_view_preset)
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
        self.show_geometry_edges_checkbox = QCheckBox("Show geometry edges")
        self.show_geometry_edges_checkbox.setEnabled(False)
        self.show_geometry_edges_checkbox.toggled.connect(
            self.viewer.set_geometry_edges_visible
        )
        side_layout.addWidget(self.settings)
        side_layout.addWidget(self.show_geometry_checkbox)
        side_layout.addWidget(self.show_mesh_checkbox)
        side_layout.addWidget(self.show_geometry_edges_checkbox)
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
        self.open_requested.connect(
            self._record_open_request, Qt.ConnectionType.DirectConnection
        )
        self.open_requested.connect(self._worker.load_step, Qt.ConnectionType.QueuedConnection)
        self.mesh_requested.connect(self._worker.generate_mesh, Qt.ConnectionType.QueuedConnection)
        self.export_requested.connect(self._worker.export_mesh, Qt.ConnectionType.QueuedConnection)
        self.clear_requested.connect(self._worker.clear_model, Qt.ConnectionType.QueuedConnection)
        self.shutdown_requested.connect(self._worker.shutdown, Qt.ConnectionType.QueuedConnection)
        self._worker.geometry_ready.connect(self._on_geometry_ready)
        self._worker.mesh_ready.connect(self._on_mesh_ready)
        self._worker.render_scene_ready.connect(self._on_render_scene_ready)
        self._worker.export_ready.connect(self._on_export_ready)
        self._worker.status_changed.connect(self._on_status)
        self._worker.error_occurred.connect(self._on_error)
        self.viewer.initialization_failed.connect(self._on_viewer_error)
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
        self.show_geometry_edges_checkbox.setChecked(False)
        self.show_geometry_edges_checkbox.setEnabled(False)
        self.settings.set_geometry_loaded(False)
        self.generate_action.setEnabled(False)
        self.export_button.setEnabled(False)
        self.results.set_status("Importing geometry…")
        self.open_requested.emit(path)

    def _record_open_request(self, _path: str) -> None:
        self._scene_generation += 1
        self._awaiting_geometry = True
        self._pending_render_scene = None
        self._pending_render_generation = None

    def _start_meshing(self, settings: MeshSettings | None = None) -> None:
        try:
            if settings is None:
                settings = MeshSettings(
                    self.settings.size_box.value(),
                    self.settings.algorithm_box.currentData(),
                )
            self._mesh = None
            self.viewer.clear_mesh()
            self.export_button.setEnabled(False)
            self.results.set_status("Generating TET4 mesh…")
            self.mesh_requested.emit(settings)
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid mesh settings", str(exc))

    def _on_geometry_ready(
        self, geometry: ImportedGeometry, points: np.ndarray, triangles: np.ndarray
    ) -> None:
        if self._awaiting_geometry:
            if self._pending_render_generation != self._scene_generation:
                return
            self._awaiting_geometry = False
            if self._pending_render_scene is not None:
                self.viewer.set_prepared_scene(self._pending_render_scene)
            self._pending_render_scene = None
            self._pending_render_generation = None
        self._geometry = geometry
        self._mesh = None
        self.viewer.set_geometry_source(points, triangles)
        self.results.set_geometry(str(geometry.source_path), geometry.report)
        self.settings.set_geometry_loaded(geometry.report.passes_basic_checks)
        self.generate_action.setEnabled(geometry.report.passes_basic_checks)
        self.show_geometry_checkbox.setEnabled(True)
        self.show_geometry_checkbox.setChecked(True)
        self.show_geometry_edges_checkbox.setEnabled(True)
        self.show_mesh_checkbox.setEnabled(False)
        self.show_mesh_checkbox.setChecked(False)

    def _on_mesh_ready(self, mesh: MeshData, report) -> None:
        if self._awaiting_geometry:
            return
        self._mesh = mesh
        self.viewer.set_mesh_source(mesh)
        self.results.set_mesh(mesh, report)
        self.export_button.setEnabled(True)
        self.show_mesh_checkbox.setEnabled(True)
        self.show_mesh_checkbox.setChecked(True)

    @Slot(object)
    def _on_render_scene_ready(self, generation: int, scene: PreparedRenderScene) -> None:
        if generation != self._scene_generation:
            return
        if self._awaiting_geometry:
            self._pending_render_scene = scene
            self._pending_render_generation = generation
            return
        self.viewer.set_prepared_scene(scene)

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

    def _on_viewer_error(self, message: str) -> None:
        self.statusBar().showMessage(f"3D view unavailable: {message}")
        self.results.set_status(f"3D view unavailable: {message}")

    def _clear_model(self) -> None:
        self.clear_requested.emit()
        self._scene_generation += 1
        self._awaiting_geometry = True
        self._pending_render_scene = None
        self._pending_render_generation = None
        self._geometry = None
        self._mesh = None
        self.viewer.clear()
        self.results.clear()
        self.settings.set_geometry_loaded(False)
        self.generate_action.setEnabled(False)
        self.export_button.setEnabled(False)
        self.show_geometry_checkbox.setChecked(False)
        self.show_geometry_checkbox.setEnabled(False)
        self.show_geometry_edges_checkbox.setEnabled(False)
        self.show_geometry_edges_checkbox.setChecked(False)
        self.show_mesh_checkbox.setChecked(False)
        self.show_mesh_checkbox.setEnabled(False)

    def closeEvent(self, event) -> None:
        if self._thread.isRunning():
            self.shutdown_requested.emit()
            self._thread.wait()
        self.viewer.close()
        event.accept()


def main() -> int:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    return app.exec()


