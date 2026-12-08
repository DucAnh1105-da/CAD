"""Qt component and worker-signal tests for the desktop workflow."""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import gmsh
import numpy as np
import pytest
from _export_test_support import make_mesh
from PySide6.QtCore import Qt
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from cad.geometry.geometry_checker import GeometryCheckReport, SolidInfo
from cad.geometry.step_importer import ImportedGeometry
from cad.gui.main_window import MainWindow
from cad.gui.opengl_geometry import (
    MeshDisplayMode,
    PreparedRenderScene,
    TetrahedralGeometry,
    TriangleGeometry,
)
from cad.gui.settings_panel import ResultPanel, SettingsPanel
from cad.gui.viewer_3d import MeshViewer
from cad.meshing.mesh_generator import MeshGenerationError, MeshGenerator
from cad.meshing.mesh_settings import MeshAlgorithm, MeshSettings
from cad.meshing.mesh_validator import MeshValidator


@pytest.fixture(scope="module")
def qapp() -> Iterator[QApplication]:
    app = QApplication.instance() or QApplication([])
    yield app
    app.processEvents()


@pytest.fixture
def window(qapp: QApplication) -> Iterator[MainWindow]:
    main_window = MainWindow()
    yield main_window
    main_window.close()
    qapp.processEvents()
    assert not main_window._thread.isRunning()


def _geometry(passes: bool = True) -> ImportedGeometry:
    report = GeometryCheckReport(
        model_name="qt-test-model",
        solids=(SolidInfo(1, (0, 0, 0, 1, 1, 1), 1.0, 6),),
        bounding_box=(0, 0, 0, 1, 1, 1),
        extents=(1, 1, 1),
        passes_basic_checks=passes,
        errors=() if passes else ("invalid geometry",),
        warnings=(),
    )
    return ImportedGeometry(Path("sample.step"), "qt-test-model", (1,), report)


def _wait_for(qapp: QApplication, predicate, timeout_ms: int = 5_000) -> bool:
    elapsed = 0
    while elapsed < timeout_ms:
        qapp.processEvents()
        if predicate():
            return True
        QTest.qWait(10)
        elapsed += 10
    qapp.processEvents()
    return bool(predicate())


def _write_box_step(path: Path) -> None:
    if gmsh.isInitialized():
        raise RuntimeError("STEP fixture writer requires an isolated Gmsh session.")
    model_name = f"gui_error_writer_{uuid.uuid4().hex}"
    started = False
    try:
        gmsh.initialize([], readConfigFiles=False, run=False, interruptible=False)
        started = True
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(model_name)
        gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    finally:
        if gmsh.isInitialized():
            if model_name in gmsh.model.list():
                gmsh.model.setCurrent(model_name)
                gmsh.model.remove()
            if started:
                gmsh.finalize()


def test_settings_panel_emits_selected_validated_mesh_settings(qapp: QApplication) -> None:
    panel = SettingsPanel()
    spy = QSignalSpy(panel.generate_requested)
    panel.set_geometry_loaded(True)
    panel.size_box.setValue(0.375)
    panel.algorithm_box.setCurrentIndex(
        panel.algorithm_box.findData(int(MeshAlgorithm.HXT))
    )

    QTest.mouseClick(panel.generate_button, Qt.MouseButton.LeftButton)

    assert spy.count() == 1
    settings = spy.at(0)[0]
    assert settings == MeshSettings(0.375, MeshAlgorithm.HXT)
    panel.close()


def test_result_panel_displays_geometry_mesh_quality_and_clears(qapp: QApplication) -> None:
    panel = ResultPanel()
    mesh = make_mesh()
    report = MeshValidator.validate(mesh)

    panel.set_geometry("part.step", _geometry().report)
    assert panel.file_label.text() == "part.step"
    assert panel.solid_label.text() == "Solids: 1"
    assert panel.bounds_label.text() == "X 0 .. 1; Y 0 .. 1; Z 0 .. 1"
    panel.set_mesh(mesh, report)
    assert panel.node_label.text() == "Nodes: 8"
    assert panel.element_label.text() == "Elements: 2"
    assert panel.type_label.text() == "Type: TET4"
    assert panel.quality_label.text().startswith("Quality (min / mean / max): ")
    assert "(0–1)" in panel.quality_label.text()

    panel.clear()

    assert panel.file_label.text() == "No CAD file loaded"
    assert panel.node_label.text() == "Nodes: —"
    assert panel.quality_label.text() == "Quality (min / mean / max): —"
    assert panel.status_label.text() == "Status: waiting"
    panel.close()


def test_viewer_retains_geometry_mesh_visibility_and_clear_state(qapp: QApplication) -> None:
    viewer = MeshViewer()
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    triangles = np.array([[0, 1, 2]], dtype=np.int64)
    mesh = make_mesh()

    viewer.set_geometry(points, triangles)
    viewer.set_mesh(mesh)
    viewer.set_visibility(False, True)

    np.testing.assert_array_equal(viewer._geometry_points, points)
    np.testing.assert_array_equal(viewer._geometry_faces, triangles)
    assert viewer._mesh is mesh
    assert viewer._show_geometry is False
    assert viewer._show_mesh is True

    viewer.clear()
    assert viewer._geometry_points.shape == (0, 3)
    assert viewer._geometry_faces.shape == (0, 3)
    assert viewer._mesh is None
    viewer.close()


def test_prepared_scene_install_and_mesh_clear_do_not_rebuild_topology(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    viewer = MeshViewer()
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    triangles = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    scene = PreparedRenderScene.from_arrays(
        points, triangles, np.array([7, 20, 55, 103]), points,
        np.array([[7, 20, 55, 103]]),
    )
    assert scene.geometry is not None and scene.mesh is not None
    mesh_data = scene.mesh
    uploads = []

    def unexpected_rebuild(*_args, **_kwargs):
        raise AssertionError("Topology was rebuilt on the GUI thread")

    monkeypatch.setattr(TriangleGeometry, "from_arrays", unexpected_rebuild)
    monkeypatch.setattr(TetrahedralGeometry, "from_arrays", unexpected_rebuild)
    monkeypatch.setattr(viewer, "_upload_scene", lambda **kwargs: uploads.append(kwargs))
    viewer.set_prepared_scene(scene)

    assert viewer._prepared_scene is scene
    assert viewer.mesh_geometry is mesh_data
    viewer.clear_mesh()
    assert viewer._prepared_scene is not scene
    assert viewer._prepared_scene.geometry is scene.geometry
    assert viewer._prepared_scene.mesh is None
    assert viewer.mesh_geometry is None
    assert uploads == [
        {"replace_geometry": True, "replace_mesh": True},
        {"replace_geometry": False, "replace_mesh": True},
    ]
    viewer.close()


def test_main_window_initializes_clears_and_stops_its_worker(
    window: MainWindow,
) -> None:
    assert window.windowTitle() == "3D Mesh Generator"
    assert window._thread.isRunning()
    assert not window.generate_action.isEnabled()
    assert not window.export_button.isEnabled()

    window._on_geometry_ready(
        _geometry(), np.zeros((3, 3)), np.array([[0, 1, 2]], dtype=np.int64)
    )
    assert window.settings.generate_button.isEnabled()
    assert window.generate_action.isEnabled()
    assert window._geometry is not None

    mesh = make_mesh()
    window._on_mesh_ready(mesh, MeshValidator.validate(mesh))
    assert window._mesh is mesh
    assert window.export_button.isEnabled()
    assert window.show_mesh_checkbox.isEnabled()
    assert window.results.type_label.text() == "Type: TET4"

    window._clear_model()
    assert window._geometry is None
    assert window._mesh is None
    assert not window.generate_action.isEnabled()
    assert not window.export_button.isEnabled()
    assert window.results.file_label.text() == "No CAD file loaded"


def test_main_window_view_controls_update_open_gl_camera_and_display_mode(
    window: MainWindow,
) -> None:
    window.mesh_mode_combo.setCurrentText(MeshDisplayMode.WIREFRAME.value)
    window.view_preset_combo.setCurrentText("Top")

    assert window.viewer.mesh_display_mode is MeshDisplayMode.WIREFRAME
    assert window.viewer.camera.pitch_degrees == pytest.approx(89.0)


def test_stale_scene_generation_is_discarded_until_latest_geometry_arrives(
    window: MainWindow,
) -> None:
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    triangles = np.array([[0, 1, 2]])
    stale_scene = PreparedRenderScene.from_arrays(points, triangles)
    current_scene = PreparedRenderScene.from_arrays(points * 2, triangles)

    window._record_open_request("first.step")
    stale_generation = window._scene_generation
    window._record_open_request("second.step")
    current_generation = window._scene_generation
    window._on_render_scene_ready(stale_generation, stale_scene)

    assert window.viewer._prepared_scene is None
    window._on_render_scene_ready(current_generation, current_scene)
    assert window.viewer._prepared_scene is None
    window._on_geometry_ready(_geometry(), points * 2, triangles)

    assert window.viewer._prepared_scene is current_scene
    assert window._awaiting_geometry is False
    window._clear_model()
    window._on_render_scene_ready(current_generation, current_scene)
    window._on_mesh_ready(make_mesh(), MeshValidator.validate(make_mesh()))
    assert window.viewer._prepared_scene is None
    assert window._mesh is None
    assert window.viewer._mesh is None


def test_starting_new_mesh_discards_old_mesh_without_rebuilding_geometry(
    window: MainWindow,
) -> None:
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    triangles = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    scene = PreparedRenderScene.from_arrays(
        points, triangles, np.array([1, 3, 8, 13]), points,
        np.array([[1, 3, 8, 13]]),
    )
    window._on_render_scene_ready(0, scene)
    window.viewer.set_mesh_source(make_mesh())
    window._mesh = make_mesh()
    window.mesh_requested.disconnect(window._worker.generate_mesh)

    window._start_meshing(MeshSettings(0.5))

    assert window._mesh is None
    assert window.viewer._mesh is None
    assert window.viewer._prepared_scene.geometry is scene.geometry
    assert window.viewer._prepared_scene.mesh is None
    assert not window.export_button.isEnabled()


def test_geometry_without_basic_checks_does_not_enable_meshing(
    window: MainWindow,
) -> None:
    window._on_geometry_ready(
        _geometry(passes=False), np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    )

    assert window._geometry is not None
    assert not window.settings.generate_button.isEnabled()
    assert not window.generate_action.isEnabled()
    assert window.results.status_label.text() == "Geometry needs attention"


def test_worker_errors_reach_gui_and_show_failed_state(
    tmp_path: Path,
    qapp: QApplication,
    window: MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dialogs: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        staticmethod(lambda *args: dialogs.append(str(args[-1]))),
    )
    errors = QSignalSpy(window._worker.error_occurred)

    window.mesh_requested.emit(MeshSettings(0.5))
    assert _wait_for(
        qapp,
        lambda: errors.count() == 1
        and window.results.status_label.text()
        == "Import a STEP part before generating a mesh."
        and len(dialogs) == 1,
    )
    assert errors.at(0)[0] == "Import a STEP part before generating a mesh."
    assert window.results.status_label.text() == errors.at(0)[0]
    assert dialogs[-1] == errors.at(0)[0]

    # The real exporter rejects the mismatched extension; ModelWorker surfaces
    # that backend error through the GUI instead of reporting success.
    invalid_output = tmp_path / "wrong.inp"
    window.export_requested.emit(make_mesh(), "bdf", str(invalid_output))
    assert _wait_for(
        qapp,
        lambda: errors.count() == 2
        and window.statusBar().currentMessage() == "Operation failed"
        and len(dialogs) == 2,
    )
    assert "Expected a .bdf" in errors.at(1)[0]
    assert not invalid_output.exists()
    assert window.statusBar().currentMessage() == "Operation failed"
    assert dialogs[-1] == errors.at(1)[0]


def test_open_step_cancel_preserves_existing_gui_state(
    window: MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    geometry = _geometry()
    mesh = make_mesh()
    window._on_geometry_ready(
        geometry, np.zeros((3, 3)), np.array([[0, 1, 2]], dtype=np.int64)
    )
    window._on_mesh_ready(mesh, MeshValidator.validate(mesh))
    window.open_requested.disconnect(window._worker.load_step)
    requests = QSignalSpy(window.open_requested)
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *_args: ("", "STEP files (*.step *.stp)")),
    )

    window._open_step()

    assert requests.count() == 0
    assert window._geometry is geometry
    assert window._mesh is mesh
    assert window.export_button.isEnabled()
    assert window.viewer._mesh is mesh


def test_open_step_selection_emits_path_and_resets_old_mesh(
    window: MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    window._on_geometry_ready(
        _geometry(), np.zeros((3, 3)), np.array([[0, 1, 2]], dtype=np.int64)
    )
    window._on_mesh_ready(mesh, MeshValidator.validate(mesh))
    window.open_requested.disconnect(window._worker.load_step)
    requests = QSignalSpy(window.open_requested)
    selected = str(tmp_path / "selected.step")
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *_args: (selected, "STEP files (*.step *.stp)")),
    )

    window._open_step()

    assert requests.count() == 1
    assert requests.at(0)[0] == selected
    assert window._geometry is None
    assert window._mesh is None
    assert not window.export_button.isEnabled()
    assert window.results.status_label.text() == "Importing geometry…"


def test_request_export_cancel_preserves_mesh_and_emits_no_request(
    window: MainWindow,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mesh = make_mesh()
    window._on_mesh_ready(mesh, MeshValidator.validate(mesh))
    window.export_requested.disconnect(window._worker.export_mesh)
    requests = QSignalSpy(window.export_requested)
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *_args: ("", "Nastran BDF (*.bdf)")),
    )

    window._request_export("bdf")

    assert requests.count() == 0
    assert window._mesh is mesh
    assert window.viewer._mesh is mesh
    assert window.export_button.isEnabled()


def test_request_export_appends_missing_and_keeps_valid_extension(
    window: MainWindow,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    mesh = make_mesh()
    window._on_mesh_ready(mesh, MeshValidator.validate(mesh))
    window.export_requested.disconnect(window._worker.export_mesh)
    requests = QSignalSpy(window.export_requested)
    paths = iter((str(tmp_path / "new_mesh"), str(tmp_path / "already.msh")))
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *_args: (next(paths), "mesh file")),
    )

    window._request_export("bdf")
    window._request_export("msh")

    assert requests.count() == 2
    assert requests.at(0)[0] is mesh
    assert requests.at(0)[1:] == ["bdf", str(tmp_path / "new_mesh.bdf")]
    assert requests.at(1)[0] is mesh
    assert requests.at(1)[1:] == ["msh", str(tmp_path / "already.msh")]


@pytest.mark.integration
def test_step_import_failure_through_worker_cleans_gmsh_and_updates_gui(
    window: MainWindow,
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    assert not gmsh.isInitialized()
    invalid_step = tmp_path / "invalid.step"
    invalid_step.write_text("not a STEP exchange file", encoding="ascii")
    dialogs: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        staticmethod(lambda *args: dialogs.append(str(args[-1]))),
    )
    errors = QSignalSpy(window._worker.error_occurred)
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *_args: (str(invalid_step), "STEP files (*.step *.stp)")),
    )

    window._open_step()

    assert window.results.status_label.text() == "Importing geometry…"
    assert _wait_for(
        qapp,
        lambda: errors.count() == 1
        and window.results.status_label.text() != "Importing geometry…"
        and len(dialogs) == 1,
    )
    assert "Failed to import STEP file" in errors.at(0)[0]
    assert window.statusBar().currentMessage() == "Operation failed"
    assert window._geometry is None
    assert window._mesh is None
    assert _wait_for(
        qapp,
        lambda: window._worker._importer is None and not gmsh.isInitialized(),
    )
    assert window._worker._importer is None
    assert window._worker._geometry is None
    assert not window.generate_action.isEnabled()
    assert not window.export_button.isEnabled()
    assert not gmsh.isInitialized()


@pytest.mark.integration
def test_mesh_generation_failure_reaches_gui_and_clear_releases_imported_model(
    window: MainWindow,
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    assert not gmsh.isInitialized()
    step_path = tmp_path / "valid.step"
    _write_box_step(step_path)
    dialogs: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        staticmethod(lambda *args: dialogs.append(str(args[-1]))),
    )
    errors = QSignalSpy(window._worker.error_occurred)
    window.open_requested.emit(str(step_path))
    assert _wait_for(qapp, lambda: window._geometry is not None)
    assert gmsh.isInitialized()

    def fail_meshing(*_args: object, **_kwargs: object) -> None:
        raise MeshGenerationError("synthetic meshing failure")

    monkeypatch.setattr(MeshGenerator, "generate_with_report", fail_meshing)
    window.mesh_requested.emit(MeshSettings(0.4))

    assert _wait_for(
        qapp,
        lambda: errors.count() == 1
        and window.results.status_label.text() == "synthetic meshing failure"
        and len(dialogs) == 1,
    )
    assert errors.at(0)[0] == "synthetic meshing failure"
    assert window._mesh is None
    assert window.viewer._mesh is None
    assert window.results.element_label.text() == "Elements: —"
    assert not window.export_button.isEnabled()
    assert window._worker._importer is not None
    assert gmsh.isInitialized()

    # A failed mesh operation keeps the imported geometry available for retry;
    # clearing the model must release the worker-owned importer and Gmsh session.
    window._clear_model()
    assert _wait_for(qapp, lambda: not gmsh.isInitialized())
    assert window._worker._importer is None
    assert window._worker._geometry is None
