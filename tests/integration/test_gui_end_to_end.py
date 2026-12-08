"""Real STEP-to-export workflow through the Qt worker and GUI signals."""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import gmsh
import meshio
import numpy as np
import pytest
from _export_test_support import assert_recovered_matches, recovered_from_meshio
from PySide6.QtCore import QThread
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from cad.gui.main_window import MainWindow
from cad.meshing.mesh_settings import MeshAlgorithm, MeshSettings
from cad.meshing.mesh_validator import MeshValidator


@pytest.fixture(scope="module")
def qapp() -> Iterator[QApplication]:
    app = QApplication.instance() or QApplication([])
    yield app
    app.processEvents()


def _write_box_step(path: Path) -> None:
    if gmsh.isInitialized():
        raise RuntimeError("STEP fixture writer requires an isolated Gmsh session.")
    model_name = f"gui_e2e_writer_{uuid.uuid4().hex}"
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


def _wait_for(qapp: QApplication, predicate, timeout_ms: int = 30_000) -> bool:
    elapsed = 0
    while elapsed < timeout_ms:
        qapp.processEvents()
        if predicate():
            return True
        QTest.qWait(10)
        elapsed += 10
    qapp.processEvents()
    return bool(predicate())


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("QT_QPA_PLATFORM", "offscreen").casefold() != "windows",
    reason="Requires the real Windows Qt/OpenGL backend; run with QT_QPA_PLATFORM=windows.",
)
def test_real_step_to_tet4_export_through_gui_worker_and_repeat_after_clear(
    tmp_path: Path,
    qapp: QApplication,
) -> None:
    assert not gmsh.isInitialized()
    step_path = tmp_path / "unit_box.step"
    _write_box_step(step_path)
    export_path = tmp_path / "mesh.msh"
    window = MainWindow()
    window.show()
    assert _wait_for(
        qapp,
        lambda: window.viewer.resources_initialized
        or window.viewer.error_message is not None,
    )
    assert window.viewer.resources_initialized, window.viewer.error_message
    geometry_signals = []
    mesh_signals = []
    export_signals = []
    errors = []
    render_threads = []
    set_scene = window.viewer.set_prepared_scene

    def install_scene(scene) -> None:
        render_threads.append(QThread.currentThread())
        set_scene(scene)

    window.viewer.set_prepared_scene = install_scene
    window._worker.geometry_ready.connect(lambda *args: geometry_signals.append(args))
    window._worker.mesh_ready.connect(lambda *args: mesh_signals.append(args))
    window._worker.export_ready.connect(lambda *args: export_signals.append(args))
    window._worker.error_occurred.connect(errors.append)

    try:
        window.open_requested.emit(str(step_path))
        assert _wait_for(qapp, lambda: window._geometry is not None)
        assert not errors, errors
        geometry = window._geometry
        assert geometry is not None
        assert geometry.source_path == step_path.resolve()
        assert geometry.report.passes_basic_checks
        assert geometry.report.solid_count == 1
        assert window.settings.generate_button.isEnabled()
        assert len(geometry_signals) == 1
        assert window.viewer._prepared_scene is not None
        assert window.viewer._prepared_scene.geometry is not None
        assert window.viewer._geometry_points.shape[0] > 0
        assert window.viewer._geometry_faces.shape[0] > 0

        settings = MeshSettings(0.45, MeshAlgorithm.DELAUNAY)
        window.mesh_requested.emit(settings)
        assert _wait_for(qapp, lambda: window._mesh is not None)
        assert not errors, errors
        mesh = window._mesh
        assert mesh is not None
        report = MeshValidator.validate(mesh)
        assert report.valid, report.errors
        assert mesh.element_type == "TET4"
        assert mesh.node_count > 0 and mesh.element_count > 0
        assert len(mesh_signals) == 1
        scene = window.viewer._prepared_scene
        assert scene is not None and scene.mesh is not None
        assert scene.transform is window.viewer._scene_transform
        assert render_threads and all(thread == qapp.thread() for thread in render_threads)
        assert window.results.type_label.text() == "Type: TET4"
        assert "Quality (min / mean / max): " in window.results.quality_label.text()

        geometry_data = scene.geometry
        mesh_data = scene.mesh
        original_geometry_vertices = geometry_data.vertices.copy()
        original_mesh_vertices = mesh_data.solid_vertices.copy()
        geometry_gpu_batch = window.viewer._resources._batches["geometry_surface"]
        window.viewer.clear_mesh()
        assert window.viewer._resources._batches["geometry_surface"] is geometry_gpu_batch
        assert "mesh_surface" not in window.viewer._resources._batches
        window.viewer.set_prepared_scene(scene)
        window.view_preset_combo.setCurrentText("Front")
        window.viewer.camera.rotate_pixels(36, -18, window.viewer.width(), window.viewer.height())
        window.viewer.camera.zoom(120)
        window.viewer.camera.pan_pixels(15, -9, window.viewer.height())
        window.viewer.update()
        window.resize(1000, 700)
        qapp.processEvents()
        window.viewer.fit_model()
        np.testing.assert_array_equal(geometry_data.vertices, original_geometry_vertices)
        np.testing.assert_array_equal(mesh_data.solid_vertices, original_mesh_vertices)
        assert window.viewer._prepared_scene.geometry is geometry_data
        assert window.viewer._prepared_scene.mesh is mesh_data

        window.export_requested.emit(mesh, "msh", str(export_path))
        assert _wait_for(qapp, lambda: len(export_signals) == 1)
        assert not errors, errors
        assert export_path.is_file()
        assert export_signals[0][0].node_count == mesh.node_count
        assert export_signals[0][0].element_count == mesh.element_count

        # meshio is a separate reader from the Gmsh exporter. MSH node indices
        # are dense and may be renumbered, so compare coordinates and cell data.
        recovered = meshio.read(export_path)
        assert recovered.points.shape == (mesh.node_count, 3)
        cells = recovered.cells_dict["tetra"]
        assert cells.shape == (mesh.element_count, 4)
        assert_recovered_matches(
            mesh,
            recovered_from_meshio(recovered),
            coordinate_atol=1e-12,
        )
        assert len(cells) == mesh.element_count

        # Clear closes the importer-owned Gmsh session; loading the same STEP
        # again exercises model isolation and the worker lifecycle a second time.
        window._clear_model()
        assert _wait_for(qapp, lambda: not gmsh.isInitialized())
        assert window._geometry is None and window._mesh is None
        window.open_requested.emit(str(step_path))
        assert _wait_for(qapp, lambda: window._geometry is not None)
        assert not errors, errors
        assert window._geometry is not None
        assert window._geometry.model_name != geometry.model_name
        assert len(geometry_signals) == 2
        window.mesh_requested.emit(settings)
        assert _wait_for(qapp, lambda: window._mesh is not None)
        assert not errors, errors
        assert len(mesh_signals) == 2
    finally:
        window.close()
        qapp.processEvents()

    assert not window._thread.isRunning()
    assert not gmsh.isInitialized()
    assert not list(tmp_path.glob("*.tmp"))
