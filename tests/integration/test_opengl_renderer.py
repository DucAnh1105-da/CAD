"""Windows-backend integration checks for the independent Qt OpenGL renderer."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QPoint, QPointF, Qt
from PySide6.QtGui import QGuiApplication, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from cad.gui.opengl_camera import ViewPreset
from cad.gui.opengl_demo import OpenGLDemoWindow
from cad.gui.opengl_geometry import (
    MeshDisplayMode,
    TetrahedralGeometry,
    TriangleGeometry,
)
from cad.gui.opengl_renderer import OpenGLTriangleWidget
from cad.meshing.mesh_data import MeshData


@pytest.fixture(scope="module")
def qapp() -> Iterator[QApplication]:
    application = QApplication.instance() or QApplication([])
    yield application
    application.processEvents()


def _tetrahedron() -> tuple[np.ndarray, np.ndarray]:
    points = np.array(
        [
            [1.0, 1.0, 1.0],
            [-1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [1.0, -1.0, -1.0],
        ],
        dtype=np.float64,
    )
    triangles = np.array(
        [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]],
        dtype=np.int64,
    )
    return points, triangles


def _bipyramid() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.25, 0.25, 1.0],
            [0.25, 0.25, -1.0],
        ],
        dtype=np.float64,
    )
    surface = np.array(
        [[0, 1, 3], [1, 2, 3], [2, 0, 3], [0, 2, 4], [2, 1, 4], [1, 0, 4]],
        dtype=np.int64,
    )
    tags = np.array([10, 40, 90, 130, 250], dtype=np.int64)
    tetrahedra = np.array([[10, 40, 90, 130], [10, 90, 40, 250]], dtype=np.int64)
    return points, surface, tags, tetrahedra


def _pixel_signature(widget: OpenGLTriangleWidget, qapp: QApplication) -> tuple:
    qapp.processEvents()
    QTest.qWait(70)
    image = widget.grabFramebuffer()
    assert not image.isNull()
    return tuple(
        image.pixelColor(x, y).rgba()
        for y in range(0, image.height(), 3)
        for x in range(0, image.width(), 3)
    )


def _send_wheel(widget: OpenGLTriangleWidget, delta: int) -> None:
    local = QPointF(widget.width() / 2, widget.height() / 2)
    global_position = QPointF(widget.mapToGlobal(QPoint(round(local.x()), round(local.y()))))
    event = QWheelEvent(
        local,
        global_position,
        QPoint(0, 0),
        QPoint(0, delta),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.ScrollUpdate,
        False,
    )
    QApplication.sendEvent(widget, event)


def test_triangle_geometry_prepares_valid_interleaved_gpu_data() -> None:
    points, triangles = _tetrahedron()

    geometry = TriangleGeometry.from_arrays(points, triangles)

    assert geometry.vertices.shape == (12, 6)
    assert geometry.vertices.dtype == np.float32
    assert geometry.vertex_count == 12
    assert not geometry.vertices.flags.writeable
    np.testing.assert_allclose(
        np.linalg.norm(geometry.vertices[:, 3:], axis=1), 1.0, atol=1e-6
    )
    assert np.max(np.abs(geometry.vertices[:, :3])) <= 1.0
    assert geometry.edge_vertex_count == 12


def test_triangle_geometry_rejects_invalid_connectivity() -> None:
    points, _ = _tetrahedron()

    with pytest.raises(ValueError, match="missing vertex"):
        TriangleGeometry.from_arrays(points, np.array([[0, 1, 9]], dtype=np.int64))


def test_tetrahedral_geometry_counts_boundary_faces_edges_and_maps_sparse_tags() -> None:
    points, _, tags, tetrahedra = _bipyramid()
    shuffled_order = np.array([2, 0, 4, 1, 3])

    mesh = TetrahedralGeometry.from_arrays(
        tags[shuffled_order], points[shuffled_order], tetrahedra
    )

    assert mesh.boundary_face_count == 6
    assert mesh.unique_edge_count == 9
    np.testing.assert_array_equal(mesh.tetrahedra, tetrahedra)
    np.testing.assert_array_equal(mesh.tetrahedron_indices, [[1, 3, 0, 4], [1, 0, 3, 2]])
    np.testing.assert_array_equal(mesh.boundary_faces.shape, (6, 3))
    assert mesh.solid_vertices.shape == (18, 6)
    assert mesh.edge_vertices.shape == (18, 6)


def test_tetrahedral_geometry_counts_single_tetrahedron_topology() -> None:
    points, _ = _tetrahedron()
    tags = np.array([13, 101, 305, 901], dtype=np.int64)
    mesh = TetrahedralGeometry.from_arrays(tags, points, np.array([[13, 101, 305, 901]]))

    assert mesh.boundary_face_count == 4
    assert mesh.unique_edge_count == 6
    assert mesh.solid_vertices.shape[0] == 12
    assert mesh.edge_vertices.shape[0] == 12


def test_tetrahedral_geometry_accepts_empty_mesh_and_rejects_missing_node_tags() -> None:
    empty = TetrahedralGeometry.from_arrays(
        np.empty(0, dtype=np.int64),
        np.empty((0, 3), dtype=np.float64),
        np.empty((0, 4), dtype=np.int64),
    )
    assert empty.boundary_face_count == 0
    assert empty.unique_edge_count == 0
    assert empty.solid_vertices.shape == (0, 6)
    assert empty.edge_vertices.shape == (0, 6)

    points, _ = _tetrahedron()
    with pytest.raises(ValueError, match="missing node tags"):
        TetrahedralGeometry.from_arrays(
            np.array([10, 20, 30, 40]), points, np.array([[10, 20, 30, 999]])
        )


def test_tetrahedral_geometry_rejects_repeated_node_in_element() -> None:
    points, _ = _tetrahedron()
    tags = np.array([10, 20, 30, 40])
    with pytest.raises(ValueError, match="repeats a node tag"):
        TetrahedralGeometry.from_arrays(tags, points, np.array([[10, 20, 20, 40]]))


def test_renderer_accepts_meshdata_and_keeps_layer_visibility_independent(
    qapp: QApplication,
) -> None:
    points, surface, tags, tetrahedra = _bipyramid()
    mesh = MeshData(
        "test-model",
        tags,
        points,
        np.array([71, 203], dtype=np.int64),
        tetrahedra,
        0.5,
        "Delaunay",
    )
    widget = OpenGLTriangleWidget()
    widget.set_geometry(points, surface)
    widget.set_mesh(mesh)

    assert widget.mesh_geometry is not None
    assert widget.mesh_geometry.boundary_face_count == 6
    np.testing.assert_allclose(
        np.sort(widget._geometry_data.vertices[:, :3], axis=0),
        np.sort(widget.mesh_geometry.solid_vertices[:, :3], axis=0),
    )
    widget.set_visibility(False, True)
    assert not widget.geometry_visible and widget.mesh_visible
    widget.set_visibility(True, False)
    assert widget.geometry_visible and not widget.mesh_visible
    widget.set_geometry_edges_visible(True)
    assert widget.geometry_edges_visible
    widget.clear_mesh()
    assert widget.mesh_geometry is None
    widget.close()


def test_renderer_import_does_not_load_application_or_vtk_stack() -> None:
    code = """
import sys
class BlockOptionalViewer:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'pyvista', 'pyvistaqt', 'vtk'}:
            raise AssertionError(f'unexpected optional viewer import: {fullname}')
sys.meta_path.insert(0, BlockOptionalViewer())
import cad.gui.opengl_renderer
assert 'cad.gui.main_window' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        env=os.environ.copy(),
    )
    assert result.returncode == 0, result.stderr


def test_windows_opengl_context_draw_resize_and_resource_cleanup(
    qapp: QApplication,
) -> None:
    if os.environ.get("QT_QPA_PLATFORM", "windows").casefold() != "windows":
        pytest.skip(
            "Requires a real Windows OpenGL backend; run this module separately with "
            "$env:QT_QPA_PLATFORM='windows'."
        )
    assert QGuiApplication.platformName().casefold() == "windows"

    points, triangles, tags, tetrahedra = _bipyramid()
    widget = OpenGLTriangleWidget()
    widget.set_geometry(points, triangles)
    widget.set_mesh(tags, points, tetrahedra)
    widget.resize(640, 480)
    widget.show()
    assert QTest.qWaitForWindowExposed(widget, 5_000)

    for _ in range(100):
        qapp.processEvents()
        if widget.resources_initialized or widget.error_message:
            break
        QTest.qWait(20)

    assert widget.isValid(), widget.error_message
    assert widget.error_message is None
    assert widget.resources_initialized
    resources = widget._resources
    assert resources is not None

    combined_solid = _pixel_signature(widget, qapp)
    widget.set_visibility(False, False)
    blank = _pixel_signature(widget, qapp)
    assert combined_solid != blank

    widget.set_visibility(True, False)
    geometry_only = _pixel_signature(widget, qapp)
    assert geometry_only != blank
    widget.set_geometry_edges_visible(True)
    geometry_with_edges = _pixel_signature(widget, qapp)
    assert geometry_with_edges != geometry_only

    widget.set_geometry_edges_visible(False)
    widget.set_visibility(False, True)
    widget.set_mesh_display_mode(MeshDisplayMode.SOLID)
    solid = _pixel_signature(widget, qapp)
    widget.set_mesh_display_mode(MeshDisplayMode.WIREFRAME)
    wireframe = _pixel_signature(widget, qapp)
    widget.set_mesh_display_mode(MeshDisplayMode.SOLID_WITH_EDGES)
    solid_with_edges = _pixel_signature(widget, qapp)
    assert solid != blank
    assert wireframe != blank
    assert solid_with_edges != blank
    assert solid != wireframe
    assert wireframe != solid_with_edges
    assert solid != solid_with_edges

    widget.resize(800, 500)
    qapp.processEvents()
    QTest.qWait(100)
    resized_image = widget.grabFramebuffer()
    assert widget.isValid()
    assert resized_image.width() >= 800
    assert resized_image.height() >= 500
    assert _pixel_signature(widget, qapp) != blank

    widget.close()
    qapp.processEvents()
    assert resources.released
    assert widget.resources_released
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, 0)
    qapp.processEvents()


def test_standalone_demo_window_displays_ready_status_and_closes(qapp: QApplication) -> None:
    if os.environ.get("QT_QPA_PLATFORM", "windows").casefold() != "windows":
        pytest.skip(
            "Requires a real Windows OpenGL backend; run this module separately with "
            "$env:QT_QPA_PLATFORM='windows'."
        )
    assert QGuiApplication.platformName().casefold() == "windows"

    window = OpenGLDemoWindow()
    window.show()
    assert QTest.qWaitForWindowExposed(window, 5_000)

    for _ in range(100):
        qapp.processEvents()
        if window.status_label.text().startswith("OpenGL ready") or window.renderer.error_message:
            break
        QTest.qWait(20)

    assert window.renderer.isValid(), window.renderer.error_message
    assert window.status_label.text().startswith("OpenGL ready")
    resources = window.renderer._resources
    assert resources is not None and resources.initialized
    window.mode_combo.setCurrentIndex(1)
    qapp.processEvents()
    assert window.renderer.mesh_display_mode is MeshDisplayMode.WIREFRAME
    window.geometry_checkbox.setChecked(False)
    qapp.processEvents()
    assert not window.renderer.geometry_visible
    assert window.renderer.mesh_visible
    window.view_combo.setCurrentIndex(window.view_combo.findData(ViewPreset.TOP))
    qapp.processEvents()
    assert window.renderer.camera.pitch_degrees == pytest.approx(89.0)
    window.fit_button.click()
    window.reset_camera_button.click()
    assert window.renderer.camera.yaw_degrees == pytest.approx(38.0)
    assert window.renderer.camera.pitch_degrees == pytest.approx(29.4)

    window.close()
    qapp.processEvents()
    assert resources.released


def test_windows_mouse_camera_controls_keep_geometry_and_mesh_unchanged(
    qapp: QApplication,
) -> None:
    if os.environ.get("QT_QPA_PLATFORM", "windows").casefold() != "windows":
        pytest.skip(
            "Requires a real Windows OpenGL backend; run this module separately with "
            "$env:QT_QPA_PLATFORM='windows'."
        )
    assert QGuiApplication.platformName().casefold() == "windows"

    points, surface, tags, tetrahedra = _bipyramid()
    originals = points.copy(), surface.copy(), tags.copy(), tetrahedra.copy()
    widget = OpenGLTriangleWidget()
    widget.set_geometry(points, surface)
    widget.set_mesh(tags, points, tetrahedra)
    widget.resize(640, 480)
    widget.show()
    assert QTest.qWaitForWindowExposed(widget, 5_000)
    for _ in range(100):
        qapp.processEvents()
        if widget.resources_initialized or widget.error_message:
            break
        QTest.qWait(20)
    assert widget.resources_initialized, widget.error_message

    initial_frame = _pixel_signature(widget, qapp)
    initial_angles = widget.camera.yaw_degrees, widget.camera.pitch_degrees
    QTest.mousePress(widget, Qt.MouseButton.LeftButton, pos=QPoint(240, 180))
    QTest.mouseMove(widget, QPoint(330, 230), delay=20)
    QTest.mouseRelease(widget, Qt.MouseButton.LeftButton, pos=QPoint(330, 230))
    assert (widget.camera.yaw_degrees, widget.camera.pitch_degrees) != initial_angles
    rotated_frame = _pixel_signature(widget, qapp)
    assert rotated_frame != initial_frame

    distance_before_zoom = widget.camera.distance
    _send_wheel(widget, 120)
    qapp.processEvents()
    assert widget.camera.distance < distance_before_zoom
    assert widget.camera.distance >= widget.camera.model_radius * 1.15

    target_before_pan = widget.camera.target
    QTest.mousePress(widget, Qt.MouseButton.RightButton, pos=QPoint(240, 180))
    QTest.mouseMove(widget, QPoint(275, 205), delay=20)
    QTest.mouseRelease(widget, Qt.MouseButton.RightButton, pos=QPoint(275, 205))
    assert not np.allclose(widget.camera.target, target_before_pan)

    widget.set_view_preset(ViewPreset.FRONT)
    front_frame = _pixel_signature(widget, qapp)
    widget.set_view_preset(ViewPreset.TOP)
    top_frame = _pixel_signature(widget, qapp)
    assert front_frame != top_frame

    widget.fit_model()
    np.testing.assert_allclose(widget.camera.target, np.zeros(3), atol=1e-6)
    widget.reset_camera()
    assert widget.camera.yaw_degrees == pytest.approx(38.0)
    assert widget.camera.pitch_degrees == pytest.approx(29.4)

    np.testing.assert_array_equal(points, originals[0])
    np.testing.assert_array_equal(surface, originals[1])
    np.testing.assert_array_equal(tags, originals[2])
    np.testing.assert_array_equal(tetrahedra, originals[3])
    widget.close()
    qapp.processEvents()
