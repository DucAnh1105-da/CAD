"""CPU-only preparation tests for scenes passed from the worker to the viewer."""

from __future__ import annotations

import numpy as np

from cad.gui.opengl_geometry import PreparedRenderScene


def test_prepared_scene_uses_one_transform_for_geometry_and_tet4() -> None:
    surface_points = np.array(
        [[10.0, 20.0, 30.0], [12.0, 20.0, 30.0], [10.0, 22.0, 30.0],
         [10.0, 20.0, 32.0]],
    )
    triangles = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    tags = np.array([17, 41, 89, 103])
    mesh_points = surface_points + np.array([0.0, 0.0, 0.0])
    tetrahedra = np.array([[17, 41, 89, 103]])
    source_geometry = surface_points.copy()
    source_mesh = mesh_points.copy()

    scene = PreparedRenderScene.from_arrays(
        surface_points, triangles, tags, mesh_points, tetrahedra
    )

    assert scene.geometry is not None
    assert scene.mesh is not None
    np.testing.assert_allclose(scene.transform.apply(surface_points),
                               scene.transform.apply(mesh_points))
    np.testing.assert_array_equal(surface_points, source_geometry)
    np.testing.assert_array_equal(mesh_points, source_mesh)
    np.testing.assert_allclose(scene.camera_center, [0.0, 0.0, 0.0])
    assert scene.camera_radius > 0
    assert not scene.camera_center.flags.writeable


def test_prepared_scene_without_mesh_keeps_geometry_and_camera_bounds() -> None:
    points = np.array([[4.0, 5.0, 6.0], [8.0, 5.0, 6.0], [4.0, 9.0, 6.0]])
    triangles = np.array([[0, 1, 2]])
    tags = np.array([2, 5, 7, 11])
    mesh_points = np.array([[4., 5., 6.], [8., 5., 6.], [4., 9., 6.], [4., 5., 10.]])
    scene = PreparedRenderScene.from_arrays(
        points, triangles, tags, mesh_points, np.array([[2, 5, 7, 11]])
    )

    geometry_only = scene.without_mesh()

    assert geometry_only.geometry is scene.geometry
    assert geometry_only.mesh is None
    assert geometry_only.transform is scene.transform
    np.testing.assert_array_equal(geometry_only.camera_center, scene.geometry_camera_center)
    assert geometry_only.camera_radius == scene.geometry_camera_radius


def test_prepared_scene_rejects_partial_mesh_payload() -> None:
    try:
        PreparedRenderScene.from_arrays(
            np.empty((0, 3)), np.empty((0, 3), dtype=np.int64),
            np.array([1]), None, np.empty((0, 4), dtype=np.int64),
        )
    except ValueError as exc:
        assert "together" in str(exc)
    else:
        raise AssertionError("Partial mesh payload was accepted")
