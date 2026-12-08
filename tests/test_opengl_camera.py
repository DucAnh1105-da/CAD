"""Camera math tests independent of a native OpenGL context."""

from __future__ import annotations

import numpy as np
import pytest

from cad.gui.opengl_camera import OrbitCamera, ViewPreset


@pytest.fixture
def camera_and_points() -> tuple[OrbitCamera, np.ndarray]:
    points = np.array(
        [[-1.0, -2.0, -3.0], [2.0, 1.0, 3.0], [0.5, 0.5, 0.5]],
        dtype=np.float64,
    )
    camera = OrbitCamera()
    camera.set_model_points(points)
    return camera, points


def test_rotate_changes_angles_without_changing_target_or_distance(
    camera_and_points: tuple[OrbitCamera, np.ndarray],
) -> None:
    camera, _ = camera_and_points
    target = camera.target
    distance = camera.distance
    original_angles = camera.yaw_degrees, camera.pitch_degrees

    camera.rotate_pixels(80, -45, 800, 600)

    assert (camera.yaw_degrees, camera.pitch_degrees) != original_angles
    np.testing.assert_array_equal(camera.target, target)
    assert camera.distance == distance


def test_zoom_in_out_and_clamps_keep_camera_outside_model(
    camera_and_points: tuple[OrbitCamera, np.ndarray],
) -> None:
    camera, _ = camera_and_points
    original = camera.distance
    camera.zoom(120)
    zoomed_in = camera.distance
    assert zoomed_in < original
    assert zoomed_in >= camera.model_radius * 1.15

    camera.zoom(-120)
    assert camera.distance > zoomed_in
    camera.zoom(100_000)
    assert camera.distance >= camera.model_radius * 1.15
    camera.zoom(-100_000)
    assert camera.distance <= camera.model_radius * 1000.0


def test_pan_moves_camera_target_without_changing_orbit_angles(
    camera_and_points: tuple[OrbitCamera, np.ndarray],
) -> None:
    camera, _ = camera_and_points
    target = camera.target
    angles = camera.yaw_degrees, camera.pitch_degrees

    camera.pan_pixels(35, -20, 600)

    assert not np.allclose(camera.target, target)
    assert (camera.yaw_degrees, camera.pitch_degrees) == angles


def test_fit_model_recenters_and_frames_bounds_without_resetting_orientation(
    camera_and_points: tuple[OrbitCamera, np.ndarray],
) -> None:
    camera, points = camera_and_points
    center = (points.min(axis=0) + points.max(axis=0)) * 0.5
    camera.rotate_pixels(100, 50, 800, 600)
    angles = camera.yaw_degrees, camera.pitch_degrees
    camera.pan_pixels(80, -25, 600)
    camera.zoom(240)

    camera.fit_model()

    np.testing.assert_allclose(camera.target, center)
    assert (camera.yaw_degrees, camera.pitch_degrees) == angles
    assert camera.distance > camera.model_radius


def test_reset_camera_restores_initial_angles_and_fitted_scale(
    camera_and_points: tuple[OrbitCamera, np.ndarray],
) -> None:
    camera, _ = camera_and_points
    original = camera.distance
    camera.set_preset(ViewPreset.TOP)
    camera.zoom(240)
    camera.pan_pixels(30, 40, 600)

    camera.reset_camera()

    assert camera.yaw_degrees == pytest.approx(38.0)
    assert camera.pitch_degrees == pytest.approx(29.4)
    assert camera.distance == pytest.approx(original)
    np.testing.assert_allclose(camera.target, [0.5, -0.5, 0.0])


@pytest.mark.parametrize(
    ("preset", "yaw", "pitch"),
    [
        (ViewPreset.FRONT, 0.0, 0.0),
        (ViewPreset.BACK, 180.0, 0.0),
        (ViewPreset.TOP, 0.0, 89.0),
        (ViewPreset.BOTTOM, 0.0, -89.0),
        (ViewPreset.LEFT, -90.0, 0.0),
        (ViewPreset.RIGHT, 90.0, 0.0),
        (ViewPreset.ISOMETRIC, 45.0, 35.264),
    ],
)
def test_view_presets_set_orientation_and_axis_triad(
    camera_and_points: tuple[OrbitCamera, np.ndarray],
    preset: ViewPreset,
    yaw: float,
    pitch: float,
) -> None:
    camera, _ = camera_and_points

    camera.set_preset(preset)

    assert camera.yaw_degrees == pytest.approx(yaw)
    assert camera.pitch_degrees == pytest.approx(pitch)
    assert camera.view_matrix().isIdentity() is False
    assert camera.axis_vertices().shape == (6, 6)


def test_projection_respects_resize_aspect_ratio_and_camera_does_not_mutate_points(
    camera_and_points: tuple[OrbitCamera, np.ndarray],
) -> None:
    camera, points = camera_and_points
    original = points.copy()
    wide = camera.projection_matrix(800, 400)
    tall = camera.projection_matrix(400, 800)

    assert wide != tall
    camera.rotate_pixels(120, 30, 800, 400)
    camera.zoom(120)
    camera.pan_pixels(22, 19, 400)
    np.testing.assert_array_equal(points, original)
