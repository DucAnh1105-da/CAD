"""Orbit camera state and view/projection math for the OpenGL viewport."""

from __future__ import annotations

import math
from enum import Enum

import numpy as np
from numpy.typing import NDArray
from PySide6.QtGui import QMatrix4x4, QVector3D


class ViewPreset(str, Enum):
    FRONT = "Front"
    BACK = "Back"
    TOP = "Top"
    BOTTOM = "Bottom"
    LEFT = "Left"
    RIGHT = "Right"
    ISOMETRIC = "Isometric"


class OrbitCamera:
    """Camera that orbits a model target without changing source coordinates."""

    def __init__(self, field_of_view: float = 38.0) -> None:
        self.field_of_view = float(field_of_view)
        self._initial_yaw = 38.0
        self._initial_pitch = 29.4
        self._yaw = self._initial_yaw
        self._pitch = self._initial_pitch
        self._target = np.zeros(3, dtype=np.float64)
        self._model_center = np.zeros(3, dtype=np.float64)
        self._model_radius = 1.0
        self._distance = 5.2
        self._minimum_distance = 1.15
        self._maximum_distance = 1000.0

    @property
    def yaw_degrees(self) -> float:
        return self._yaw

    @property
    def pitch_degrees(self) -> float:
        return self._pitch

    @property
    def distance(self) -> float:
        return self._distance

    @property
    def target(self) -> NDArray[np.float64]:
        return self._target.copy()

    @property
    def model_radius(self) -> float:
        return self._model_radius

    def set_model_points(self, coordinates: NDArray) -> None:
        points = np.asarray(coordinates, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Camera model coordinates must have shape (N, 3).")
        if not np.isfinite(points).all():
            raise ValueError("Camera model coordinates must be finite.")
        if points.shape[0] == 0:
            self.set_model_bounds(np.zeros(3, dtype=np.float64), 1.0)
            return
        lower, upper = points.min(axis=0), points.max(axis=0)
        center = lower * 0.5 + upper * 0.5
        radius = max(float(np.max(np.linalg.norm(points - center, axis=1))), 1e-6)
        self.set_model_bounds(center, radius)

    def set_model_bounds(self, center: NDArray, radius: float) -> None:
        """Set precomputed camera bounds without scanning scene arrays on the GUI thread."""
        model_center = np.asarray(center, dtype=np.float64)
        if model_center.shape != (3,) or not np.isfinite(model_center).all():
            raise ValueError("Camera model center must be a finite 3D vector.")
        model_radius = float(radius)
        if not math.isfinite(model_radius) or model_radius <= 0:
            raise ValueError("Camera model radius must be finite and positive.")
        self._model_center = np.array(model_center, copy=True)
        self._model_radius = max(model_radius, 1e-6)
        self._minimum_distance = max(self._model_radius * 1.15, 1e-5)
        self._maximum_distance = max(self._model_radius * 1000.0, 10.0)
        self.fit_model()

    def rotate_pixels(self, delta_x: float, delta_y: float,
                      viewport_width: int, viewport_height: int) -> None:
        self._yaw = (self._yaw + 180.0 * delta_x / max(viewport_width, 1)) % 360.0
        self._pitch = float(np.clip(
            self._pitch - 180.0 * delta_y / max(viewport_height, 1), -89.0, 89.0
        ))

    def zoom(self, wheel_delta: int) -> None:
        if wheel_delta == 0:
            return
        factor = math.exp(-wheel_delta * 0.0015)
        self._distance = float(np.clip(
            self._distance * factor, self._minimum_distance, self._maximum_distance
        ))

    def pan_pixels(self, delta_x: float, delta_y: float, viewport_height: int) -> None:
        right, camera_up, _ = self._basis()
        world_per_pixel = (
            2.0 * self._distance * math.tan(math.radians(self.field_of_view) / 2.0)
            / max(viewport_height, 1)
        )
        self._target += -right * delta_x * world_per_pixel
        self._target += camera_up * delta_y * world_per_pixel

    def reset_camera(self) -> None:
        self._yaw = self._initial_yaw
        self._pitch = self._initial_pitch
        self._target = self._model_center.copy()
        self.fit_model()

    def fit_model(self) -> None:
        half_fov = math.radians(self.field_of_view) / 2.0
        fit_distance = self._model_radius / max(math.sin(half_fov), 1e-6) * 1.12
        self._target = self._model_center.copy()
        self._distance = float(np.clip(
            fit_distance, self._minimum_distance, self._maximum_distance
        ))

    def set_preset(self, preset: ViewPreset | str) -> None:
        try:
            view = ViewPreset(preset)
        except ValueError as exc:
            choices = ", ".join(item.value for item in ViewPreset)
            raise ValueError(f"Unknown view preset; choose {choices}.") from exc
        angles = {
            ViewPreset.FRONT: (0.0, 0.0),
            ViewPreset.BACK: (180.0, 0.0),
            ViewPreset.TOP: (0.0, 89.0),
            ViewPreset.BOTTOM: (0.0, -89.0),
            ViewPreset.LEFT: (-90.0, 0.0),
            ViewPreset.RIGHT: (90.0, 0.0),
            ViewPreset.ISOMETRIC: (45.0, 35.264),
        }
        self._yaw, self._pitch = angles[view]
        self.fit_model()

    def view_matrix(self) -> QMatrix4x4:
        direction = self._direction()
        eye = self._target + direction * self._distance
        up = np.array([0.0, 1.0, 0.0])
        if abs(float(np.dot(direction, up))) > 0.98:
            up = np.array([0.0, 0.0, -1.0 if direction[1] > 0 else 1.0])
        view = QMatrix4x4()
        view.lookAt(_vector(eye), _vector(self._target), _vector(up))
        return view

    def projection_matrix(self, viewport_width: int, viewport_height: int) -> QMatrix4x4:
        aspect = max(viewport_width, 1) / max(viewport_height, 1)
        near_plane = max(self._distance - self._model_radius * 1.5,
                         self._model_radius * 0.005, 1e-5)
        far_plane = max(
            self._distance + self._model_radius * 2.5,
            near_plane + self._model_radius * 10.0,
        )
        projection = QMatrix4x4()
        projection.perspective(
            self.field_of_view, aspect, near_plane, far_plane
        )
        return projection

    def axis_vertices(self) -> NDArray[np.float32]:
        """Return X/Y/Z axis lines in clip-space for a fixed viewport triad."""
        right, camera_up, _ = self._basis()
        origin = np.array([-0.78, -0.78, 0.0], dtype=np.float64)
        axis_vectors = np.eye(3, dtype=np.float64)
        positions = []
        for axis in axis_vectors:
            screen_direction = np.array([np.dot(axis, right), np.dot(axis, camera_up)])
            endpoint = origin.copy()
            endpoint[:2] += screen_direction * 0.18
            positions.extend((origin.copy(), endpoint))
        points = np.asarray(positions, dtype=np.float64)
        normals = np.tile(np.array([0.0, 0.0, 1.0]), (points.shape[0], 1))
        data = np.ascontiguousarray(np.column_stack((points, normals)), dtype=np.float32)
        data.setflags(write=False)
        return data

    def _direction(self) -> NDArray[np.float64]:
        yaw = math.radians(self._yaw)
        pitch = math.radians(self._pitch)
        cosine_pitch = math.cos(pitch)
        return np.array(
            [math.sin(yaw) * cosine_pitch, math.sin(pitch), math.cos(yaw) * cosine_pitch],
            dtype=np.float64,
        )

    def _basis(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        direction = self._direction()
        forward = -direction
        world_up = np.array([0.0, 1.0, 0.0])
        if abs(float(np.dot(direction, world_up))) > 0.98:
            world_up = np.array([0.0, 0.0, -1.0 if direction[1] > 0 else 1.0])
        right = np.cross(forward, world_up)
        right /= np.linalg.norm(right)
        camera_up = np.cross(right, forward)
        camera_up /= np.linalg.norm(camera_up)
        return right, camera_up, forward


def _vector(values: NDArray[np.float64]) -> QVector3D:
    return QVector3D(float(values[0]), float(values[1]), float(values[2]))
