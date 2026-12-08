"""Run the standalone OpenGL triangle renderer without starting MainWindow."""

from __future__ import annotations

import sys

import numpy as np
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .opengl_camera import ViewPreset
from .opengl_geometry import MeshDisplayMode
from .opengl_renderer import OpenGLTriangleWidget


class OpenGLDemoWindow(QMainWindow):
    """Small manual test window for the independent OpenGL widget."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("CAD OpenGL Renderer Test")
        self.resize(960, 720)
        self.renderer = OpenGLTriangleWidget(self)
        self.status_label = QLabel("Initializing OpenGL 3.3 renderer…")
        self.status_label.setWordWrap(True)
        self.renderer.initialization_failed.connect(self.status_label.setText)

        container = QWidget(self)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        controls = QHBoxLayout()
        self.geometry_checkbox = QCheckBox("Show geometry")
        self.geometry_checkbox.setChecked(True)
        self.mesh_checkbox = QCheckBox("Show TET4 mesh")
        self.mesh_checkbox.setChecked(True)
        self.geometry_edges_checkbox = QCheckBox("Geometry edges")
        self.mode_combo = QComboBox()
        for mode in MeshDisplayMode:
            self.mode_combo.addItem(mode.value, mode)
        self.view_combo = QComboBox()
        for preset in ViewPreset:
            self.view_combo.addItem(preset.value, preset)
        self.fit_button = QPushButton("Fit model")
        self.reset_camera_button = QPushButton("Reset camera")
        self.geometry_checkbox.toggled.connect(self._update_visibility)
        self.mesh_checkbox.toggled.connect(self._update_visibility)
        self.geometry_edges_checkbox.toggled.connect(
            self.renderer.set_geometry_edges_visible
        )
        self.mode_combo.currentIndexChanged.connect(self._update_mesh_mode)
        self.view_combo.currentIndexChanged.connect(self._update_view_preset)
        self.view_combo.setCurrentIndex(self.view_combo.findData(ViewPreset.ISOMETRIC))
        self.fit_button.clicked.connect(self.renderer.fit_model)
        self.reset_camera_button.clicked.connect(self.renderer.reset_camera)
        controls.addWidget(self.geometry_checkbox)
        controls.addWidget(self.mesh_checkbox)
        controls.addWidget(self.geometry_edges_checkbox)
        controls.addWidget(QLabel("Mesh view:"))
        controls.addWidget(self.mode_combo)
        controls.addWidget(QLabel("View:"))
        controls.addWidget(self.view_combo)
        controls.addWidget(self.fit_button)
        controls.addWidget(self.reset_camera_button)
        controls.addStretch(1)
        layout.addLayout(controls)
        layout.addWidget(self.renderer, 1)
        self.renderer.setToolTip(
            "Left-drag: rotate | Mouse wheel: zoom | Right-drag: pan | "
            "Coordinate axes are shown in the lower-left corner."
        )
        layout.addWidget(self.status_label)
        self.setCentralWidget(container)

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
        faces = np.array(
            [[0, 1, 3], [1, 2, 3], [2, 0, 3], [0, 2, 4], [2, 1, 4], [1, 0, 4]],
            dtype=np.int64,
        )
        tags = np.array([10, 40, 90, 130, 250], dtype=np.int64)
        tetrahedra = np.array([[10, 40, 90, 130], [10, 90, 40, 250]], dtype=np.int64)
        self.renderer.set_geometry(points, faces)
        self.renderer.set_mesh(tags, points, tetrahedra)
        self.renderer.initialization_failed.connect(
            lambda _message: self.status_label.setStyleSheet("color: #b42318;")
        )
        self.renderer.initialization_failed.connect(
            lambda message: print(f"OpenGL error: {message}", file=sys.stderr)
        )
        self.renderer.frameSwapped.connect(self._report_ready)

    def _report_ready(self) -> None:
        if self.renderer.error_message is None and self.renderer.resources_initialized:
            context = self.renderer.context()
            actual_format = context.format() if context is not None else self.renderer.format()
            self.status_label.setText(
                f"OpenGL ready — {actual_format.majorVersion()}"
                f".{actual_format.minorVersion()} — TET4 scene rendered"
            )
            self.renderer.frameSwapped.disconnect(self._report_ready)

    def _update_visibility(self) -> None:
        self.renderer.set_visibility(
            self.geometry_checkbox.isChecked(), self.mesh_checkbox.isChecked()
        )

    def _update_mesh_mode(self, index: int) -> None:
        mode = self.mode_combo.itemData(index)
        if mode is not None:
            self.renderer.set_mesh_display_mode(mode)

    def _update_view_preset(self, index: int) -> None:
        preset = self.view_combo.itemData(index)
        if preset is not None:
            self.renderer.set_view_preset(preset)

    def closeEvent(self, event: QCloseEvent) -> None:
        self.renderer.close()
        super().closeEvent(event)


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    window = OpenGLDemoWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
