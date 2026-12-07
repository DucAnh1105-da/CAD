"""Mesh controls and model/result summary widgets."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from cad.geometry.geometry_checker import GeometryCheckReport
from cad.meshing.mesh_data import MeshData
from cad.meshing.mesh_settings import MeshAlgorithm, MeshSettings
from cad.meshing.mesh_validator import MeshValidationReport


class SettingsPanel(QGroupBox):
    generate_requested = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Mesh settings", parent)
        self.size_box = QDoubleSpinBox()
        self.size_box.setDecimals(6)
        self.size_box.setRange(1e-9, 1e12)
        self.size_box.setValue(1.0)
        self.size_box.setToolTip("Uses the coordinate units carried by the imported STEP file.")

        self.algorithm_box = QComboBox()
        for algorithm in MeshAlgorithm:
            self.algorithm_box.addItem(algorithm.label, int(algorithm))

        form = QFormLayout()
        form.addRow("Element size", self.size_box)
        form.addRow("3D algorithm", self.algorithm_box)
        form.addRow("Element order", QLabel("1 (linear, TET4)"))

        self.generate_button = QPushButton("Generate Mesh")
        self.generate_button.setEnabled(False)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.generate_button)
        self.generate_button.clicked.connect(self._emit_settings)

    def set_geometry_loaded(self, loaded: bool) -> None:
        self.generate_button.setEnabled(loaded)

    def _emit_settings(self) -> None:
        settings = MeshSettings(
            element_size=self.size_box.value(),
            algorithm=MeshAlgorithm(self.algorithm_box.currentData()),
            element_order=1,
        )
        self.generate_requested.emit(settings)


class ResultPanel(QGroupBox):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Model and mesh information", parent)
        self.file_label = QLabel("No CAD file loaded")
        self.solid_label = QLabel("Solids: —")
        self.bounds_label = QLabel("Bounding box: —")
        self.node_label = QLabel("Nodes: —")
        self.element_label = QLabel("Elements: —")
        self.type_label = QLabel("Type: —")
        self.quality_label = QLabel("Quality (min / mean / max): —")
        self.status_label = QLabel("Status: waiting")

        for label in (self.file_label, self.solid_label, self.bounds_label,
                      self.node_label, self.element_label, self.type_label,
                      self.quality_label, self.status_label):
            label.setWordWrap(True)

        layout = QFormLayout(self)
        layout.addRow("File", self.file_label)
        layout.addRow("Geometry", self.solid_label)
        layout.addRow("Bounds", self.bounds_label)
        layout.addRow("Nodes", self.node_label)
        layout.addRow("Elements", self.element_label)
        layout.addRow("Element type", self.type_label)
        layout.addRow("TET4 quality", self.quality_label)
        layout.addRow("State", self.status_label)

    def set_geometry(self, path: str, report: GeometryCheckReport) -> None:
        self.file_label.setText(path)
        self.solid_label.setText(f"Solids: {report.solid_count}")
        if report.bounding_box is None:
            self.bounds_label.setText("Bounding box: unavailable")
        else:
            x0, y0, z0, x1, y1, z1 = report.bounding_box
            self.bounds_label.setText(
                f"X {x0:.6g} .. {x1:.6g}; Y {y0:.6g} .. {y1:.6g}; "
                f"Z {z0:.6g} .. {z1:.6g}"
            )
        self.node_label.setText("Nodes: —")
        self.element_label.setText("Elements: —")
        self.type_label.setText("Type: —")
        self.quality_label.setText("Quality (min / mean / max): —")
        self.status_label.setText("Geometry checks passed" if report.passes_basic_checks
                                  else "Geometry needs attention")

    def set_mesh(self, mesh: MeshData, report: MeshValidationReport) -> None:
        self.node_label.setText(f"Nodes: {mesh.node_count:,}")
        self.element_label.setText(f"Elements: {mesh.element_count:,}")
        self.type_label.setText("Type: TET4")
        if report.minimum_tet_quality is None:
            self.quality_label.setText("Quality (min / mean / max): unavailable")
        else:
            self.quality_label.setText(
                "Quality (min / mean / max): "
                f"{report.minimum_tet_quality:.3f} / "
                f"{report.mean_tet_quality:.3f} / "
                f"{report.maximum_tet_quality:.3f} (0–1)"
            )
        self.status_label.setText(
            f"Mesh generated: size {mesh.element_size:g}, algorithm {mesh.algorithm}"
        )

    def set_status(self, message: str) -> None:
        self.status_label.setText(message)

    def clear(self) -> None:
        self.file_label.setText("No CAD file loaded")
        self.solid_label.setText("Solids: —")
        self.bounds_label.setText("Bounding box: —")
        self.node_label.setText("Nodes: —")
        self.element_label.setText("Elements: —")
        self.type_label.setText("Type: —")
        self.quality_label.setText("Quality (min / mean / max): —")
        self.status_label.setText("Status: waiting")
