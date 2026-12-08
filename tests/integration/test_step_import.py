"""Actual STEP writer/importer tests using Gmsh and OpenCASCADE."""

from __future__ import annotations

import tempfile
import uuid
from collections.abc import Iterator
from pathlib import Path

import gmsh
import numpy as np
import pytest

from cad.geometry.geometry_checker import GeometryChecker
from cad.geometry.step_importer import (
    GeometryImportError,
    ImportedGeometry,
    StepImporter,
)
from cad.meshing.mesh_data import MeshData
from cad.meshing.mesh_generator import MeshGenerator
from cad.meshing.mesh_settings import MeshAlgorithm, MeshSettings
from cad.meshing.mesh_validator import MeshValidator


def _write_box_step(path: Path) -> None:
    """Write a real STEP solid and leave no Gmsh model/session behind."""
    if gmsh.isInitialized():
        raise RuntimeError("The STEP fixture requires an isolated Gmsh session.")
    started_gmsh = False
    model_name = f"step_writer_{uuid.uuid4().hex}"
    try:
        gmsh.initialize([], readConfigFiles=False, run=False, interruptible=False)
        started_gmsh = True
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(model_name)
        gmsh.model.occ.addBox(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    finally:
        if gmsh.isInitialized():
            if model_name in gmsh.model.list():
                gmsh.model.setCurrent(model_name)
                gmsh.model.remove()
            if started_gmsh:
                gmsh.finalize()
        if started_gmsh:
            assert not gmsh.isInitialized(), "STEP writer fixture left Gmsh initialized."


@pytest.fixture
def box_step() -> Iterator[Path]:
    """Create a temporary STEP file and remove it after each integration test."""
    with tempfile.TemporaryDirectory(prefix="cad-step-import-") as directory:
        step_path = Path(directory) / "unit_box.step"
        _write_box_step(step_path)
        assert step_path.is_file()
        assert step_path.stat().st_size > 0
        yield step_path


@pytest.mark.integration
def test_real_step_import_geometry_check_and_tet4_meshing(
    box_step: Path,
) -> None:
    assert not gmsh.isInitialized()
    with StepImporter() as importer:
        geometry = importer.import_step(box_step)

        assert isinstance(geometry, ImportedGeometry)
        assert geometry.source_path == box_step.resolve()
        assert geometry.report.passes_basic_checks, geometry.report.errors
        assert geometry.report.solid_count == 1
        # OCC reports the STEP bounding box with its observed 1e-7 geometric tolerance.
        assert geometry.report.extents == pytest.approx((1.0, 1.0, 1.0), abs=3e-7), (
            geometry.report.extents
        )
        assert geometry.report.solids[0].volume == pytest.approx(1.0, rel=1e-8)
        checked = GeometryChecker.inspect(geometry.model_name)
        assert checked.passes_basic_checks

        mesh, validation = MeshGenerator().generate_with_report(
            geometry,
            MeshSettings(element_size=0.5, algorithm=MeshAlgorithm.DELAUNAY),
        )
        assert isinstance(mesh, MeshData)
        assert mesh.element_type == "TET4"
        assert mesh.node_count > 0
        assert mesh.element_count > 0
        assert np.isfinite(mesh.node_coordinates).all()
        assert np.isin(mesh.tetrahedra, mesh.node_tags).all()
        assert validation.valid, validation.errors
        assert MeshValidator.validate(mesh).valid

    assert not gmsh.isInitialized(), "StepImporter did not finalize its owned Gmsh session."


@pytest.mark.integration
def test_importer_can_reimport_real_step_after_close(box_step: Path) -> None:
    importer = StepImporter()

    first = importer.import_step(box_step)
    assert gmsh.isInitialized()
    importer.close()
    assert not gmsh.isInitialized()

    second = importer.import_step(box_step)
    assert gmsh.isInitialized()
    assert second.model_name != first.model_name
    assert second.report.passes_basic_checks
    importer.close()

    assert not gmsh.isInitialized()


@pytest.mark.integration
def test_two_real_imports_keep_models_isolated_in_external_gmsh_session(
    box_step: Path,
) -> None:
    if gmsh.isInitialized():
        raise RuntimeError("This isolation test expects an uninitialized Gmsh session.")
    gmsh.initialize([], readConfigFiles=False, run=False, interruptible=False)
    first_importer, second_importer = StepImporter(), StepImporter()
    try:
        first = first_importer.import_step(box_step)
        second = second_importer.import_step(box_step)
        assert first.model_name != second.model_name
        assert {first.model_name, second.model_name}.issubset(set(gmsh.model.list()))

        first_importer.close()
        assert gmsh.isInitialized()
        assert first.model_name not in gmsh.model.list()
        assert second.model_name in gmsh.model.list()

        second_importer.close()
        assert gmsh.isInitialized()
        assert first.model_name not in gmsh.model.list()
        assert second.model_name not in gmsh.model.list()
    finally:
        first_importer.close()
        second_importer.close()
        if gmsh.isInitialized():
            gmsh.finalize()
    assert not gmsh.isInitialized(), "External Gmsh test session was not finalized."


@pytest.mark.integration
def test_invalid_real_step_file_raises_and_cleans_owned_session() -> None:
    assert not gmsh.isInitialized()
    with tempfile.TemporaryDirectory(prefix="cad-invalid-step-") as directory:
        invalid_step = Path(directory) / "invalid.step"
        invalid_step.write_text("This is not a STEP exchange file.", encoding="ascii")

        importer = StepImporter()
        with pytest.raises(GeometryImportError, match="Failed to import STEP file"):
            importer.import_step(invalid_step)

        assert importer.active_model_name is None
        assert not gmsh.isInitialized(), "Failed STEP import leaked its owned Gmsh session."
