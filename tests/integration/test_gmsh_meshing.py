"""Integration tests that exercise the real Gmsh/OpenCASCADE mesher."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from pathlib import Path

import gmsh
import numpy as np
import pytest

from cad.geometry.geometry_checker import GeometryChecker
from cad.geometry.step_importer import ImportedGeometry
from cad.meshing.mesh_data import MeshData
from cad.meshing.mesh_generator import MeshGenerator
from cad.meshing.mesh_settings import MeshAlgorithm, MeshSettings
from cad.meshing.mesh_validator import MeshValidationReport, MeshValidator


@pytest.fixture
def gmsh_box_geometry() -> Iterator[ImportedGeometry]:
    """Create one OCC box and always remove its model and owned Gmsh session."""
    started_gmsh = False
    model_name = f"pytest_box_{uuid.uuid4().hex}"
    try:
        if not gmsh.isInitialized():
            gmsh.initialize([], readConfigFiles=False, run=False, interruptible=False)
            started_gmsh = True
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(model_name)
        gmsh.model.occ.addBox(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        gmsh.model.occ.synchronize()
        report = GeometryChecker.inspect(model_name)
        assert report.passes_basic_checks, report.errors
        assert report.solid_count == 1
        geometry = ImportedGeometry(
            source_path=Path("programmatic_unit_box.step"),
            model_name=model_name,
            volume_tags=tuple(solid.tag for solid in report.solids),
            report=report,
        )
        yield geometry
    finally:
        if gmsh.isInitialized():
            if model_name in gmsh.model.list():
                gmsh.model.setCurrent(model_name)
                gmsh.model.remove()
            if started_gmsh:
                gmsh.finalize()
        if started_gmsh:
            assert not gmsh.isInitialized(), "Test fixture left Gmsh initialized."
        elif gmsh.isInitialized():
            assert model_name not in gmsh.model.list(), "Test fixture left its model loaded."


@pytest.mark.integration
def test_gmsh_box_generates_valid_tet4_mesh_and_quality_report(
    gmsh_box_geometry: ImportedGeometry,
) -> None:
    settings = MeshSettings(element_size=0.4, algorithm=MeshAlgorithm.DELAUNAY)

    mesh, report = MeshGenerator().generate_with_report(gmsh_box_geometry, settings)

    assert isinstance(mesh, MeshData)
    assert isinstance(report, MeshValidationReport)
    assert mesh.model_name == gmsh_box_geometry.model_name
    assert mesh.element_type == "TET4"
    assert mesh.algorithm == MeshAlgorithm.DELAUNAY.label
    assert mesh.element_size == pytest.approx(settings.element_size)
    assert mesh.node_count > 0
    assert mesh.element_count > 0
    assert mesh.node_coordinates.shape == (mesh.node_count, 3)
    assert mesh.tetrahedra.shape == (mesh.element_count, 4)
    assert np.isfinite(mesh.node_coordinates).all()
    assert np.all(mesh.node_tags > 0)
    assert np.all(mesh.element_tags > 0)
    assert np.unique(mesh.element_tags).size == mesh.element_count
    assert np.isin(mesh.tetrahedra, mesh.node_tags).all()

    validated = MeshValidator.validate(mesh)
    assert report.valid, report.errors
    assert validated.valid, validated.errors
    assert report.minimum_tet_quality is not None
    assert report.mean_tet_quality is not None
    assert report.maximum_tet_quality is not None
    assert 0.0 < report.minimum_tet_quality <= report.mean_tet_quality
    assert report.mean_tet_quality <= report.maximum_tet_quality <= 1.0 + 1e-12
    assert gmsh.isInitialized()
    assert gmsh_box_geometry.model_name in gmsh.model.list()


@pytest.mark.integration
def test_generate_api_returns_meshdata_from_real_gmsh(
    gmsh_box_geometry: ImportedGeometry,
) -> None:
    mesh = MeshGenerator().generate(
        gmsh_box_geometry,
        MeshSettings(element_size=0.5, algorithm=MeshAlgorithm.DELAUNAY),
    )

    assert isinstance(mesh, MeshData)
    assert mesh.node_count > 0
    assert mesh.element_count > 0
    assert mesh.element_type == "TET4"
    report = MeshValidator.validate(mesh)
    assert report.valid, report.errors
    assert report.minimum_tet_quality is not None
    assert report.mean_tet_quality is not None
    assert report.maximum_tet_quality is not None
    assert gmsh_box_geometry.model_name in gmsh.model.list()
