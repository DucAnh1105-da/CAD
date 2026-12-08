"""Unit tests for MeshGenerator's validation and error-handling contract."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import gmsh
import numpy as np
import pytest

from cad.geometry.geometry_checker import GeometryCheckReport
from cad.geometry.step_importer import ImportedGeometry
from cad.meshing.mesh_data import MeshData
from cad.meshing.mesh_generator import MeshGenerationError, MeshGenerator
from cad.meshing.mesh_settings import MeshAlgorithm, MeshSettings
from cad.meshing.mesh_validator import MeshValidationReport


class SyntheticGmshFailure(Exception):
    """Distinct failure injected to exercise Gmsh error wrapping."""


def _geometry(
    *,
    model_name: str = "unit-test-model",
    volume_tags: tuple[int, ...] = (1,),
    passes_basic_checks: bool = True,
    errors: tuple[str, ...] = (),
) -> ImportedGeometry:
    report = GeometryCheckReport(
        model_name=model_name,
        solids=(),
        bounding_box=(0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
        extents=(1.0, 1.0, 1.0),
        passes_basic_checks=passes_basic_checks,
        errors=errors,
        warnings=(),
    )
    return ImportedGeometry(
        source_path=Path("synthetic_geometry.step"),
        model_name=model_name,
        volume_tags=volume_tags,
        report=report,
    )


def _mock_gmsh_model(
    monkeypatch: pytest.MonkeyPatch,
    *,
    models: tuple[str, ...] = ("unit-test-model",),
    entities: tuple[tuple[int, int], ...] = ((3, 1),),
) -> None:
    monkeypatch.setattr(gmsh, "isInitialized", lambda: True)
    monkeypatch.setattr(gmsh.model, "list", lambda: list(models))
    monkeypatch.setattr(gmsh.model, "setCurrent", lambda _model_name: None)
    monkeypatch.setattr(
        gmsh.model,
        "getEntities",
        lambda dim: [entity for entity in entities if entity[0] == dim],
    )


def _valid_mesh() -> MeshData:
    return MeshData(
        model_name="unit-test-model",
        node_tags=np.array([1, 2, 3, 4]),
        node_coordinates=np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        ),
        element_tags=np.array([1]),
        tetrahedra=np.array([[1, 2, 3, 4]]),
        element_size=0.5,
        algorithm=MeshAlgorithm.DELAUNAY.label,
    )


def _mock_extraction_calls(
    monkeypatch: pytest.MonkeyPatch,
    *,
    node_tags: np.ndarray | None = None,
    coordinates: np.ndarray | None = None,
    element_types: tuple[int, ...] = (4,),
    element_tags: tuple[np.ndarray, ...] | None = None,
    connectivity: tuple[np.ndarray, ...] | None = None,
    properties: dict[int, tuple[object, ...]] | None = None,
) -> None:
    _mock_gmsh_model(monkeypatch)
    monkeypatch.setattr(gmsh.option, "setNumber", lambda *_args: None)
    monkeypatch.setattr(gmsh.model.mesh, "clear", lambda: None)
    monkeypatch.setattr(gmsh.model.mesh, "generate", lambda _dim: None)
    default_nodes = np.array([1, 2, 3, 4], dtype=np.int64)
    default_coordinates = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    monkeypatch.setattr(
        gmsh.model.mesh,
        "getNodes",
        lambda: (
            default_nodes if node_tags is None else node_tags,
            default_coordinates if coordinates is None else coordinates,
            np.empty(0, dtype=np.float64),
        ),
    )
    monkeypatch.setattr(
        gmsh.model.mesh,
        "getElements",
        lambda _dim: (
            list(element_types),
            list(element_tags if element_tags is not None else (np.array([1]),)),
            list(
                connectivity
                if connectivity is not None
                else (np.array([1, 2, 3, 4]),)
            ),
        ),
    )
    element_properties = properties or {
        4: ("Tetrahedron 4", 3, 1, 4, (), 4),
        11: ("Tetrahedron 10", 3, 2, 10, (), 10),
    }
    monkeypatch.setattr(
        gmsh.model.mesh,
        "getElementProperties",
        lambda element_type: element_properties[element_type],
    )


def test_rejects_geometry_that_failed_basic_checks() -> None:
    geometry = _geometry(passes_basic_checks=False, errors=("invalid solid",))

    with pytest.raises(MeshGenerationError, match="Geometry failed basic checks: invalid solid"):
        MeshGenerator().generate_with_report(geometry, MeshSettings(element_size=0.5))


def test_rejects_uninitialized_gmsh_before_looking_up_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gmsh, "isInitialized", lambda: False)
    model_list = Mock(side_effect=AssertionError("model list must not be queried"))
    monkeypatch.setattr(gmsh.model, "list", model_list)

    with pytest.raises(MeshGenerationError, match="Gmsh is not initialized"):
        MeshGenerator().generate_with_report(_geometry(), MeshSettings(element_size=0.5))

    model_list.assert_not_called()


def test_rejects_geometry_model_missing_from_gmsh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_gmsh_model(monkeypatch, models=())

    with pytest.raises(MeshGenerationError, match="model 'unit-test-model' is not loaded"):
        MeshGenerator().generate_with_report(_geometry(), MeshSettings(element_size=0.5))


def test_rejects_geometry_without_available_volume_entities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_gmsh_model(monkeypatch, entities=())

    with pytest.raises(MeshGenerationError, match="no available solid volumes"):
        MeshGenerator().generate_with_report(_geometry(), MeshSettings(element_size=0.5))


@pytest.mark.parametrize(
    "settings_arguments",
    [
        {"element_size": 0.0},
        {"element_size": 0.5, "algorithm": 99},
        {"element_size": 0.5, "element_order": 2},
    ],
    ids=["nonpositive-size", "unsupported-algorithm", "nonlinear-order"],
)
def test_mesh_settings_reject_invalid_generator_inputs(
    settings_arguments: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        MeshSettings(**settings_arguments)


def test_wraps_gmsh_generation_failure_and_leaves_session_lifecycle_to_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_gmsh_model(monkeypatch)
    monkeypatch.setattr(gmsh.option, "setNumber", lambda *_args: None)
    monkeypatch.setattr(gmsh.model.mesh, "clear", lambda: None)

    def fail_generation(_dimension: int) -> None:
        raise SyntheticGmshFailure("synthetic Gmsh failure")

    monkeypatch.setattr(gmsh.model.mesh, "generate", fail_generation)
    finalize = Mock()
    monkeypatch.setattr(gmsh, "finalize", finalize)

    with pytest.raises(MeshGenerationError, match="Gmsh failed to generate a 3D mesh") as raised:
        MeshGenerator().generate_with_report(_geometry(), MeshSettings(element_size=0.5))

    assert isinstance(raised.value.__cause__, SyntheticGmshFailure)
    assert "synthetic Gmsh failure" in str(raised.value.__cause__)
    assert gmsh.isInitialized()
    assert "unit-test-model" in gmsh.model.list()
    finalize.assert_not_called()


def test_rejects_mesh_that_fails_mesh_validator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_gmsh_model(monkeypatch)
    monkeypatch.setattr(gmsh.option, "setNumber", lambda *_args: None)
    monkeypatch.setattr(gmsh.model.mesh, "clear", lambda: None)
    monkeypatch.setattr(gmsh.model.mesh, "generate", lambda _dimension: None)
    empty_mesh = MeshData(
        model_name="unit-test-model",
        node_tags=np.empty(0, dtype=np.int64),
        node_coordinates=np.empty((0, 3), dtype=np.float64),
        element_tags=np.empty(0, dtype=np.int64),
        tetrahedra=np.empty((0, 4), dtype=np.int64),
        element_size=0.5,
        algorithm=MeshAlgorithm.DELAUNAY.label,
    )
    monkeypatch.setattr(MeshGenerator, "_extract", lambda *_args: empty_mesh)

    with pytest.raises(MeshGenerationError, match="Generated mesh failed validation") as raised:
        MeshGenerator().generate_with_report(_geometry(), MeshSettings(element_size=0.5))

    assert "Mesh has no nodes." in str(raised.value)
    assert "Mesh has no tetrahedral elements." in str(raised.value)


def test_generate_preserves_meshdata_return_api(monkeypatch: pytest.MonkeyPatch) -> None:
    expected_mesh = _valid_mesh()
    expected_report = MeshValidationReport(
        valid=True,
        errors=(),
        node_count=4,
        element_count=1,
        minimum_tet_volume=1.0 / 6.0,
        maximum_tet_volume=1.0 / 6.0,
        minimum_tet_quality=0.8399473665965821,
        mean_tet_quality=0.8399473665965821,
        maximum_tet_quality=0.8399473665965821,
    )
    generate_with_report = Mock(return_value=(expected_mesh, expected_report))
    monkeypatch.setattr(MeshGenerator, "generate_with_report", generate_with_report)

    result = MeshGenerator().generate(_geometry(), MeshSettings(element_size=0.5))

    assert isinstance(result, MeshData)
    assert result is expected_mesh
    generate_with_report.assert_called_once()


def test_extract_rejects_unsupported_gmsh_element_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_extraction_calls(
        monkeypatch,
        node_tags=np.arange(1, 11, dtype=np.int64),
        coordinates=np.zeros((10, 3), dtype=np.float64),
        element_types=(11,),
        element_tags=(np.array([1]),),
        connectivity=(np.arange(1, 11, dtype=np.int64),),
    )

    with pytest.raises(MeshGenerationError, match="Expected TET4 only.*Tetrahedron 10"):
        MeshGenerator().generate_with_report(_geometry(), MeshSettings(0.5))


def test_extract_rejects_no_volume_elements(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_extraction_calls(
        monkeypatch,
        element_types=(),
        element_tags=(),
        connectivity=(),
    )

    with pytest.raises(MeshGenerationError, match="Gmsh produced no TET4 volume elements"):
        MeshGenerator().generate_with_report(_geometry(), MeshSettings(0.5))


def test_extract_wraps_malformed_element_connectivity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_extraction_calls(
        monkeypatch,
        element_tags=(np.array([1]),),
        connectivity=(np.array([1, 2, 3]),),
    )

    with pytest.raises(MeshGenerationError, match="Gmsh failed to generate a 3D mesh") as raised:
        MeshGenerator().generate_with_report(_geometry(), MeshSettings(0.5))

    assert isinstance(raised.value.__cause__, ValueError)


def test_extract_rejects_missing_element_connectivity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_extraction_calls(
        monkeypatch,
        element_tags=(np.array([1]),),
        connectivity=(np.empty(0, dtype=np.int64),),
    )

    with pytest.raises(MeshGenerationError, match="Generated mesh failed validation") as raised:
        MeshGenerator().generate_with_report(_geometry(), MeshSettings(0.5))

    assert "Element tag and connectivity counts do not match." in str(raised.value)


def test_extract_rejects_node_tags_without_coordinates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_extraction_calls(
        monkeypatch,
        node_tags=np.array([1, 2, 3, 4], dtype=np.int64),
        coordinates=np.empty(0, dtype=np.float64),
    )

    with pytest.raises(MeshGenerationError, match="Generated mesh failed validation") as raised:
        MeshGenerator().generate_with_report(_geometry(), MeshSettings(0.5))

    assert "Node tag and coordinate counts do not match." in str(raised.value)
