"""Unit tests for GeometryChecker's documented measurements and findings."""

from __future__ import annotations

import math

import gmsh
import pytest

from cad.geometry.geometry_checker import GeometryChecker


class SyntheticGeometryReadError(RuntimeError):
    """Distinct Gmsh geometry-query failure used by a propagation test."""


def _mock_geometry(
    monkeypatch: pytest.MonkeyPatch,
    *,
    entities: tuple[tuple[int, int], ...] = ((3, 1),),
    boxes: dict[int, tuple[float, float, float, float, float, float]] | None = None,
    volumes: dict[int, float] | None = None,
    boundaries: dict[int, tuple[tuple[int, int], ...]] | None = None,
    initialized: bool = True,
    models: tuple[str, ...] = ("geometry-test",),
    mass_failure: Exception | None = None,
) -> None:
    boxes = boxes or {1: (0.0, 0.0, 0.0, 2.0, 3.0, 4.0)}
    volumes = volumes or {1: 24.0}
    boundaries = boundaries or {1: tuple((2, tag) for tag in range(1, 7))}

    def get_mass(_dim: int, tag: int) -> float:
        if mass_failure is not None:
            raise mass_failure
        return volumes[tag]

    monkeypatch.setattr(gmsh, "isInitialized", lambda: initialized)
    monkeypatch.setattr(gmsh.model, "list", lambda: list(models))
    monkeypatch.setattr(gmsh.model, "setCurrent", lambda _name: None)
    monkeypatch.setattr(
        gmsh.model,
        "getEntities",
        lambda dim: [entity for entity in entities if entity[0] == dim],
    )
    monkeypatch.setattr(gmsh.model.occ, "getBoundingBox", lambda _dim, tag: boxes[tag])
    monkeypatch.setattr(gmsh.model.occ, "getMass", get_mass)
    monkeypatch.setattr(
        gmsh.model,
        "getBoundary",
        lambda entities_arg, **_kwargs: list(boundaries[entities_arg[0][1]]),
    )


def test_valid_solid_reports_measurements_and_warnings_without_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_geometry(monkeypatch)

    report = GeometryChecker.inspect("geometry-test")

    assert report.passes_basic_checks
    assert report.errors == ()
    assert report.model_name == "geometry-test"
    assert report.solid_count == 1
    solid = report.solids[0]
    assert solid.tag == 1
    assert solid.bounding_box == (0.0, 0.0, 0.0, 2.0, 3.0, 4.0)
    assert solid.volume == pytest.approx(24.0)
    assert solid.boundary_surface_count == 6
    assert report.bounding_box == solid.bounding_box
    assert report.extents == (2.0, 3.0, 4.0)
    assert report.length_unit is None
    assert len(report.warnings) == 2
    assert any("not normalized" in warning for warning in report.warnings)
    assert any("mesh generation" in warning for warning in report.warnings)


@pytest.mark.parametrize("entities", [(), ((2, 1),)], ids=["empty", "surface-only"])
def test_geometry_without_volume_entities_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
    entities: tuple[tuple[int, int], ...],
) -> None:
    _mock_geometry(monkeypatch, entities=entities)

    report = GeometryChecker.inspect("geometry-test")

    assert not report.passes_basic_checks
    assert report.solid_count == 0
    assert report.bounding_box is None
    assert report.extents is None
    assert "The STEP file contains no 3D solid entities." in report.errors
    assert len(report.warnings) == 2


def test_multiple_solids_are_measured_independently_and_bounds_are_combined(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    boxes = {
        1: (0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
        2: (2.0, -1.0, 1.0, 3.0, 2.0, 4.0),
    }
    _mock_geometry(
        monkeypatch,
        entities=((3, 1), (3, 2)),
        boxes=boxes,
        volumes={1: 1.0, 2: 9.0},
        boundaries={
            1: tuple((2, tag) for tag in range(1, 7)),
            2: tuple((2, tag) for tag in range(7, 13)),
        },
    )

    report = GeometryChecker.inspect("geometry-test")

    assert report.passes_basic_checks
    assert [solid.tag for solid in report.solids] == [1, 2]
    assert [solid.volume for solid in report.solids] == [1.0, 9.0]
    assert report.bounding_box == (0.0, -1.0, 0.0, 3.0, 2.0, 4.0)
    assert report.extents == (3.0, 3.0, 4.0)


def test_degenerate_solid_reports_volume_surface_and_extent_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_geometry(
        monkeypatch,
        boxes={1: (0.0, 0.0, 0.0, 0.0, 1.0, 1.0)},
        volumes={1: 0.0},
        boundaries={1: ()},
    )

    report = GeometryChecker.inspect("geometry-test")

    assert not report.passes_basic_checks
    assert any("non-positive" in error for error in report.errors)
    assert any("no boundary surfaces" in error for error in report.errors)
    assert any("zero or invalid extent" in error for error in report.errors)
    assert report.solid_count == 1


def test_non_finite_bounding_box_is_reported_and_excluded_from_solids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_geometry(
        monkeypatch,
        boxes={1: (0.0, 0.0, 0.0, math.inf, 1.0, 1.0)},
    )

    report = GeometryChecker.inspect("geometry-test")

    assert not report.passes_basic_checks
    assert report.solids == ()
    assert report.bounding_box is None
    assert any("non-finite bounding box" in error for error in report.errors)
    assert "The STEP file contains no 3D solid entities." in report.errors


def test_requires_initialized_gmsh_and_loaded_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_geometry(monkeypatch, initialized=False)
    with pytest.raises(RuntimeError, match="Gmsh must be initialized"):
        GeometryChecker.inspect("geometry-test")

    _mock_geometry(monkeypatch, models=())
    with pytest.raises(ValueError, match="is not loaded"):
        GeometryChecker.inspect("geometry-test")


def test_geometry_api_query_errors_propagate_to_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failure = SyntheticGeometryReadError("synthetic mass query failure")
    _mock_geometry(monkeypatch, mass_failure=failure)

    with pytest.raises(SyntheticGeometryReadError, match="synthetic mass query failure") as raised:
        GeometryChecker.inspect("geometry-test")

    assert raised.value is failure
