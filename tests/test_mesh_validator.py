"""Behavioral tests for structural and geometric TET4 mesh validation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cad.meshing.mesh_data import MeshData
from cad.meshing.mesh_validator import MeshValidator


def _regular_tetrahedron_coordinates(scale: float = 1.0) -> np.ndarray:
    """Coordinates for a side-length ``scale`` regular tetrahedron."""
    return scale * np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, math.sqrt(3.0) / 2.0, 0.0],
            [0.5, math.sqrt(3.0) / 6.0, math.sqrt(2.0 / 3.0)],
        ],
        dtype=np.float64,
    )


def _mesh(
    *,
    node_tags: np.ndarray | None = None,
    node_coordinates: np.ndarray | None = None,
    element_tags: np.ndarray | None = None,
    tetrahedra: np.ndarray | None = None,
    element_size: float = 1.0,
) -> MeshData:
    """Build a small TET4 fixture while allowing malformed public inputs."""
    if node_tags is None:
        node_tags = np.array([101, 17, 88, 42], dtype=np.int64)
    if node_coordinates is None:
        node_coordinates = _regular_tetrahedron_coordinates()
    if element_tags is None:
        element_tags = np.array([7], dtype=np.int64)
    if tetrahedra is None:
        tetrahedra = np.array([[101, 17, 88, 42]], dtype=np.int64)
    return MeshData(
        model_name="validator-test",
        node_tags=node_tags,
        node_coordinates=node_coordinates,
        element_tags=element_tags,
        tetrahedra=tetrahedra,
        element_size=element_size,
        algorithm="Delaunay",
    )


def test_regular_tetrahedron_has_expected_volume_and_quality_summary() -> None:
    report = MeshValidator.validate(_mesh())

    assert report.valid, report.errors
    assert report.node_count == 4
    assert report.element_count == 1
    np.testing.assert_allclose(
        [report.minimum_tet_volume, report.maximum_tet_volume],
        [1.0 / (6.0 * math.sqrt(2.0))] * 2,
        rtol=1e-12,
        atol=0.0,
    )
    np.testing.assert_allclose(
        [report.minimum_tet_quality, report.mean_tet_quality, report.maximum_tet_quality],
        [1.0, 1.0, 1.0],
        rtol=1e-12,
        atol=1e-12,
    )


def test_quality_report_aggregates_multiple_tetrahedra() -> None:
    regular = _regular_tetrahedron_coordinates()
    stretched = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.5]],
        dtype=np.float64,
    ) + np.array([3.0, 0.0, 0.0])
    tags = np.array([101, 17, 88, 42, 201, 117, 188, 142], dtype=np.int64)
    mesh = _mesh(
        node_tags=tags,
        node_coordinates=np.vstack((regular, stretched)),
        element_tags=np.array([7, 9]),
        tetrahedra=np.array([[101, 17, 88, 42], [201, 117, 188, 142]]),
    )

    report = MeshValidator.validate(mesh)
    stretched_quality = 12.0 * (0.5 ** (2.0 / 3.0)) / 15.75

    assert report.valid, report.errors
    assert report.minimum_tet_quality == pytest.approx(stretched_quality, rel=1e-12)
    assert report.mean_tet_quality == pytest.approx((1.0 + stretched_quality) / 2.0, rel=1e-12)
    assert report.maximum_tet_quality == pytest.approx(1.0, rel=1e-12)


def test_reversed_tetrahedron_orientation_remains_valid() -> None:
    reversed_connectivity = np.array([[101, 17, 42, 88]], dtype=np.int64)

    report = MeshValidator.validate(_mesh(tetrahedra=reversed_connectivity))

    assert report.valid, report.errors
    assert report.minimum_tet_volume == pytest.approx(1.0 / (6.0 * math.sqrt(2.0)))
    assert report.minimum_tet_quality == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("coordinates", "expected_error"),
    [
        (
            np.array(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]
            ),
            "zero-volume or near-degenerate",
        ),
        (
            np.array(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.25, 0.25, 1e-16]]
            ),
            "zero-volume or near-degenerate",
        ),
    ],
    ids=["coplanar-zero-volume", "near-degenerate-height"],
)
def test_zero_or_near_zero_volume_tetrahedra_are_invalid(
    coordinates: np.ndarray, expected_error: str
) -> None:
    report = MeshValidator.validate(_mesh(node_coordinates=coordinates))

    assert not report.valid
    assert any(expected_error in error for error in report.errors)
    assert report.minimum_tet_volume is not None
    assert report.minimum_tet_quality is not None


def test_tetrahedron_with_repeated_node_reference_is_invalid() -> None:
    report = MeshValidator.validate(
        _mesh(tetrahedra=np.array([[101, 17, 88, 88]], dtype=np.int64))
    )

    assert not report.valid
    assert "A tetrahedron repeats a node tag." in report.errors


def test_tetrahedron_referencing_missing_node_is_invalid() -> None:
    report = MeshValidator.validate(
        _mesh(tetrahedra=np.array([[101, 17, 88, 999]], dtype=np.int64))
    )

    assert not report.valid
    assert "Connectivity references node tags absent from the node table." in report.errors
    assert report.minimum_tet_volume is None
    assert report.minimum_tet_quality is None


@pytest.mark.parametrize("non_finite", [np.nan, np.inf, -np.inf], ids=["nan", "pos-inf", "neg-inf"])
def test_non_finite_node_coordinates_are_invalid(non_finite: float) -> None:
    coordinates = _regular_tetrahedron_coordinates()
    coordinates[0, 0] = non_finite

    report = MeshValidator.validate(_mesh(node_coordinates=coordinates))

    assert not report.valid
    assert "Node coordinates contain NaN or infinite values." in report.errors
    assert report.minimum_tet_volume is None
    assert report.minimum_tet_quality is None


def test_empty_mesh_reports_missing_nodes_and_elements() -> None:
    empty_mesh = _mesh(
        node_tags=np.empty(0, dtype=np.int64),
        node_coordinates=np.empty((0, 3), dtype=np.float64),
        element_tags=np.empty(0, dtype=np.int64),
        tetrahedra=np.empty((0, 4), dtype=np.int64),
    )

    report = MeshValidator.validate(empty_mesh)

    assert not report.valid
    assert "Mesh has no nodes." in report.errors
    assert "Mesh has no tetrahedral elements." in report.errors
    assert report.node_count == 0
    assert report.element_count == 0
    assert report.minimum_tet_volume is None
    assert report.minimum_tet_quality is None


def test_duplicate_node_tags_are_invalid() -> None:
    report = MeshValidator.validate(
        _mesh(node_tags=np.array([101, 17, 88, 88], dtype=np.int64))
    )

    assert not report.valid
    assert "Node tags must be unique." in report.errors


def test_duplicate_element_tags_are_invalid() -> None:
    coordinates = np.vstack(
        (_regular_tetrahedron_coordinates(), _regular_tetrahedron_coordinates() + [3.0, 0.0, 0.0])
    )
    tags = np.array([101, 17, 88, 42, 201, 117, 188, 142], dtype=np.int64)
    report = MeshValidator.validate(
        _mesh(
            node_tags=tags,
            node_coordinates=coordinates,
            element_tags=np.array([7, 7], dtype=np.int64),
            tetrahedra=np.array([[101, 17, 88, 42], [201, 117, 188, 142]]),
        )
    )

    assert not report.valid
    assert "Element tags must be unique." in report.errors


@pytest.mark.parametrize(
    ("overrides", "expected_error"),
    [
        (
            {"node_tags": np.array([[101, 17, 88, 42]])},
            "Node arrays must have shapes (N,) and (N, 3).",
        ),
        (
            {"node_coordinates": np.ones((4, 2))},
            "Node arrays must have shapes (N,) and (N, 3).",
        ),
        (
            {"element_tags": np.array([[7]])},
            "Element arrays must have shapes (E,) and (E, 4) for TET4.",
        ),
        (
            {"tetrahedra": np.array([101, 17, 88, 42])},
            "Element arrays must have shapes (E,) and (E, 4) for TET4.",
        ),
        ({"node_tags": np.array([101, 17, 88])}, "Node tag and coordinate counts do not match."),
        ({"element_tags": np.array([7, 8])}, "Element tag and connectivity counts do not match."),
    ],
    ids=[
        "node-tags-dimension",
        "coordinate-width",
        "element-tags-dimension",
        "connectivity-dimension",
        "node-count-mismatch",
        "element-count-mismatch",
    ],
)
def test_malformed_mesh_arrays_are_reported(
    overrides: dict[str, np.ndarray], expected_error: str
) -> None:
    report = MeshValidator.validate(_mesh(**overrides))

    assert not report.valid
    assert expected_error in report.errors


@pytest.mark.parametrize("scale", [1e-90, 1e-9, 1.0, 1e9, 1e90])
def test_regular_tetrahedron_quality_is_scale_invariant(scale: float) -> None:
    report = MeshValidator.validate(
        _mesh(
            node_coordinates=_regular_tetrahedron_coordinates(scale),
            element_size=scale,
        )
    )

    assert report.valid, report.errors
    assert report.minimum_tet_quality == pytest.approx(1.0, rel=1e-11, abs=1e-12)
    assert report.mean_tet_quality == pytest.approx(1.0, rel=1e-11, abs=1e-12)
    assert report.maximum_tet_quality == pytest.approx(1.0, rel=1e-11, abs=1e-12)
    np.testing.assert_allclose(
        report.minimum_tet_volume,
        scale**3 / (6.0 * math.sqrt(2.0)),
        rtol=1e-11,
        atol=0.0,
    )


@pytest.mark.parametrize(
    ("mesh", "expected_error"),
    [
        (_mesh(node_tags=np.array([0, 17, 88, 42])), "Node tags must be positive."),
        (_mesh(element_tags=np.array([-7])), "Element tags must be positive."),
        (_mesh(element_size=0.0), "Recorded element size must be finite and positive."),
        (_mesh(element_size=float("nan")), "Recorded element size must be finite and positive."),
    ],
    ids=["nonpositive-node-tag", "nonpositive-element-tag", "zero-size", "nan-size"],
)
def test_invalid_mesh_metadata_is_reported(mesh: MeshData, expected_error: str) -> None:
    report = MeshValidator.validate(mesh)

    assert not report.valid
    assert expected_error in report.errors
