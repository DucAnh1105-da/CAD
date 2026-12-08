"""Independent test data and readers for exporter round-trip checks."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import meshio
import numpy as np

from cad.meshing.mesh_data import MeshData


@dataclass(frozen=True)
class RecoveredMesh:
    node_ids: np.ndarray
    points: np.ndarray
    element_ids: np.ndarray
    connectivity: np.ndarray
    element_type: str
    ids_preserved: bool = True


def make_mesh() -> MeshData:
    """Two deterministic TET4s with sparse, non-monotonic source IDs."""
    return MeshData(
        model_name="export-test",
        node_tags=np.array([101, 7, 42, 19, 205, 12, 81, 33], dtype=np.int64),
        node_coordinates=np.array(
            [
                [0.123456789012345, -1.23456789012345, 3.14159265358979],
                [1.123456789012345, -1.23456789012345, 3.14159265358979],
                [0.123456789012345, -0.23456789012345, 3.14159265358979],
                [0.123456789012345, -1.23456789012345, 4.14159265358979],
                [4.123456789012345, -1.23456789012345, 3.14159265358979],
                [5.123456789012345, -1.23456789012345, 3.14159265358979],
                [4.123456789012345, -0.23456789012345, 3.14159265358979],
                [4.123456789012345, -1.23456789012345, 4.14159265358979],
            ],
            dtype=np.float64,
        ),
        element_tags=np.array([9005, 44], dtype=np.int64),
        tetrahedra=np.array(
            [[101, 7, 42, 19], [205, 12, 81, 33]],
            dtype=np.int64,
        ),
        element_size=0.25,
        algorithm="Delaunay",
    )


def make_empty_mesh() -> MeshData:
    return MeshData(
        model_name="export-test",
        node_tags=np.empty(0, dtype=np.int64),
        node_coordinates=np.empty((0, 3), dtype=np.float64),
        element_tags=np.empty(0, dtype=np.int64),
        tetrahedra=np.empty((0, 4), dtype=np.int64),
        element_size=0.25,
        algorithm="Delaunay",
    )


def make_invalid_connectivity_mesh() -> MeshData:
    mesh = make_mesh()
    invalid_tets = mesh.tetrahedra.copy()
    invalid_tets[0, 0] = 999_999
    return MeshData(
        model_name=mesh.model_name,
        node_tags=mesh.node_tags,
        node_coordinates=mesh.node_coordinates,
        element_tags=mesh.element_tags,
        tetrahedra=invalid_tets,
        element_size=mesh.element_size,
        algorithm=mesh.algorithm,
    )


def read_bdf(path: Path) -> RecoveredMesh:
    """Parse the exporter's comma-separated GRID and CTETRA records independently."""
    node_ids: list[int] = []
    points: list[list[float]] = []
    element_ids: list[int] = []
    connectivity: list[list[int]] = []
    with path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.reader(stream):
            if not row:
                continue
            keyword = row[0].strip().upper()
            if keyword == "GRID":
                node_ids.append(int(row[1]))
                points.append([float(row[3]), float(row[4]), float(row[5])])
            elif keyword == "CTETRA":
                element_ids.append(int(row[1]))
                connectivity.append([int(value) for value in row[3:7]])
    return RecoveredMesh(
        np.asarray(node_ids, dtype=np.int64),
        np.asarray(points, dtype=np.float64).reshape((-1, 3)),
        np.asarray(element_ids, dtype=np.int64),
        np.asarray(connectivity, dtype=np.int64).reshape((-1, 4)),
        "CTETRA",
    )


def read_inp(path: Path) -> RecoveredMesh:
    """Parse Abaqus *Node and C3D4 *Element records independently."""
    node_ids: list[int] = []
    points: list[list[float]] = []
    element_ids: list[int] = []
    connectivity: list[list[int]] = []
    section: str | None = None
    element_type: str | None = None
    with path.open("r", encoding="utf-8", newline="") as stream:
        for raw_line in stream:
            line = raw_line.strip()
            if not line or line.startswith("**"):
                continue
            if line.startswith("*"):
                upper = line.upper()
                if upper.startswith("*NODE"):
                    section = "nodes"
                elif upper.startswith("*ELEMENT"):
                    section = "elements"
                    element_type = next(
                        part.split("=", 1)[1].strip().upper()
                        for part in line.split(",")
                        if part.strip().upper().startswith("TYPE=")
                    )
                else:
                    section = None
                continue
            values = next(csv.reader([line]))
            if section == "nodes":
                node_ids.append(int(values[0]))
                points.append([float(value) for value in values[1:4]])
            elif section == "elements":
                element_ids.append(int(values[0]))
                connectivity.append([int(value) for value in values[1:5]])
    return RecoveredMesh(
        np.asarray(node_ids, dtype=np.int64),
        np.asarray(points, dtype=np.float64).reshape((-1, 3)),
        np.asarray(element_ids, dtype=np.int64),
        np.asarray(connectivity, dtype=np.int64).reshape((-1, 4)),
        element_type or "",
    )


def read_cdb(path: Path) -> RecoveredMesh:
    """Read NBLOCK/EBLOCK using the fixed-width record layout in the output file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    node_header = next(index for index, line in enumerate(lines) if line.startswith("NBLOCK,"))
    node_count = int(lines[node_header].split(",")[4])
    node_records = lines[node_header + 2:node_header + 2 + node_count]
    node_ids: list[int] = []
    points: list[list[float]] = []
    for record in node_records:
        fields = [record[index:index + 9] for index in range(0, 27, 9)]
        values = [record[index:index + 21] for index in range(27, 90, 21)]
        node_ids.append(int(fields[0]))
        points.append([float(value) for value in values])

    element_header = next(index for index, line in enumerate(lines) if line.startswith("EBLOCK,"))
    element_count = int(lines[element_header].split(",")[4])
    element_records = lines[element_header + 2:element_header + 2 + element_count]
    element_ids: list[int] = []
    connectivity: list[list[int]] = []
    for record in element_records:
        fields = [int(record[index:index + 9]) for index in range(0, 19 * 9, 9)]
        assert fields[8] == 4
        element_ids.append(fields[10])
        connectivity.append(fields[11:15])

    element_code = next(
        int(line.split(",")[2]) for line in lines if line.startswith("ET,")
    )
    return RecoveredMesh(
        np.asarray(node_ids, dtype=np.int64),
        np.asarray(points, dtype=np.float64).reshape((-1, 3)),
        np.asarray(element_ids, dtype=np.int64),
        np.asarray(connectivity, dtype=np.int64).reshape((-1, 4)),
        {285: "SOLID285"}.get(element_code, f"ET{element_code}"),
    )


def read_msh(path: Path) -> RecoveredMesh:
    """Read MSH independently through meshio; MSH IDs are normalized by this exporter."""
    recovered = meshio.read(path)
    return recovered_from_meshio(recovered)


def recovered_from_meshio(recovered: meshio.Mesh) -> RecoveredMesh:
    """Represent a meshio read-back for coordinate-based comparison."""
    tetrahedra = recovered.cells_dict["tetra"]
    return RecoveredMesh(
        np.arange(len(recovered.points), dtype=np.int64),
        np.asarray(recovered.points, dtype=np.float64),
        np.arange(len(tetrahedra), dtype=np.int64),
        np.asarray(tetrahedra, dtype=np.int64),
        "tetra",
        ids_preserved=False,
    )


def assert_recovered_matches(
    mesh: MeshData,
    recovered: RecoveredMesh,
    *,
    coordinate_atol: float,
) -> None:
    assert recovered.points.shape == (mesh.node_count, 3)
    assert recovered.connectivity.shape == (mesh.element_count, 4)
    assert len(recovered.node_ids) == mesh.node_count
    assert len(recovered.element_ids) == mesh.element_count

    if recovered.ids_preserved:
        np.testing.assert_array_equal(recovered.node_ids, mesh.node_tags)
        np.testing.assert_array_equal(recovered.element_ids, mesh.element_tags)
        np.testing.assert_allclose(
            recovered.points, mesh.node_coordinates, rtol=0.0, atol=coordinate_atol
        )
        np.testing.assert_array_equal(recovered.connectivity, mesh.tetrahedra)
        return

    expected_points = mesh.node_coordinates[
        np.lexsort((mesh.node_coordinates[:, 2], mesh.node_coordinates[:, 1], mesh.node_coordinates[:, 0]))
    ]
    recovered_points = recovered.points[
        np.lexsort((recovered.points[:, 2], recovered.points[:, 1], recovered.points[:, 0]))
    ]
    np.testing.assert_allclose(
        recovered_points, expected_points, rtol=0.0, atol=coordinate_atol
    )

    original_coordinates = dict(zip(mesh.node_tags.tolist(), mesh.node_coordinates))
    recovered_tets = [recovered.points[row] for row in recovered.connectivity]
    expected_tets = [
        np.asarray([original_coordinates[int(tag)] for tag in row])
        for row in mesh.tetrahedra
    ]
    canonical_recovered = _canonical_tetrahedra(recovered_tets)
    canonical_expected = _canonical_tetrahedra(expected_tets)
    np.testing.assert_allclose(
        canonical_recovered, canonical_expected, rtol=0.0, atol=coordinate_atol
    )


def _canonical_tetrahedra(tetrahedra: list[np.ndarray]) -> np.ndarray:
    node_sorted = []
    for points in tetrahedra:
        order = np.lexsort((points[:, 2], points[:, 1], points[:, 0]))
        node_sorted.append(points[order].reshape(-1))
    rows = np.asarray(node_sorted, dtype=np.float64)
    element_order = np.lexsort(tuple(rows[:, column] for column in range(rows.shape[1] - 1, -1, -1)))
    return rows[element_order]


def canonical_element_type(element_type: str) -> str:
    mapping = {
        "CTETRA": "linear tetrahedron, 4 nodes",
        "SOLID285": "linear tetrahedron, 4 nodes",
        "C3D4": "linear tetrahedron, 4 nodes",
        "tetra": "linear tetrahedron, 4 nodes",
    }
    return mapping[element_type]
