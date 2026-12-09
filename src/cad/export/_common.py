"""Shared validation, meshio conversion and atomic file output helpers."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cad.meshing.mesh_data import MeshData
from cad.meshing.mesh_validator import MeshValidator


class MeshExportError(RuntimeError):
    """Raised when a mesh cannot be written in the requested interchange format."""


@dataclass(frozen=True, slots=True)
class ExportSummary:
    path: Path
    file_format: str
    node_count: int
    element_count: int


def validated_mesh(mesh: MeshData) -> None:
    report = MeshValidator.validate(mesh)
    if not report.valid:
        raise MeshExportError("Refusing to export invalid mesh: " + "; ".join(report.errors))


def target_path(path: str | Path, extension: str) -> Path:
    result = Path(path).expanduser()
    if result.suffix and result.suffix.casefold() != extension:
        raise MeshExportError(f"Expected a {extension} file name, got {result.name!r}.")
    if not result.suffix:
        result = result.with_suffix(extension)
    result.parent.mkdir(parents=True, exist_ok=True)
    return result.resolve()


def meshio_mesh(mesh: MeshData):
    """Convert Gmsh tags to zero-based row indices required by meshio."""
    import meshio  # imported lazily: only the MSH exporter needs meshio

    order = np.argsort(mesh.node_tags)
    sorted_tags = mesh.node_tags[order]
    connectivity = np.searchsorted(sorted_tags, mesh.tetrahedra)
    return meshio.Mesh(
        points=mesh.node_coordinates[order],
        cells=[("tetra", connectivity)],
    )


def write_text_atomic(path: Path, contents: str) -> None:
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = stream.name
            stream.write(contents)
        os.replace(temporary, path)
    except Exception:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
        raise


def write_meshio_atomic(path: Path, mesh: MeshData, file_format: str) -> None:
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.stem}.", suffix=path.suffix,
            delete=False
        ) as stream:
            temporary = stream.name
        import meshio

        meshio.write(temporary, meshio_mesh(mesh), file_format=file_format)
        os.replace(temporary, path)
    except Exception:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
        raise
