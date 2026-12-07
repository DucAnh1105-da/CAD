"""Gmsh MSH exporter."""

from pathlib import Path

from cad.meshing.mesh_data import MeshData

from ._common import (
    ExportSummary,
    MeshExportError,
    target_path,
    validated_mesh,
    write_meshio_atomic,
)


class MshExporter:
    @staticmethod
    def export(mesh: MeshData, path: str | Path) -> ExportSummary:
        validated_mesh(mesh)
        output = target_path(path, ".msh")
        try:
            write_meshio_atomic(output, mesh, "gmsh")
        except Exception as exc:
            if isinstance(exc, MeshExportError):
                raise
            raise MeshExportError(f"Could not write Gmsh MSH file: {exc}") from exc
        return ExportSummary(output, "Gmsh MSH", mesh.node_count, mesh.element_count)
