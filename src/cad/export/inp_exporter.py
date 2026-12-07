"""Abaqus input-deck exporter."""

from pathlib import Path

from cad.meshing.mesh_data import MeshData

from ._common import (
    ExportSummary,
    MeshExportError,
    target_path,
    validated_mesh,
    write_text_atomic,
)


class InpExporter:
    @staticmethod
    def export(mesh: MeshData, path: str | Path) -> ExportSummary:
        validated_mesh(mesh)
        output = target_path(path, ".inp")
        lines = [
            "*Heading",
            "3D Mesh Generator TET4 mesh",
            "*Node",
        ]
        lines.extend(
            f"{int(tag)}, {x:.16g}, {y:.16g}, {z:.16g}"
            for tag, (x, y, z) in zip(mesh.node_tags, mesh.node_coordinates)
        )
        lines.append("*Element, type=C3D4, elset=TET4")
        lines.extend(
            f"{int(tag)}, {int(nodes[0])}, {int(nodes[1])}, {int(nodes[2])}, {int(nodes[3])}"
            for tag, nodes in zip(mesh.element_tags, mesh.tetrahedra)
        )
        lines.append("")
        try:
            write_text_atomic(output, "\n".join(lines))
        except Exception as exc:
            raise MeshExportError(f"Could not write Abaqus INP file: {exc}") from exc
        return ExportSummary(output, "Abaqus INP / C3D4", mesh.node_count, mesh.element_count)
