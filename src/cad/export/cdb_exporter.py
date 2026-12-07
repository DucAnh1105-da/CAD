"""ANSYS MAPDL CDB exporter using NBLOCK and EBLOCK records."""

from pathlib import Path

from cad.meshing.mesh_data import MeshData

from ._common import (
    ExportSummary,
    MeshExportError,
    target_path,
    validated_mesh,
    write_text_atomic,
)


class CdbExporter:
    """Write first-order tetrahedra as ANSYS SOLID285 elements."""

    @staticmethod
    def export(mesh: MeshData, path: str | Path) -> ExportSummary:
        validated_mesh(mesh)
        output = target_path(path, ".cdb")
        if max(int(mesh.node_tags.max()), int(mesh.element_tags.max())) > 999_999_999:
            raise MeshExportError("ANSYS fixed-width CDB records support IDs up to 999,999,999.")

        lines = [
            "! 3D Mesh Generator export; geometry mesh only",
            "/PREP7",
            "ET,1,285",
            "TYPE,1",
            "MAT,1",
            f"NBLOCK,6,SOLID,{int(mesh.node_tags.max())},{mesh.node_count}",
            "(3i9,6e21.13e3)",
        ]
        for tag, (x, y, z) in zip(mesh.node_tags, mesh.node_coordinates):
            lines.append(
                f"{int(tag):9d}{0:9d}{0:9d}"
                f"{x:21.13E}{y:21.13E}{z:21.13E}"
            )
        lines.extend(("N,UNBL,LOC,-1,", f"EBLOCK,19,SOLID,{int(mesh.element_tags.max())},{mesh.element_count}", "(19i9)"))
        for element_tag, nodes in zip(mesh.element_tags, mesh.tetrahedra):
            fields = [1, 1, 0, 0, 0, 0, 0, 0, 4, 0, int(element_tag), *(int(n) for n in nodes), 0, 0, 0, 0]
            lines.append("".join(f"{value:9d}" for value in fields))
        lines.extend(("-1", "FINISH", ""))
        try:
            write_text_atomic(output, "\n".join(lines))
        except Exception as exc:
            raise MeshExportError(f"Could not write ANSYS CDB file: {exc}") from exc
        return ExportSummary(output, "ANSYS MAPDL CDB / SOLID285", mesh.node_count, mesh.element_count)
