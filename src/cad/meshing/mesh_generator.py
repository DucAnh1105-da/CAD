"""Gmsh-backed generator for linear, four-node tetrahedral elements."""

import gmsh
import numpy as np

from cad.geometry.step_importer import ImportedGeometry

from .mesh_data import MeshData
from .mesh_settings import MeshSettings
from .mesh_validator import MeshValidationReport, MeshValidator


class MeshGenerationError(RuntimeError):
    """Gmsh could not produce a valid first-order TET4 mesh."""


class MeshGenerator:
    """Generate TET4 on the active model; StepImporter owns Gmsh lifecycle."""

    def generate(self, geometry: ImportedGeometry, settings: MeshSettings) -> MeshData:
        mesh, _ = self.generate_with_report(geometry, settings)
        return mesh

    def generate_with_report(
        self, geometry: ImportedGeometry, settings: MeshSettings
    ) -> tuple[MeshData, MeshValidationReport]:
        """Generate TET4 and return its validation report for the user interface."""
        if not geometry.report.passes_basic_checks:
            raise MeshGenerationError("Geometry failed basic checks: " + "; ".join(geometry.report.errors))
        if not gmsh.isInitialized():
            raise MeshGenerationError("Gmsh is not initialized; import STEP geometry first.")
        if geometry.model_name not in gmsh.model.list():
            raise MeshGenerationError(f"Gmsh model {geometry.model_name!r} is not loaded.")
        gmsh.model.setCurrent(geometry.model_name)
        volume_tags = {tag for dim, tag in gmsh.model.getEntities(3) if dim == 3}
        if not geometry.volume_tags or not set(geometry.volume_tags).issubset(volume_tags):
            raise MeshGenerationError("The imported model has no available solid volumes.")

        try:
            gmsh.option.setNumber("Mesh.MeshSizeMin", settings.element_size)
            gmsh.option.setNumber("Mesh.MeshSizeMax", settings.element_size)
            gmsh.option.setNumber("Mesh.ElementOrder", 1)
            gmsh.option.setNumber("Mesh.Algorithm3D", int(settings.algorithm))
            gmsh.model.mesh.clear()
            gmsh.model.mesh.generate(3)
            mesh = self._extract(
                geometry.model_name, settings.element_size, settings.algorithm.label,
                geometry.report.length_unit
            )
        except Exception as exc:
            if isinstance(exc, MeshGenerationError):
                raise
            raise MeshGenerationError(f"Gmsh failed to generate a 3D mesh: {exc}") from exc

        report = MeshValidator.validate(mesh)
        if not report.valid:
            raise MeshGenerationError("Generated mesh failed validation: " + "; ".join(report.errors))
        return mesh, report

    @staticmethod
    def _extract(model_name: str, element_size: float, algorithm: str,
                 coordinate_unit: str | None) -> MeshData:
        tags, coords, _ = gmsh.model.mesh.getNodes()
        node_tags = np.asarray(tags, dtype=np.int64)
        coordinates = np.asarray(coords, dtype=np.float64).reshape((-1, 3))
        types, element_tags_by_type, connectivity_by_type = gmsh.model.mesh.getElements(3)
        tet_tags, tets, unsupported = [], [], []

        for element_type, element_tags, connectivity in zip(types, element_tags_by_type, connectivity_by_type):
            name, dim, order, node_count, _, primary_nodes = gmsh.model.mesh.getElementProperties(int(element_type))
            if dim != 3:
                continue
            if int(element_type) != 4 or order != 1 or node_count != 4 or primary_nodes != 4:
                unsupported.append(str(name))
                continue
            tet_tags.append(np.asarray(element_tags, dtype=np.int64))
            tets.append(np.asarray(connectivity, dtype=np.int64).reshape((-1, 4)))

        if unsupported:
            raise MeshGenerationError("Expected TET4 only; Gmsh returned: " + ", ".join(sorted(set(unsupported))))
        if not tet_tags:
            raise MeshGenerationError("Gmsh produced no TET4 volume elements.")

        return MeshData(model_name, node_tags, coordinates, np.concatenate(tet_tags),
                        np.concatenate(tets, axis=0), element_size, algorithm, coordinate_unit)
