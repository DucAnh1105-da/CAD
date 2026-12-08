"""Gmsh adapter for generating the STEP geometry's surface preview."""

from __future__ import annotations

import gmsh
import numpy as np

from cad.geometry.step_importer import ImportedGeometry


class SurfacePreviewError(RuntimeError):
    """Gmsh could not create or extract the geometry surface preview."""


def _call_gmsh(operation: str, function, *args):
    """Translate Gmsh's untyped ``Exception`` failures at its API boundary."""
    try:
        return function(*args)
    # Keep this catch at the narrow Gmsh API boundary: its bindings report
    # operation failures with the built-in Exception type, not a Gmsh subtype.
    except Exception as exc:
        raise SurfacePreviewError(f"{operation}: {exc}") from exc


def generate_surface_preview(
    geometry: ImportedGeometry,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a 2D surface mesh and return points plus triangle connectivity."""
    _call_gmsh("Select model", gmsh.model.setCurrent, geometry.model_name)
    extents = geometry.report.extents or (1.0, 1.0, 1.0)
    _call_gmsh("Set preview mesh size", gmsh.option.setNumber,
               "Mesh.MeshSizeMax", max(extents) / 35.0)
    _call_gmsh("Generate surface mesh", gmsh.model.mesh.generate, 2)

    node_tags, coordinates, _ = _call_gmsh(
        "Read surface nodes", gmsh.model.mesh.getNodes
    )
    tags = np.asarray(node_tags, dtype=np.int64)
    points = np.asarray(coordinates, dtype=np.float64).reshape((-1, 3))
    order = np.argsort(tags)
    sorted_tags = tags[order]
    element_types, _, nodes_by_type = _call_gmsh(
        "Read surface elements", gmsh.model.mesh.getElements, 2
    )
    triangle_parts: list[np.ndarray] = []
    for element_type, raw_nodes in zip(element_types, nodes_by_type):
        _, dim, _, count, _, _ = _call_gmsh(
            "Read surface element properties",
            gmsh.model.mesh.getElementProperties,
            int(element_type),
        )
        if dim != 2:
            continue
        connectivity = np.asarray(raw_nodes, dtype=np.int64).reshape((-1, count))
        indices = np.searchsorted(sorted_tags, connectivity)
        if count == 3:
            triangle_parts.append(indices)
        elif count == 4:
            triangle_parts.append(indices[:, (0, 1, 2)])
            triangle_parts.append(indices[:, (0, 2, 3)])
    triangles = (np.concatenate(triangle_parts, axis=0) if triangle_parts
                 else np.empty((0, 3), dtype=np.int64))
    return points[order], triangles
