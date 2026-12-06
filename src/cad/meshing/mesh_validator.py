"""Structural and geometric validation for TET4 meshes."""

from dataclasses import dataclass
import math
import numpy as np
from .mesh_data import MeshData


@dataclass(frozen=True, slots=True)
class MeshValidationReport:
    valid: bool
    errors: tuple[str, ...]
    node_count: int
    element_count: int
    minimum_tet_volume: float | None
    maximum_tet_volume: float | None


class MeshValidator:
    @staticmethod
    def validate(mesh: MeshData) -> MeshValidationReport:
        errors: list[str] = []
        nodes, coords = mesh.node_tags, mesh.node_coordinates
        elements, tets = mesh.element_tags, mesh.tetrahedra

        if nodes.ndim != 1 or coords.ndim != 2 or (coords.ndim == 2 and coords.shape[1] != 3):
            errors.append("Node arrays must have shapes (N,) and (N, 3).")
        if elements.ndim != 1 or tets.ndim != 2 or (tets.ndim == 2 and tets.shape[1] != 4):
            errors.append("Element arrays must have shapes (E,) and (E, 4) for TET4.")
        shapes_ok = (nodes.ndim == 1 and coords.ndim == 2 and coords.shape[1] == 3
                     and elements.ndim == 1 and tets.ndim == 2 and tets.shape[1] == 4)
        if shapes_ok and nodes.size != coords.shape[0]:
            errors.append("Node tag and coordinate counts do not match.")
            shapes_ok = False
        if shapes_ok and elements.size != tets.shape[0]:
            errors.append("Element tag and connectivity counts do not match.")
            shapes_ok = False
        if nodes.size == 0:
            errors.append("Mesh has no nodes.")
        if elements.size == 0:
            errors.append("Mesh has no tetrahedral elements.")
        if nodes.ndim == 1:
            if np.any(nodes <= 0):
                errors.append("Node tags must be positive.")
            if np.unique(nodes).size != nodes.size:
                errors.append("Node tags must be unique.")
        if elements.ndim == 1:
            if np.any(elements <= 0):
                errors.append("Element tags must be positive.")
            if np.unique(elements).size != elements.size:
                errors.append("Element tags must be unique.")
        if coords.ndim == 2 and not np.isfinite(coords).all():
            errors.append("Node coordinates contain NaN or infinite values.")
        if not math.isfinite(mesh.element_size) or mesh.element_size <= 0:
            errors.append("Recorded element size must be finite and positive.")

        minimum = maximum = None
        if shapes_ok and nodes.size and tets.size and np.isfinite(coords).all():
            order = np.argsort(nodes)
            sorted_tags, sorted_coords = nodes[order], coords[order]
            indices = np.searchsorted(sorted_tags, tets)
            in_range = indices < sorted_tags.size
            safe = np.minimum(indices, sorted_tags.size - 1)
            found = in_range & (sorted_tags[safe] == tets)
            if not found.all():
                errors.append("Connectivity references node tags absent from the node table.")
            else:
                if np.any(np.diff(np.sort(tets, axis=1), axis=1) == 0):
                    errors.append("A tetrahedron repeats a node tag.")
                points = sorted_coords[indices]
                a, b, c = points[:, 1] - points[:, 0], points[:, 2] - points[:, 0], points[:, 3] - points[:, 0]
                volumes = np.abs(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0
                diagonal = float(np.linalg.norm(np.ptp(coords, axis=0)))
                tolerance = max(diagonal ** 3 * 1e-14, np.finfo(float).tiny)
                if not np.isfinite(volumes).all():
                    errors.append("Tetrahedron volumes contain non-finite values.")
                elif np.any(volumes <= tolerance):
                    errors.append(f"Mesh contains zero-volume or near-degenerate tetrahedra (threshold {tolerance:.3g}).")
                else:
                    minimum, maximum = float(volumes.min()), float(volumes.max())

        return MeshValidationReport(not errors, tuple(errors), int(nodes.size),
                                    int(elements.size), minimum, maximum)
