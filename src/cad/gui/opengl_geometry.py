"""CPU-side scene preparation for geometry surfaces and TET4 meshes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]
IntArray = NDArray[np.int64]


class MeshDisplayMode(str, Enum):
    SOLID = "Solid"
    WIREFRAME = "Wireframe"
    SOLID_WITH_EDGES = "Solid + Edges"


@dataclass(frozen=True, slots=True)
class SceneTransform:
    """Common center and scale so separate scene layers remain aligned."""

    center: NDArray[np.float64]
    scale: float

    @classmethod
    def from_arrays(cls, *coordinate_sets: NDArray) -> SceneTransform:
        nonempty = [np.asarray(points, dtype=np.float64) for points in coordinate_sets
                    if np.asarray(points).size]
        if not nonempty:
            center = np.zeros(3, dtype=np.float64)
            center.setflags(write=False)
            return cls(center, 1.0)
        for points in nonempty:
            if points.ndim != 2 or points.shape[1] != 3:
                raise ValueError("Vertex coordinates must have shape (N, 3).")
            if not np.isfinite(points).all():
                raise ValueError("Vertex coordinates must be finite.")
        lower = np.min(np.concatenate(nonempty, axis=0), axis=0)
        upper = np.max(np.concatenate(nonempty, axis=0), axis=0)
        center = lower * 0.5 + upper * 0.5
        scale = float(np.max(upper - lower))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Geometry must have a non-zero finite extent.")
        center.setflags(write=False)
        return cls(center, scale)

    def apply(self, coordinates: NDArray) -> NDArray[np.float64]:
        points = np.asarray(coordinates, dtype=np.float64)
        if points.size == 0:
            return np.empty((0, 3), dtype=np.float64)
        return (points - self.center) * (2.0 / self.scale)


def _interleave(
    point_groups: NDArray[np.float64], normals: NDArray[np.float64]
) -> FloatArray:
    if point_groups.size == 0:
        result = np.empty((0, 6), dtype=np.float32)
    else:
        flat_points = point_groups.reshape((-1, 3))
        flat_normals = np.repeat(normals, point_groups.shape[1], axis=0)
        result = np.ascontiguousarray(
            np.column_stack((flat_points, flat_normals)), dtype=np.float32
        )
    result.setflags(write=False)
    return result


def _face_normals(point_groups: NDArray[np.float64]) -> NDArray[np.float64]:
    if point_groups.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    first = point_groups[:, 1] - point_groups[:, 0]
    second = point_groups[:, 2] - point_groups[:, 0]
    normals = np.cross(first, second)
    lengths = np.linalg.norm(normals, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths == 0):
        raise ValueError("Triangles must have finite, non-zero area.")
    return normals / lengths[:, None]


def _line_normals(line_count: int) -> NDArray[np.float64]:
    normals = np.zeros((line_count, 3), dtype=np.float64)
    normals[:, 2] = 1.0
    return normals


@dataclass(frozen=True, slots=True)
class TriangleGeometry:
    """Prepared STEP surface triangles and deduplicated surface edges."""

    vertices: FloatArray
    edges: FloatArray

    @classmethod
    def from_arrays(
        cls,
        coordinates: NDArray,
        triangles: NDArray,
        transform: SceneTransform | None = None,
    ) -> TriangleGeometry:
        points = np.asarray(coordinates, dtype=np.float64)
        connectivity = np.asarray(triangles)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Vertex coordinates must have shape (N, 3).")
        if connectivity.ndim != 2 or connectivity.shape[1] != 3:
            raise ValueError("Triangle connectivity must have shape (M, 3).")
        if not np.isfinite(points).all():
            raise ValueError("Vertex coordinates must be finite.")
        if not np.issubdtype(connectivity.dtype, np.integer):
            raise ValueError("Triangle connectivity must contain integer indices.")
        if connectivity.size and (
            np.any(connectivity < 0) or np.any(connectivity >= points.shape[0])
        ):
            raise ValueError("Triangle connectivity references a missing vertex.")
        if connectivity.shape[0] == 0:
            return cls(np.empty((0, 6), dtype=np.float32),
                       np.empty((0, 6), dtype=np.float32))

        connectivity = connectivity.astype(np.int64, copy=False)
        triangle_points = points[connectivity]
        normals = _face_normals(triangle_points)
        scene_transform = transform or SceneTransform.from_arrays(points)
        normalized_triangles = scene_transform.apply(triangle_points)

        edge_indices = np.concatenate(
            (connectivity[:, (0, 1)], connectivity[:, (1, 2)], connectivity[:, (2, 0)])
        )
        unique_edges = np.unique(np.sort(edge_indices, axis=1), axis=0)
        normalized_edges = scene_transform.apply(points[unique_edges])
        return cls(
            _interleave(normalized_triangles, normals),
            _interleave(normalized_edges, _line_normals(unique_edges.shape[0])),
        )

    @property
    def vertex_count(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def edge_vertex_count(self) -> int:
        return int(self.edges.shape[0])


@dataclass(frozen=True, slots=True)
class TetrahedralGeometry:
    """Validated TET4 topology and its prepared boundary/edge draw arrays."""

    node_tags: IntArray
    node_coordinates: NDArray[np.float64]
    tetrahedra: IntArray
    tetrahedron_indices: IntArray
    boundary_faces: IntArray
    unique_edges: IntArray
    solid_vertices: FloatArray
    edge_vertices: FloatArray

    @classmethod
    def from_arrays(
        cls,
        node_tags: NDArray,
        node_coordinates: NDArray,
        tetrahedra: NDArray,
        transform: SceneTransform | None = None,
    ) -> TetrahedralGeometry:
        tags = np.asarray(node_tags)
        coordinates = np.asarray(node_coordinates, dtype=np.float64)
        connectivity = np.asarray(tetrahedra)
        if tags.ndim != 1 or not np.issubdtype(tags.dtype, np.integer):
            raise ValueError("Node tags must be a one-dimensional integer array.")
        if coordinates.ndim != 2 or coordinates.shape[1] != 3:
            raise ValueError("Node coordinates must have shape (N, 3).")
        if connectivity.ndim != 2 or connectivity.shape[1] != 4:
            raise ValueError("TET4 connectivity must have shape (E, 4).")
        if tags.size != coordinates.shape[0]:
            raise ValueError("Node tag and coordinate counts do not match.")
        if not np.issubdtype(connectivity.dtype, np.integer):
            raise ValueError("TET4 connectivity must contain integer node tags.")
        if not np.isfinite(coordinates).all():
            raise ValueError("Node coordinates must be finite.")

        tags = tags.astype(np.int64, copy=True)
        connectivity = connectivity.astype(np.int64, copy=True)
        if tags.size and np.any(tags <= 0):
            raise ValueError("Node tags must be positive.")
        if np.unique(tags).size != tags.size:
            raise ValueError("Node tags must be unique.")
        if connectivity.shape[0] == 0:
            return cls._empty(tags, coordinates, connectivity)
        if tags.size == 0:
            raise ValueError("TET4 connectivity references missing node tags.")

        tag_order = np.argsort(tags)
        sorted_tags = tags[tag_order]
        positions = np.searchsorted(sorted_tags, connectivity)
        in_range = positions < sorted_tags.size
        safe_positions = np.minimum(positions, sorted_tags.size - 1)
        found = in_range & (sorted_tags[safe_positions] == connectivity)
        if not found.all():
            raise ValueError("TET4 connectivity references missing node tags.")
        node_indices = tag_order[positions]
        if np.any(np.diff(np.sort(node_indices, axis=1), axis=1) == 0):
            raise ValueError("A TET4 element repeats a node tag.")

        face_slots = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
        all_faces = np.concatenate([node_indices[:, slots] for slots in face_slots], axis=0)
        unique_faces, face_counts = np.unique(
            np.sort(all_faces, axis=1), axis=0, return_counts=True
        )
        boundary_faces = unique_faces[face_counts == 1]

        edge_slots = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
        all_edges = np.concatenate([node_indices[:, slots] for slots in edge_slots], axis=0)
        unique_edges = np.unique(np.sort(all_edges, axis=1), axis=0)

        scene_transform = transform or SceneTransform.from_arrays(coordinates)
        normalized = scene_transform.apply(coordinates)
        surface_points = normalized[boundary_faces]
        surface_normals = _face_normals(surface_points)
        edge_points = normalized[unique_edges]

        return cls(
            _readonly(tags),
            _readonly(coordinates),
            _readonly(connectivity),
            _readonly(node_indices),
            _readonly(boundary_faces),
            _readonly(unique_edges),
            _interleave(surface_points, surface_normals),
            _interleave(edge_points, _line_normals(unique_edges.shape[0])),
        )

    @classmethod
    def _empty(
        cls,
        tags: IntArray,
        coordinates: NDArray[np.float64],
        connectivity: IntArray,
    ) -> TetrahedralGeometry:
        return cls(
            _readonly(tags),
            _readonly(coordinates),
            _readonly(connectivity),
            _readonly(np.empty((0, 4), dtype=np.int64)),
            _readonly(np.empty((0, 3), dtype=np.int64)),
            _readonly(np.empty((0, 2), dtype=np.int64)),
            _readonly(np.empty((0, 6), dtype=np.float32)),
            _readonly(np.empty((0, 6), dtype=np.float32)),
        )

    @property
    def boundary_face_count(self) -> int:
        return int(self.boundary_faces.shape[0])

    @property
    def unique_edge_count(self) -> int:
        return int(self.unique_edges.shape[0])


@dataclass(frozen=True, slots=True)
class PreparedRenderScene:
    """CPU-only render data, independent of Gmsh and ready for GUI-thread upload."""

    geometry: TriangleGeometry | None
    mesh: TetrahedralGeometry | None
    transform: SceneTransform
    camera_center: NDArray[np.float64]
    camera_radius: float
    geometry_camera_center: NDArray[np.float64]
    geometry_camera_radius: float

    @classmethod
    def from_arrays(
        cls,
        geometry_coordinates: NDArray | None,
        geometry_triangles: NDArray | None,
        mesh_node_tags: NDArray | None = None,
        mesh_node_coordinates: NDArray | None = None,
        mesh_tetrahedra: NDArray | None = None,
    ) -> PreparedRenderScene:
        """Prepare both layers and camera bounds using one shared transform.

        Inputs are copied/prepared into NumPy-backed draw data. This object does
        not retain MeshData, Gmsh models, entities, or worker-owned resources.
        """
        geometry_source = _optional_pair(geometry_coordinates, geometry_triangles,
                                         "geometry coordinates and triangles")
        mesh_source = _optional_triple(
            mesh_node_tags, mesh_node_coordinates, mesh_tetrahedra,
            "mesh node tags, coordinates and tetrahedra",
        )
        coordinate_sets = []
        if geometry_source is not None:
            coordinate_sets.append(geometry_source[0])
        if mesh_source is not None:
            coordinate_sets.append(mesh_source[1])
        transform = SceneTransform.from_arrays(*coordinate_sets)
        geometry = (
            TriangleGeometry.from_arrays(*geometry_source, transform)
            if geometry_source is not None else None
        )
        mesh = (
            TetrahedralGeometry.from_arrays(*mesh_source, transform)
            if mesh_source is not None else None
        )
        geometry_points = (
            transform.apply(geometry_source[0])
            if geometry_source is not None else np.empty((0, 3), dtype=np.float64)
        )
        mesh_points = (
            transform.apply(mesh_source[1])
            if mesh_source is not None else np.empty((0, 3), dtype=np.float64)
        )
        combined_center, combined_radius = _camera_bounds(geometry_points, mesh_points)
        geometry_center, geometry_radius = _camera_bounds(geometry_points)
        return cls(
            geometry, mesh, transform,
            _readonly(combined_center), combined_radius,
            _readonly(geometry_center), geometry_radius,
        )

    def without_mesh(self) -> PreparedRenderScene:
        """Drop only the mesh layer, retaining prepared geometry and transform."""
        return PreparedRenderScene(
            self.geometry, None, self.transform,
            self.geometry_camera_center, self.geometry_camera_radius,
            self.geometry_camera_center, self.geometry_camera_radius,
        )


def _optional_pair(first, second, label: str):
    if first is None and second is None:
        return None
    if first is None or second is None:
        raise ValueError(f"Provide {label} together.")
    return np.array(first, copy=True), np.array(second, copy=True)


def _optional_triple(first, second, third, label: str):
    if first is None and second is None and third is None:
        return None
    if first is None or second is None or third is None:
        raise ValueError(f"Provide {label} together.")
    return np.array(first, copy=True), np.array(second, copy=True), np.array(third, copy=True)


def _camera_bounds(*point_sets: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
    nonempty = [points for points in point_sets if points.size]
    if not nonempty:
        return np.zeros(3, dtype=np.float64), 1.0
    points = np.concatenate(nonempty, axis=0)
    lower, upper = points.min(axis=0), points.max(axis=0)
    center = lower * 0.5 + upper * 0.5
    radius = max(float(np.max(np.linalg.norm(points - center, axis=1))), 1e-6)
    return center, radius


def _readonly(array: NDArray) -> NDArray:
    result = np.array(array, copy=True)
    result.setflags(write=False)
    return result
