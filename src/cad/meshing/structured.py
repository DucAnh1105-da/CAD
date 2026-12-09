"""Structured TET4 meshers that do not need Gmsh.

Two parametric bodies frequently met in gearbox design are provided:

* ``StructuredShaftMesher`` – a stepped (or hollow-free) round shaft along the z axis,
  built from :class:`ShaftSegment` items (z_start, z_end, diameter);
* ``StructuredBoxMesher`` – a rectangular block, used for verification benchmarks.

Each hexahedral cell is split into six tetrahedra with the Kuhn (Freudenthal)
subdivision.  Because every cell uses the same diagonal pattern, neighbouring
cells share identical triangular faces, so the mesh is conforming.  The circular
cross-section is obtained by mapping a square grid onto the unit disc with the
elliptical (Fong) mapping, which keeps all elements positive and well shaped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import permutations

import numpy as np
from numpy.typing import NDArray

from .mesh_data import MeshData


@dataclass(frozen=True, slots=True)
class ShaftSegment:
    """Cylindrical shaft step: axial interval [z_start, z_end] and diameter."""

    z_start: float
    z_end: float
    diameter: float

    def __post_init__(self) -> None:
        values = (self.z_start, self.z_end, self.diameter)
        if not all(math.isfinite(float(v)) for v in values):
            raise ValueError("Shaft segment values must be finite.")
        if self.z_end <= self.z_start:
            raise ValueError("Shaft segment must satisfy z_end > z_start.")
        if self.diameter <= 0:
            raise ValueError("Shaft segment diameter must be positive.")

    @property
    def length(self) -> float:
        return self.z_end - self.z_start

    @property
    def volume(self) -> float:
        return math.pi * self.diameter**2 / 4.0 * self.length


def _kuhn_tetrahedra(node_id, shape: tuple[int, int, int]) -> NDArray[np.int64]:
    """Split every hexahedral cell of a structured (i, j, k) grid into 6 tetrahedra."""
    ni, nj, nk = shape
    i, j, k = np.meshgrid(np.arange(ni), np.arange(nj), np.arange(nk), indexing="ij")
    i, j, k = i.ravel(), j.ravel(), k.ravel()
    blocks = []
    for order in permutations(range(3)):
        corner = np.zeros(3, dtype=int)
        path = [corner.copy()]
        for axis in order:
            corner[axis] = 1
            path.append(corner.copy())
        blocks.append(np.stack([node_id(i + c[0], j + c[1], k + c[2]) for c in path], axis=1))
    return np.concatenate(blocks).astype(np.int64)


def _orient_positive(coords: NDArray[np.float64], tets: NDArray[np.int64]) -> NDArray[np.int64]:
    """Swap two vertices of negatively oriented tetrahedra (positive Jacobian convention)."""
    p = coords[tets]
    signed = np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]))
    tets = tets.copy()
    flip = signed < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    return tets


def _layers(breaks: list[float], target: float) -> NDArray[np.float64]:
    """Axial node positions: every break is kept, each interval split close to ``target``."""
    values: list[float] = []
    for start, end in zip(breaks, breaks[1:]):
        count = max(1, int(round((end - start) / target)))
        values.extend(np.linspace(start, end, count + 1)[:-1].tolist())
    values.append(breaks[-1])
    return np.asarray(values, dtype=np.float64)


class StructuredShaftMesher:
    """Generate a conforming TET4 mesh of a stepped round shaft (axis = z)."""

    def __init__(self, segments: list[ShaftSegment] | tuple[ShaftSegment, ...],
                 element_size: float, name: str = "shaft", unit: str | None = "mm") -> None:
        if not segments:
            raise ValueError("At least one shaft segment is required.")
        ordered = sorted(segments, key=lambda s: s.z_start)
        for left, right in zip(ordered, ordered[1:]):
            if not math.isclose(left.z_end, right.z_start, abs_tol=1e-9):
                raise ValueError("Shaft segments must be contiguous along z.")
        if not math.isfinite(element_size) or element_size <= 0:
            raise ValueError("Element size must be a finite positive number.")
        self.segments = tuple(ordered)
        self.element_size = float(element_size)
        self.name = name
        self.unit = unit

    @property
    def length(self) -> float:
        return self.segments[-1].z_end - self.segments[0].z_start

    @property
    def nominal_volume(self) -> float:
        return sum(segment.volume for segment in self.segments)

    def radius_at(self, z: float) -> float:
        """Radius used at an axial node layer: the smaller radius at a step face."""
        radii = [s.diameter / 2.0 for s in self.segments
                 if s.z_start - 1e-9 <= z <= s.z_end + 1e-9]
        if not radii:
            raise ValueError(f"z = {z} lies outside the shaft.")
        return min(radii)

    def section_divisions(self) -> int:
        d_max = max(s.diameter for s in self.segments)
        n = int(math.ceil(d_max / self.element_size))
        return max(4, n + (n % 2))          # even -> a node lies on the axis

    def generate(self) -> MeshData:
        n = self.section_divisions()
        breaks = sorted({s.z_start for s in self.segments} | {self.segments[-1].z_end})
        zs = _layers(breaks, self.element_size)
        u = np.linspace(-1.0, 1.0, n + 1)
        uu, vv = np.meshgrid(u, u, indexing="ij")
        x0 = uu * np.sqrt(1.0 - vv**2 / 2.0)
        y0 = vv * np.sqrt(1.0 - uu**2 / 2.0)
        layers = []
        for z in zs:
            r = self.radius_at(float(z))
            layers.append(np.column_stack([r * x0.ravel(), r * y0.ravel(), np.full(x0.size, z)]))
        coords = np.concatenate(layers)

        def node_id(i, j, k):
            return (k * (n + 1) + i) * (n + 1) + j

        tets = _orient_positive(coords, _kuhn_tetrahedra(node_id, (n, n, zs.size - 1)))
        return MeshData(
            model_name=self.name,
            node_tags=np.arange(1, coords.shape[0] + 1, dtype=np.int64),
            node_coordinates=coords,
            element_tags=np.arange(1, tets.shape[0] + 1, dtype=np.int64),
            tetrahedra=tets + 1,
            element_size=self.element_size,
            algorithm="Structured (Kuhn)",
            coordinate_unit=self.unit,
        )


class StructuredBoxMesher:
    """Generate a TET4 mesh of the block [0, Lx] x [0, Ly] x [0, Lz]."""

    def __init__(self, size: tuple[float, float, float], divisions: tuple[int, int, int],
                 name: str = "box", unit: str | None = "mm") -> None:
        if any(not math.isfinite(v) or v <= 0 for v in size):
            raise ValueError("Box dimensions must be finite and positive.")
        if any(int(d) < 1 for d in divisions):
            raise ValueError("Each division count must be at least one.")
        self.size = tuple(float(v) for v in size)
        self.divisions = tuple(int(d) for d in divisions)
        self.name = name
        self.unit = unit

    def generate(self) -> MeshData:
        nx, ny, nz = self.divisions
        lx, ly, lz = self.size
        x, y, z = np.meshgrid(np.linspace(0, lx, nx + 1), np.linspace(0, ly, ny + 1),
                              np.linspace(0, lz, nz + 1), indexing="ij")
        coords = np.column_stack([x.ravel(), y.ravel(), z.ravel()])

        def node_id(i, j, k):
            return (i * (ny + 1) + j) * (nz + 1) + k

        tets = _orient_positive(coords, _kuhn_tetrahedra(node_id, (nx, ny, nz)))
        return MeshData(self.name, np.arange(1, coords.shape[0] + 1), coords,
                        np.arange(1, tets.shape[0] + 1), tets + 1,
                        float(min(lx / nx, ly / ny, lz / nz)), "Structured (Kuhn)", self.unit)
