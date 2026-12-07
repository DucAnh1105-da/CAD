"""Mesh data contract for the mesher, viewer and exporters."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class MeshData:
    """Coordinates and TET4 connectivity keyed by original Gmsh node tags."""

    model_name: str
    node_tags: NDArray[np.int64]
    node_coordinates: NDArray[np.float64]
    element_tags: NDArray[np.int64]
    tetrahedra: NDArray[np.int64]
    element_size: float
    algorithm: str
    coordinate_unit: str | None = None

    def __post_init__(self) -> None:
        for name, values, dtype in (
            ("node_tags", self.node_tags, np.int64),
            ("node_coordinates", self.node_coordinates, np.float64),
            ("element_tags", self.element_tags, np.int64),
            ("tetrahedra", self.tetrahedra, np.int64),
        ):
            array = np.array(values, dtype=dtype, copy=True)
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    @property
    def node_count(self) -> int:
        return int(self.node_tags.size)

    @property
    def element_count(self) -> int:
        return int(self.element_tags.size)

    @property
    def element_type(self) -> str:
        return "TET4"
