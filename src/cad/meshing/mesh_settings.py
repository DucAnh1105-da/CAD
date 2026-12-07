"""Validated controls for first-order tetrahedral meshes."""

import math
from dataclasses import dataclass
from enum import IntEnum


class MeshAlgorithm(IntEnum):
    DELAUNAY = 1
    FRONTAL = 4
    MMG3D = 7
    HXT = 10

    @property
    def label(self) -> str:
        return {self.DELAUNAY: "Delaunay", self.FRONTAL: "Frontal",
                self.MMG3D: "MMG3D", self.HXT: "HXT"}[self]


@dataclass(frozen=True, slots=True)
class MeshSettings:
    """Element size uses the source STEP file coordinate units."""

    element_size: float
    algorithm: MeshAlgorithm = MeshAlgorithm.DELAUNAY
    element_order: int = 1

    def __post_init__(self) -> None:
        try:
            size = float(self.element_size)
        except (TypeError, ValueError) as exc:
            raise ValueError("Element size must be a finite positive number.") from exc
        if not math.isfinite(size) or size <= 0:
            raise ValueError("Element size must be a finite positive number.")
        object.__setattr__(self, "element_size", size)
        try:
            object.__setattr__(self, "algorithm", MeshAlgorithm(self.algorithm))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Unsupported 3D mesh algorithm: {self.algorithm!r}") from exc
        if self.element_order != 1:
            raise ValueError("Only first-order elements are supported.")
