"""Read-only checks and measurements for imported OpenCASCADE geometry."""

from __future__ import annotations

from dataclasses import dataclass
import math

import gmsh

BoundingBox = tuple[float, float, float, float, float, float]


@dataclass(frozen=True, slots=True)
class SolidInfo:
    """Measurements for one volume while preserving its Gmsh entity tag."""

    tag: int
    bounding_box: BoundingBox
    volume: float
    boundary_surface_count: int


@dataclass(frozen=True, slots=True)
class GeometryCheckReport:
    """Geometry measurements and conservative readiness findings."""

    model_name: str
    solids: tuple[SolidInfo, ...]
    bounding_box: BoundingBox | None
    extents: tuple[float, float, float] | None
    passes_basic_checks: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    length_unit: str | None = None

    @property
    def solid_count(self) -> int:
        return len(self.solids)


class GeometryChecker:
    """Inspect an imported Gmsh model without healing or changing it."""

    @staticmethod
    def inspect(model_name: str) -> GeometryCheckReport:
        """Measure volume entities and report basic geometry readiness."""
        if not gmsh.isInitialized():
            raise RuntimeError("Gmsh must be initialized before geometry inspection.")
        if model_name not in gmsh.model.list():
            raise ValueError(f"Gmsh model {model_name!r} is not loaded.")

        gmsh.model.setCurrent(model_name)
        solids: list[SolidInfo] = []
        errors: list[str] = []
        warnings: list[str] = []

        for _, tag in gmsh.model.getEntities(3):
            bounds = tuple(float(v) for v in gmsh.model.occ.getBoundingBox(3, tag))
            volume = float(gmsh.model.occ.getMass(3, tag))
            boundary = gmsh.model.getBoundary(
                [(3, tag)], combined=False, oriented=False, recursive=False
            )
            surface_count = sum(1 for dim, _ in boundary if dim == 2)

            if len(bounds) != 6 or not all(math.isfinite(v) for v in bounds):
                errors.append(f"Solid {tag} has a missing or non-finite bounding box.")
                continue
            if not math.isfinite(volume) or volume <= 0:
                errors.append(f"Solid {tag} has a non-positive or non-finite volume.")
            if surface_count == 0:
                errors.append(f"Solid {tag} has no boundary surfaces.")

            solids.append(
                SolidInfo(
                    tag=int(tag),
                    bounding_box=bounds,  # type: ignore[arg-type]
                    volume=volume,
                    boundary_surface_count=surface_count,
                )
            )

        if not solids:
            errors.append("The STEP file contains no 3D solid entities.")
            overall_bounds = None
            extents = None
        else:
            overall_bounds = (
                min(s.bounding_box[0] for s in solids),
                min(s.bounding_box[1] for s in solids),
                min(s.bounding_box[2] for s in solids),
                max(s.bounding_box[3] for s in solids),
                max(s.bounding_box[4] for s in solids),
                max(s.bounding_box[5] for s in solids),
            )
            extents = (
                overall_bounds[3] - overall_bounds[0],
                overall_bounds[4] - overall_bounds[1],
                overall_bounds[5] - overall_bounds[2],
            )
            if not all(math.isfinite(v) and v > 0 for v in extents):
                errors.append("The overall bounding box has a zero or invalid extent.")

        warnings.append(
            "Length units are not normalized; dimensions remain in the coordinates "
            "provided by the STEP file."
        )
        warnings.append(
            "Basic checks do not guarantee mesh generation; actual 3D meshability "
            "will be confirmed by the meshing stage."
        )

        return GeometryCheckReport(
            model_name=model_name,
            solids=tuple(solids),
            bounding_box=overall_bounds,
            extents=extents,
            passes_basic_checks=not errors,
            errors=tuple(errors),
            warnings=tuple(warnings),
        )
