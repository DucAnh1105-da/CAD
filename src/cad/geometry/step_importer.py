"""STEP import service backed by Gmsh's OpenCASCADE kernel."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import gmsh

from .geometry_checker import GeometryChecker, GeometryCheckReport


class GeometryImportError(RuntimeError):
    """Raised when a STEP file cannot be read into the Gmsh model."""


@dataclass(frozen=True, slots=True)
class ImportedGeometry:
    """Reference to the imported STEP model and its geometry check report."""

    source_path: Path
    model_name: str
    volume_tags: tuple[int, ...]
    report: GeometryCheckReport


class StepImporter:
    """Import one STEP part and keep it available in the Gmsh session.

    Gmsh has process-global state, so an importer owns at most one model. Call
    close() when the part is cleared or the application shuts down. Import does
    not heal, fuse, scale, or convert the source geometry.
    """

    def __init__(self) -> None:
        self._owns_gmsh = False
        self._model_name: str | None = None

    @property
    def active_model_name(self) -> str | None:
        return self._model_name

    def import_step(self, file_path: str | Path) -> ImportedGeometry:
        """Read one .step/.stp file and inspect its volume entities."""
        if self._model_name is not None:
            raise RuntimeError("A STEP model is already loaded; call close() first.")

        try:
            path = Path(file_path).expanduser()
            if path.suffix.casefold() not in {".step", ".stp"}:
                raise GeometryImportError(
                    "Only STEP files with .step or .stp extensions are supported."
                )
            if not path.is_file():
                raise GeometryImportError(f"STEP file does not exist or is not a file: {path}")
            if path.stat().st_size == 0:
                raise GeometryImportError(f"STEP file is empty: {path}")
            path = path.resolve()
        except OSError as exc:
            raise GeometryImportError(f"Cannot access STEP file {file_path}: {exc}") from exc

        if not gmsh.isInitialized():
            try:
                gmsh.initialize([], readConfigFiles=False, run=False, interruptible=False)
            except Exception as exc:
                raise GeometryImportError(f"Could not initialize Gmsh: {exc}") from exc
            self._owns_gmsh = True

        model_name = f"STEP_{path.stem[:48]}_{uuid.uuid4().hex[:8]}"
        try:
            gmsh.model.add(model_name)
            self._model_name = model_name
            gmsh.option.setNumber("General.Terminal", 0)
            # Import all dimensions, then collect 3D solids independently.
            gmsh.model.occ.importShapes(str(path), highestDimOnly=False)
            gmsh.model.occ.synchronize()
            report = GeometryChecker.inspect(model_name)
            return ImportedGeometry(
                source_path=path,
                model_name=model_name,
                volume_tags=tuple(solid.tag for solid in report.solids),
                report=report,
            )
        except Exception as exc:
            self.close()
            if isinstance(exc, GeometryImportError):
                raise
            raise GeometryImportError(f"Failed to import STEP file {path}: {exc}") from exc

    def close(self) -> None:
        """Remove this model and finalize Gmsh if this object initialized it."""
        if self._model_name is not None:
            if gmsh.isInitialized() and self._model_name in gmsh.model.list():
                gmsh.model.setCurrent(self._model_name)
                gmsh.model.remove()
            self._model_name = None
        if self._owns_gmsh and gmsh.isInitialized():
            gmsh.finalize()
        self._owns_gmsh = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

