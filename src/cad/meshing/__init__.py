"""3D tetrahedral meshing services.

``MeshGenerator`` needs Gmsh and is imported lazily, so the mesh data model,
validator and structured meshers can be used on machines without Gmsh.
"""

from .mesh_data import MeshData
from .mesh_settings import MeshAlgorithm, MeshSettings
from .mesh_validator import MeshValidationReport, MeshValidator
from .structured import ShaftSegment, StructuredBoxMesher, StructuredShaftMesher

__all__ = ["MeshAlgorithm", "MeshData", "MeshGenerationError", "MeshGenerator",
           "MeshSettings", "MeshValidationReport", "MeshValidator", "ShaftSegment",
           "StructuredBoxMesher", "StructuredShaftMesher"]


def __getattr__(name: str):
    if name in {"MeshGenerator", "MeshGenerationError"}:
        from . import mesh_generator

        return getattr(mesh_generator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
