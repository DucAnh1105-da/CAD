# 3D Mesh Generator

Desktop application for importing a single mechanical part from STEP, checking its solids, creating a first-order tetrahedral mesh, viewing the result, and exporting the mesh. It does not assign engineering materials or loads, and it does not run a finite-element solver.

## Requirements

- 64-bit CPython 3.14
- Windows with a supported Qt/VTK graphics environment
- uv for environment and project management

Install dependencies and run the application from the project root:

    uv sync
    uv run cad

PyCharm uses the project root and its .venv interpreter. If packages were added after opening the project, run uv sync and refresh the interpreter packages in PyCharm.

## Use

1. Choose Open CAD and select one .step or .stp part.
2. Review the solid count, bounding box, and geometry status.
3. Enter a positive element size in the STEP file coordinate units.
4. Select the Gmsh 3D algorithm and choose Generate Mesh.
5. Inspect the TET4 mesh. Use Show geometry and Show mesh to toggle the two layers.
6. Choose Export Mesh and select MSH, ANSYS CDB, Abaqus INP, or Nastran BDF.

The 3D algorithm choices are Delaunay, Frontal, MMG3D, and HXT. The initial release fixes element order to one and exports four-node tetrahedra.

## Geometry and units

The importer preserves each volume separately and does not fuse, heal, scale, or convert the imported geometry. Length units are not inferred from the STEP coordinates; element size and reported dimensions use those same coordinates. Gmsh surface previewing and 3D meshing occur in a background thread so the Qt interface remains responsive.

## Export formats

- **MSH**: Gmsh mesh via meshio.
- **CDB**: ANSYS MAPDL NBLOCK/EBLOCK with SOLID285 four-node tetrahedra.
- **INP**: Abaqus nodes and C3D4 elements.
- **BDF**: Nastran GRID and CTETRA entries.

Exporters validate node IDs, element IDs, connectivity, finite coordinates, and non-degenerate tetrahedron volumes before writing. The CDB exporter writes mesh records and the SOLID285 type declaration; it does not define material properties or analysis settings.

## Project layout

- src/cad/geometry/: STEP import and geometry checks
- src/cad/meshing/: settings, mesh data, Gmsh generator, and validator
- src/cad/gui/: PySide6 window, worker thread, settings/results panels, and PyVista viewport
- src/cad/export/: separate exporters for each mesh format

If the VTK native library is blocked by Windows Application Control, the window displays a diagnostic placeholder instead of the interactive viewport. The GUI and mesh/export services can still be imported, but interactive 3D display requires VTK to load successfully.
