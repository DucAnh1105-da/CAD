# 3D Mesh Generator

Desktop application for importing a single mechanical part from STEP, checking its solids, creating a first-order tetrahedral mesh, viewing the result in a native PySide6 OpenGL viewport, and exporting the mesh. It does not assign engineering materials or loads, and it does not run a finite-element solver. Version 0.1.1 adds a parametric structured mesher for stepped shafts (`cad.meshing.StructuredShaftMesher`) and lazy imports so the mesh validator and CDB/INP/BDF exporters work without Gmsh.

## Requirements

- 64-bit CPython 3.14
- Windows with a graphics driver that provides an OpenGL context
- Qt 6 through PySide6; the renderer requests an OpenGL 3.3 Core Profile context
- `uv` for environment and project management

The application uses `QOpenGLWidget`, Qt's OpenGL functions, and NumPy. A valid context is subject to the installed graphics driver and the Windows environment's native-library policy.

Create the dedicated environment and install the project plus development tools from the project root:

```powershell
uv venv --python 3.14 .venv-cad
uv pip install --python .\.venv-cad\Scripts\python.exe --editable . --group dev
```

This installs the project editable into `.venv-cad`. Runtime dependencies are declared in `[project].dependencies`; pytest, Ruff, and coverage are declared in the `dev` dependency group. The environment is isolated and does not require `PYTHONPATH` or global Python packages.

Run the application with the environment's interpreter:

```powershell
.\.venv-cad\Scripts\cad.exe
```

PyCharm should use `.venv-cad\Scripts\python.exe` as the project interpreter. After dependency declarations change, repeat the `uv pip install` command above and refresh the interpreter packages in PyCharm.

## Use

1. Choose **Open CAD** and select one `.step` or `.stp` part.
2. Review the solid count, bounding box, and geometry status.
3. Enter a positive element size in the STEP file coordinate units.
4. Select the Gmsh 3D algorithm and choose **Generate Mesh**.
5. Toggle **Show geometry** and **Show mesh** independently. Geometry edges can also be toggled separately.
6. Choose **Solid**, **Wireframe**, or **Solid + Edges** for the TET4 display.
7. Orbit with the left mouse button, pan with the right mouse button, and zoom with the wheel. Use **Reset View**, **Fit Model**, or a Front/Back/Top/Bottom/Left/Right/Isometric preset as needed.
8. Choose **Export Mesh** and select MSH, ANSYS CDB, Abaqus INP, or Nastran BDF.

The 3D algorithm choices are Delaunay, Frontal, MMG3D, and HXT. The initial release fixes element order to one and exports four-node tetrahedra.

## Geometry and units

The importer preserves each volume separately and does not fuse, heal, scale, or convert the imported geometry. Length units are not inferred from the STEP coordinates; element size and reported dimensions use those same coordinates. Gmsh surface previewing, 3D meshing, and CPU-side render-scene preparation run in a worker thread. The GUI thread owns the `QOpenGLWidget` and all OpenGL resource updates.

STEP surfaces and TET4 boundary faces share one scene transform so the two layers remain aligned. The renderer consumes NumPy arrays and does not retain Gmsh model or entity handles.

## Export formats

- **MSH**: Gmsh mesh via meshio.
- **CDB**: ANSYS MAPDL NBLOCK/EBLOCK with SOLID285 four-node tetrahedra.
- **INP**: Abaqus nodes and C3D4 elements.
- **BDF**: Nastran GRID and CTETRA entries.

Exporters validate node IDs, element IDs, connectivity, finite coordinates, and non-degenerate tetrahedron volumes before writing. The CDB exporter writes mesh records and the SOLID285 type declaration; it does not define material properties or analysis settings.

## Tests and lint

Run verification with the isolated `.venv-cad` environment. The verifier removes inherited `PYTHONPATH`/`PYTHONHOME`, checks `venv.cfg`, import paths, required dependency versions and `pip check`, and requires a working Windows Qt/OpenGL context:

```powershell
$python = ".\.venv-cad\Scripts\python.exe"
& $python -m pytest tests -v
& $python -m ruff check src tests
& $python -m coverage run --branch --source=src/cad -m pytest tests -v
& $python -m coverage report --show-missing
.\verify.ps1
```

The suite includes unit tests, Gmsh/STEP integration tests, and a real Windows Qt/OpenGL context test. The OpenGL test must use the Windows Qt backend; an offscreen run cannot establish native rendering. `verify.ps1` writes a unique Markdown report and per-command logs under `reports/`, preserves old reports, uses finite timeouts, reports skip reasons and exit codes, and returns nonzero when a required check fails or cannot run. It never installs packages or falls back to global Python/tools.

Gmsh stability stress is optional and runs full pytest serially in fresh Python processes. Each iteration gets an individual report and log; no failed iteration is retried:

```powershell
.\verify.ps1 -GmshStressRuns 2 -StressTimeoutSeconds 1800
```

Use `-TimeoutSeconds` to set the timeout for regular verification commands. Stress mode defaults to zero runs so ordinary verification stays fast. To verify the nonzero exit path safely without modifying application tests or forcing a native crash, pass a different interpreter path; the verifier rejects it and records `COMMAND_ERROR`:

```powershell
pwsh -NoProfile -File .\verify.ps1 -PythonPath .\.venv-cad\Scripts\pythonw.exe
if ($LASTEXITCODE -eq 0) { throw "Verifier unexpectedly returned success." }
```

## Structured shaft meshing (version 0.1.1)

```python
from cad.meshing import MeshValidator, ShaftSegment, StructuredShaftMesher
from cad.export import InpExporter

mesh = StructuredShaftMesher([ShaftSegment(-15, 15, 90), ShaftSegment(15, 132, 92)], 6.0, "shaft").generate()
print(MeshValidator.validate(mesh).mean_tet_quality)
InpExporter.export(mesh, "shaft.inp")
```

## Project layout

- `src/cad/geometry/`: STEP import and geometry checks
- `src/cad/meshing/`: settings, mesh data, Gmsh generator, and validator
- `src/cad/gui/`: PySide6 window, worker thread, settings/results panels, and OpenGL renderer
- `src/cad/export/`: separate exporters for each mesh format
- `src/cad/meshing/structured.py`: parametric structured TET4 meshers (stepped shaft, box)
