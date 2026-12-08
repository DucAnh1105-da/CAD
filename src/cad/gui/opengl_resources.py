"""OpenGL shader and per-layer buffers, owned outside the scene data model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtGui import QMatrix4x4, QOpenGLContext, QOpenGLFunctions, QVector3D
from PySide6.QtOpenGL import (
    QOpenGLBuffer,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLVertexArrayObject,
)

from .opengl_geometry import MeshDisplayMode, TetrahedralGeometry, TriangleGeometry

_VERTEX_SHADER = """
#version 330 core
in vec3 a_position;
in vec3 a_normal;
uniform mat4 u_mvp;
out vec3 v_normal;
void main() {
    v_normal = a_normal;
    gl_Position = u_mvp * vec4(a_position, 1.0);
}
"""

_FRAGMENT_SHADER = """
#version 330 core
in vec3 v_normal;
uniform vec3 u_color;
uniform int u_lit;
out vec4 frag_color;
void main() {
    float illumination = 1.0;
    if (u_lit != 0) {
        vec3 light_direction = normalize(vec3(0.35, 0.65, 1.0));
        float diffuse = abs(dot(normalize(v_normal), light_direction));
        illumination = 0.22 + 0.78 * diffuse;
    }
    frag_color = vec4(u_color * illumination, 1.0);
}
"""

_GL_FLOAT = 0x1406
_GL_LINES = 0x0001
_GL_TRIANGLES = 0x0004
_VERTEX_STRIDE = 6 * 4


@dataclass(slots=True)
class _GpuBatch:
    vertex_buffer: QOpenGLBuffer
    vertex_array: QOpenGLVertexArrayObject
    vertex_count: int
    primitive: int


class OpenGLMeshResources:
    """Own GPU objects and issue draw calls while their context is current."""

    def __init__(self) -> None:
        self._functions: QOpenGLFunctions | None = None
        self._program: QOpenGLShaderProgram | None = None
        self._batches: dict[str, _GpuBatch] = {}
        self._released = False

    @property
    def initialized(self) -> bool:
        return self._program is not None

    @property
    def released(self) -> bool:
        return self._released

    def initialize(self, context: QOpenGLContext) -> None:
        if not context.isValid():
            raise RuntimeError("Qt did not create a valid OpenGL context.")

        self._functions = context.functions()
        program = QOpenGLShaderProgram()
        if not program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _VERTEX_SHADER):
            raise RuntimeError(f"Vertex shader compilation failed: {program.log()}")
        if not program.addShaderFromSourceCode(
            QOpenGLShader.ShaderTypeBit.Fragment, _FRAGMENT_SHADER
        ):
            raise RuntimeError(f"Fragment shader compilation failed: {program.log()}")
        program.bindAttributeLocation("a_position", 0)
        program.bindAttributeLocation("a_normal", 1)
        if not program.link():
            raise RuntimeError(f"OpenGL shader linking failed: {program.log()}")
        self._program = program
        self._released = False
        self._create_batch("coordinate_axes", np.zeros((6, 6), dtype=np.float32), _GL_LINES)

    def upload_scene(
        self,
        geometry: TriangleGeometry | None,
        mesh: TetrahedralGeometry | None,
        *,
        replace_geometry: bool = True,
        replace_mesh: bool = True,
    ) -> None:
        """Replace cached GPU batches; all topology preparation is already done."""
        self._require_initialized()
        if replace_geometry:
            self._clear_layer_batches("geometry_")
        if replace_mesh:
            self._clear_layer_batches("mesh_")
        if replace_geometry and geometry is not None:
            self._create_batch("geometry_surface", geometry.vertices, _GL_TRIANGLES)
            self._create_batch("geometry_edges", geometry.edges, _GL_LINES)
        if replace_mesh and mesh is not None:
            self._create_batch("mesh_surface", mesh.solid_vertices, _GL_TRIANGLES)
            self._create_batch("mesh_edges", mesh.edge_vertices, _GL_LINES)

    def draw(
        self,
        mvp: QMatrix4x4,
        *,
        show_geometry: bool,
        show_geometry_edges: bool,
        show_mesh: bool,
        mesh_mode: MeshDisplayMode,
        axis_vertices,
    ) -> None:
        self._require_initialized()
        assert self._functions is not None
        assert self._program is not None

        self._functions.glEnable(0x0B71)  # GL_DEPTH_TEST
        self._functions.glDepthFunc(0x0203)  # GL_LEQUAL for coincident surface edges
        if show_geometry:
            self._draw_batch("geometry_surface", mvp, QVector3D(0.66, 0.75, 0.82), True)
            if show_geometry_edges:
                self._draw_batch("geometry_edges", mvp, QVector3D(0.12, 0.18, 0.23), False)
        if show_mesh:
            if mesh_mode in (MeshDisplayMode.SOLID, MeshDisplayMode.SOLID_WITH_EDGES):
                self._draw_batch("mesh_surface", mvp, QVector3D(0.20, 0.55, 0.85), True)
            if mesh_mode in (MeshDisplayMode.WIREFRAME, MeshDisplayMode.SOLID_WITH_EDGES):
                self._draw_batch("mesh_edges", mvp, QVector3D(0.04, 0.08, 0.12), False)
        self._functions.glDepthFunc(0x0201)  # GL_LESS
        self._draw_axes(axis_vertices)

    def release(self) -> None:
        """Delete GPU objects. The owning context must be current."""
        if self._released:
            return
        self._clear_batches()
        if self._program is not None:
            self._program.removeAllShaders()
            self._program = None
        self._functions = None
        self._released = True

    def _create_batch(self, name: str, vertices, primitive: int) -> None:
        if vertices.size == 0:
            return
        assert self._program is not None
        vertex_buffer = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        if not vertex_buffer.create():
            raise RuntimeError(f"Could not allocate the {name} vertex buffer.")
        vertex_array = QOpenGLVertexArrayObject()
        if not vertex_array.create():
            vertex_buffer.destroy()
            raise RuntimeError(f"Could not allocate the {name} vertex array.")
        try:
            vertex_array.bind()
            if not vertex_buffer.bind():
                raise RuntimeError(f"Could not bind the {name} vertex buffer.")
            vertex_buffer.allocate(vertices.tobytes(), vertices.nbytes)
            self._program.bind()
            self._program.enableAttributeArray(0)
            self._program.setAttributeBuffer(0, _GL_FLOAT, 0, 3, _VERTEX_STRIDE)
            self._program.enableAttributeArray(1)
            self._program.setAttributeBuffer(1, _GL_FLOAT, 3 * 4, 3, _VERTEX_STRIDE)
            self._program.release()
            vertex_buffer.release()
        except Exception:
            vertex_buffer.destroy()
            vertex_array.destroy()
            raise
        finally:
            vertex_array.release()
        self._batches[name] = _GpuBatch(
            vertex_buffer, vertex_array, int(vertices.shape[0]), primitive
        )

    def _draw_batch(self, name: str, mvp: QMatrix4x4, color: QVector3D, lit: bool) -> None:
        batch = self._batches.get(name)
        if batch is None:
            return
        assert self._functions is not None
        assert self._program is not None
        if not self._program.bind():
            raise RuntimeError(f"Could not bind the OpenGL shader program: {self._program.log()}")
        self._program.setUniformValue("u_mvp", mvp)
        self._program.setUniformValue("u_color", color)
        self._program.setUniformValue("u_lit", int(lit))
        batch.vertex_array.bind()
        self._functions.glDrawArrays(batch.primitive, 0, batch.vertex_count)
        batch.vertex_array.release()
        self._program.release()

    def _draw_axes(self, vertices) -> None:
        batch = self._batches.get("coordinate_axes")
        if batch is None or vertices.shape != (6, 6):
            return
        assert self._functions is not None
        assert self._program is not None
        batch.vertex_array.bind()
        batch.vertex_buffer.bind()
        batch.vertex_buffer.allocate(vertices.tobytes(), vertices.nbytes)
        batch.vertex_buffer.release()
        if not self._program.bind():
            batch.vertex_array.release()
            raise RuntimeError(f"Could not bind the OpenGL shader program: {self._program.log()}")
        self._program.setUniformValue("u_mvp", QMatrix4x4())
        self._program.setUniformValue("u_lit", 0)
        self._functions.glDisable(0x0B71)  # GL_DEPTH_TEST: viewport overlay
        for index, color in enumerate(
            (QVector3D(0.95, 0.24, 0.20), QVector3D(0.28, 0.82, 0.38),
             QVector3D(0.25, 0.55, 1.0))
        ):
            self._program.setUniformValue("u_color", color)
            self._functions.glDrawArrays(_GL_LINES, index * 2, 2)
        self._functions.glEnable(0x0B71)
        batch.vertex_array.release()
        self._program.release()

    def _clear_batches(self) -> None:
        for batch in self._batches.values():
            batch.vertex_array.destroy()
            batch.vertex_buffer.destroy()
        self._batches.clear()

    def _clear_layer_batches(self, prefix: str) -> None:
        for name in tuple(self._batches):
            if name.startswith(prefix):
                batch = self._batches.pop(name)
                batch.vertex_array.destroy()
                batch.vertex_buffer.destroy()

    def _require_initialized(self) -> None:
        if not self.initialized or self._released:
            raise RuntimeError("OpenGL resources are not initialized.")
