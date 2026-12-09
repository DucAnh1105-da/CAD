import math

import numpy as np
import pytest

from cad.meshing import MeshValidator, ShaftSegment, StructuredBoxMesher, StructuredShaftMesher


def test_box_mesh_is_valid_and_fills_volume():
    mesh = StructuredBoxMesher((10.0, 20.0, 30.0), (2, 3, 4)).generate()
    report = MeshValidator.validate(mesh)
    assert report.valid
    assert mesh.element_count == 6 * 2 * 3 * 4
    assert mesh.node_count == 3 * 4 * 5
    p = mesh.node_coordinates[mesh.tetrahedra - 1]
    volume = np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0])) / 6
    assert np.all(volume > 0)                       # positive orientation
    assert volume.sum() == pytest.approx(10 * 20 * 30, rel=1e-12)


def test_stepped_shaft_mesh_quality_and_volume():
    segments = [ShaftSegment(0, 50, 40), ShaftSegment(50, 120, 50), ShaftSegment(120, 150, 36)]
    mesher = StructuredShaftMesher(segments, 4.0, "demo")
    mesh = mesher.generate()
    report = MeshValidator.validate(mesh)
    assert report.valid
    assert report.minimum_tet_quality > 0.05
    assert report.mean_tet_quality > 0.6
    p = mesh.node_coordinates[mesh.tetrahedra - 1]
    volume = np.abs(np.einsum("ij,ij->i", p[:, 1] - p[:, 0],
                              np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]))).sum() / 6
    assert volume == pytest.approx(mesher.nominal_volume, rel=0.03)
    assert np.isclose(np.hypot(mesh.node_coordinates[:, 0], mesh.node_coordinates[:, 1]), 0).any()


def test_shaft_segments_must_be_contiguous_and_valid():
    with pytest.raises(ValueError):
        StructuredShaftMesher([ShaftSegment(0, 10, 20), ShaftSegment(12, 20, 20)], 2.0)
    with pytest.raises(ValueError):
        ShaftSegment(5, 5, 10)
    with pytest.raises(ValueError):
        StructuredShaftMesher([ShaftSegment(0, 10, 20)], -1.0)
    assert ShaftSegment(0, 10, 20).volume == pytest.approx(math.pi * 100 * 10)
