from pathlib import Path

import numpy as np
from _export_test_support import (
    canonical_element_type,
    make_mesh,
    read_bdf,
    read_cdb,
    read_inp,
    read_msh,
)

from cad.export import BdfExporter, CdbExporter, InpExporter, MshExporter


def test_all_export_formats_preserve_equivalent_tet4_mesh(tmp_path: Path) -> None:
    mesh = make_mesh()
    exporters = (
        (BdfExporter, "mesh.bdf", read_bdf),
        (CdbExporter, "mesh.cdb", read_cdb),
        (InpExporter, "mesh.inp", read_inp),
        (MshExporter, "mesh.msh", read_msh),
    )
    recovered = []
    for exporter, filename, reader in exporters:
        summary = exporter.export(mesh, tmp_path / filename)
        recovered.append(reader(summary.path))

    reference_points = recovered[0].points
    for candidate in recovered[1:]:
        candidate_points = candidate.points[
            np.lexsort((candidate.points[:, 2], candidate.points[:, 1], candidate.points[:, 0]))
        ]
        expected_points = reference_points[
            np.lexsort((reference_points[:, 2], reference_points[:, 1], reference_points[:, 0]))
        ]
        np.testing.assert_allclose(candidate_points, expected_points, rtol=0.0, atol=5e-13)
        assert candidate.connectivity.shape == (mesh.element_count, 4)
        assert canonical_element_type(candidate.element_type) == "linear tetrahedron, 4 nodes"

    # IDs are preserved by the text formats; MSH is independently read with dense row IDs.
    for result in recovered[:3]:
        np.testing.assert_array_equal(result.node_ids, mesh.node_tags)
        np.testing.assert_array_equal(result.element_ids, mesh.element_tags)
        np.testing.assert_array_equal(result.connectivity, mesh.tetrahedra)
    assert not recovered[3].ids_preserved
