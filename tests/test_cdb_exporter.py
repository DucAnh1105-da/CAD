from pathlib import Path

import pytest
from _export_test_support import (
    assert_recovered_matches,
    make_empty_mesh,
    make_invalid_connectivity_mesh,
    make_mesh,
    read_cdb,
)

from cad.export import CdbExporter, MeshExportError
from cad.meshing.mesh_data import MeshData


def test_cdb_exports_tet4_records_and_preserves_sparse_ids(tmp_path: Path) -> None:
    mesh = make_mesh()
    summary = CdbExporter.export(mesh, tmp_path / "nested" / "model")

    assert summary.path == (tmp_path / "nested" / "model.cdb").resolve()
    assert summary.file_format == "ANSYS MAPDL CDB / SOLID285"
    assert (summary.node_count, summary.element_count) == (8, 2)
    content = summary.path.read_text(encoding="utf-8")
    assert "ET,1,285" in content
    assert "NBLOCK,6,SOLID,205,8" in content
    assert "EBLOCK,19,SOLID,9005,2" in content
    recovered = read_cdb(summary.path)
    assert recovered.element_type == "SOLID285"
    assert_recovered_matches(mesh, recovered, coordinate_atol=5e-13)


def test_cdb_overwrites_an_existing_output_file(tmp_path: Path) -> None:
    output = tmp_path / "existing.cdb"
    output.write_text("old contents", encoding="utf-8")

    CdbExporter.export(make_mesh(), output)

    assert "old contents" not in output.read_text(encoding="utf-8")
    assert len(read_cdb(output).element_ids) == 2


@pytest.mark.parametrize("mesh_factory", [make_empty_mesh, make_invalid_connectivity_mesh])
def test_cdb_rejects_invalid_mesh_without_output(tmp_path: Path, mesh_factory) -> None:
    output = tmp_path / "invalid.cdb"

    with pytest.raises(MeshExportError):
        CdbExporter.export(mesh_factory(), output)

    assert not output.exists()


def test_cdb_rejects_ids_that_exceed_fixed_width(tmp_path: Path) -> None:
    mesh = make_mesh()
    tags = mesh.node_tags.copy()
    tags[0] = 1_000_000_000
    connectivity = mesh.tetrahedra.copy()
    connectivity[0, 0] = 1_000_000_000
    large_id_mesh = MeshData(
        model_name=mesh.model_name,
        node_tags=tags,
        node_coordinates=mesh.node_coordinates,
        element_tags=mesh.element_tags,
        tetrahedra=connectivity,
        element_size=mesh.element_size,
        algorithm=mesh.algorithm,
    )

    with pytest.raises(MeshExportError, match="IDs up to 999,999,999"):
        CdbExporter.export(large_id_mesh, tmp_path / "large.cdb")


def test_cdb_rejects_wrong_extension(tmp_path: Path) -> None:
    with pytest.raises(MeshExportError, match=r"Expected a \.cdb"):
        CdbExporter.export(make_mesh(), tmp_path / "wrong.bdf")


def test_cdb_rejects_parent_path_that_is_a_file(tmp_path: Path) -> None:
    parent_file = tmp_path / "not-a-directory"
    parent_file.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        CdbExporter.export(make_mesh(), parent_file / "model.cdb")

    assert parent_file.read_text(encoding="utf-8") == "keep"


def test_cdb_write_failure_preserves_existing_file_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cad.export._common as common

    output = tmp_path / "protected.cdb"
    output.write_text("preserve", encoding="utf-8")

    def fail_replace(source: str, destination: Path) -> None:
        raise PermissionError("synthetic replace failure")

    monkeypatch.setattr(common.os, "replace", fail_replace)
    with pytest.raises(MeshExportError, match="synthetic replace failure"):
        CdbExporter.export(make_mesh(), output)

    assert output.read_text(encoding="utf-8") == "preserve"
    assert list(tmp_path.glob(".protected.cdb.*.tmp")) == []
