from pathlib import Path

import meshio
import pytest
from _export_test_support import (
    assert_recovered_matches,
    make_empty_mesh,
    make_invalid_connectivity_mesh,
    make_mesh,
    read_bdf,
    recovered_from_meshio,
)

from cad.export import BdfExporter, MeshExportError


def test_bdf_exports_tet4_data_and_preserves_sparse_ids(tmp_path: Path) -> None:
    mesh = make_mesh()
    output = tmp_path / "nested" / "model"

    summary = BdfExporter.export(mesh, output)

    assert summary.path == (tmp_path / "nested" / "model.bdf").resolve()
    assert summary.file_format == "Nastran BDF / CTETRA"
    assert (summary.node_count, summary.element_count) == (8, 2)
    recovered = read_bdf(summary.path)
    assert recovered.element_type == "CTETRA"
    assert_recovered_matches(mesh, recovered, coordinate_atol=5e-15)

    independently_read = meshio.read(summary.path)
    assert independently_read.points.shape == (mesh.node_count, 3)
    assert independently_read.cells_dict["tetra"].shape == (mesh.element_count, 4)
    assert_recovered_matches(
        mesh,
        recovered_from_meshio(independently_read),
        coordinate_atol=5e-15,
    )


def test_bdf_overwrites_an_existing_output_file(tmp_path: Path) -> None:
    output = tmp_path / "existing.bdf"
    output.write_text("old contents", encoding="utf-8")

    BdfExporter.export(make_mesh(), output)

    assert "old contents" not in output.read_text(encoding="utf-8")
    assert len(read_bdf(output).element_ids) == 2


@pytest.mark.parametrize("mesh_factory", [make_empty_mesh, make_invalid_connectivity_mesh])
def test_bdf_rejects_invalid_mesh_without_output(tmp_path: Path, mesh_factory) -> None:
    output = tmp_path / "invalid.bdf"

    with pytest.raises(MeshExportError):
        BdfExporter.export(mesh_factory(), output)

    assert not output.exists()


def test_bdf_rejects_wrong_extension(tmp_path: Path) -> None:
    with pytest.raises(MeshExportError, match=r"Expected a \.bdf"):
        BdfExporter.export(make_mesh(), tmp_path / "wrong.inp")


def test_bdf_rejects_parent_path_that_is_a_file(tmp_path: Path) -> None:
    parent_file = tmp_path / "not-a-directory"
    parent_file.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        BdfExporter.export(make_mesh(), parent_file / "model.bdf")

    assert parent_file.read_text(encoding="utf-8") == "keep"


def test_bdf_write_failure_preserves_existing_file_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cad.export._common as common

    output = tmp_path / "protected.bdf"
    output.write_text("preserve", encoding="utf-8")

    def fail_replace(source: str, destination: Path) -> None:
        raise PermissionError("synthetic replace failure")

    monkeypatch.setattr(common.os, "replace", fail_replace)
    with pytest.raises(MeshExportError, match="synthetic replace failure"):
        BdfExporter.export(make_mesh(), output)

    assert output.read_text(encoding="utf-8") == "preserve"
    assert list(tmp_path.glob(".protected.bdf.*.tmp")) == []
