from pathlib import Path

import meshio
import pytest
from _export_test_support import (
    assert_recovered_matches,
    make_empty_mesh,
    make_invalid_connectivity_mesh,
    make_mesh,
    read_inp,
    recovered_from_meshio,
)

from cad.export import InpExporter, MeshExportError


def test_inp_exports_c3d4_data_and_preserves_sparse_ids(tmp_path: Path) -> None:
    mesh = make_mesh()
    summary = InpExporter.export(mesh, tmp_path / "nested" / "model")

    assert summary.path == (tmp_path / "nested" / "model.inp").resolve()
    assert summary.file_format == "Abaqus INP / C3D4"
    assert (summary.node_count, summary.element_count) == (8, 2)
    recovered = read_inp(summary.path)
    assert recovered.element_type == "C3D4"
    assert_recovered_matches(mesh, recovered, coordinate_atol=5e-15)

    independently_read = meshio.read(summary.path)
    assert independently_read.points.shape == (mesh.node_count, 3)
    assert independently_read.cells_dict["tetra"].shape == (mesh.element_count, 4)
    assert_recovered_matches(
        mesh,
        recovered_from_meshio(independently_read),
        coordinate_atol=5e-15,
    )


def test_inp_overwrites_an_existing_output_file(tmp_path: Path) -> None:
    output = tmp_path / "existing.inp"
    output.write_text("old contents", encoding="utf-8")

    InpExporter.export(make_mesh(), output)

    assert "old contents" not in output.read_text(encoding="utf-8")
    assert len(read_inp(output).element_ids) == 2


@pytest.mark.parametrize("mesh_factory", [make_empty_mesh, make_invalid_connectivity_mesh])
def test_inp_rejects_invalid_mesh_without_output(tmp_path: Path, mesh_factory) -> None:
    output = tmp_path / "invalid.inp"

    with pytest.raises(MeshExportError):
        InpExporter.export(mesh_factory(), output)

    assert not output.exists()


def test_inp_rejects_wrong_extension(tmp_path: Path) -> None:
    with pytest.raises(MeshExportError, match=r"Expected a \.inp"):
        InpExporter.export(make_mesh(), tmp_path / "wrong.bdf")


def test_inp_rejects_parent_path_that_is_a_file(tmp_path: Path) -> None:
    parent_file = tmp_path / "not-a-directory"
    parent_file.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        InpExporter.export(make_mesh(), parent_file / "model.inp")

    assert parent_file.read_text(encoding="utf-8") == "keep"


def test_inp_write_failure_preserves_existing_file_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cad.export._common as common

    output = tmp_path / "protected.inp"
    output.write_text("preserve", encoding="utf-8")

    def fail_replace(source: str, destination: Path) -> None:
        raise PermissionError("synthetic replace failure")

    monkeypatch.setattr(common.os, "replace", fail_replace)
    with pytest.raises(MeshExportError, match="synthetic replace failure"):
        InpExporter.export(make_mesh(), output)

    assert output.read_text(encoding="utf-8") == "preserve"
    assert list(tmp_path.glob(".protected.inp.*.tmp")) == []
