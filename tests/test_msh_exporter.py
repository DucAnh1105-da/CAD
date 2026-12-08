from pathlib import Path

import meshio
import pytest
from _export_test_support import (
    assert_recovered_matches,
    make_empty_mesh,
    make_invalid_connectivity_mesh,
    make_mesh,
    read_msh,
)

from cad.export import MeshExportError, MshExporter


def test_msh_exports_readable_tetra_mesh(tmp_path: Path) -> None:
    mesh = make_mesh()
    summary = MshExporter.export(mesh, tmp_path / "nested" / "model")

    assert summary.path == (tmp_path / "nested" / "model.msh").resolve()
    assert summary.file_format == "Gmsh MSH"
    assert (summary.node_count, summary.element_count) == (8, 2)
    recovered = read_msh(summary.path)
    assert recovered.element_type == "tetra"
    assert not recovered.ids_preserved
    assert_recovered_matches(mesh, recovered, coordinate_atol=5e-15)


def test_msh_overwrites_an_existing_output_file(tmp_path: Path) -> None:
    output = tmp_path / "existing.msh"
    output.write_text("old contents", encoding="utf-8")

    MshExporter.export(make_mesh(), output)

    assert output.read_bytes() != b"old contents"
    assert len(meshio.read(output).cells_dict["tetra"]) == 2


@pytest.mark.parametrize("mesh_factory", [make_empty_mesh, make_invalid_connectivity_mesh])
def test_msh_rejects_invalid_mesh_without_output(tmp_path: Path, mesh_factory) -> None:
    output = tmp_path / "invalid.msh"

    with pytest.raises(MeshExportError):
        MshExporter.export(mesh_factory(), output)

    assert not output.exists()


def test_msh_rejects_wrong_extension(tmp_path: Path) -> None:
    with pytest.raises(MeshExportError, match=r"Expected a \.msh"):
        MshExporter.export(make_mesh(), tmp_path / "wrong.inp")


def test_msh_rejects_parent_path_that_is_a_file(tmp_path: Path) -> None:
    parent_file = tmp_path / "not-a-directory"
    parent_file.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        MshExporter.export(make_mesh(), parent_file / "model.msh")

    assert parent_file.read_text(encoding="utf-8") == "keep"


def test_msh_write_failure_preserves_existing_file_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cad.export._common as common

    output = tmp_path / "protected.msh"
    output.write_text("preserve", encoding="utf-8")

    def fail_replace(source: str, destination: Path) -> None:
        raise PermissionError("synthetic replace failure")

    monkeypatch.setattr(common.os, "replace", fail_replace)
    with pytest.raises(MeshExportError, match="synthetic replace failure"):
        MshExporter.export(make_mesh(), output)

    assert output.read_text(encoding="utf-8") == "preserve"
    assert list(tmp_path.glob(".protected.*.msh")) == []


def test_msh_meshio_write_failure_preserves_destination_and_cleans_temp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cad.export._common as common

    output = tmp_path / "protected.msh"
    output.write_bytes(b"existing mesh bytes")

    def fail_meshio_write(*_args, **_kwargs) -> None:
        raise OSError("synthetic meshio write failure")

    monkeypatch.setattr(common.meshio, "write", fail_meshio_write)

    with pytest.raises(MeshExportError, match="synthetic meshio write failure"):
        MshExporter.export(make_mesh(), output)

    assert output.read_bytes() == b"existing mesh bytes"
    assert list(tmp_path.glob(".protected.*.msh")) == []
