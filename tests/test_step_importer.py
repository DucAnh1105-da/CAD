"""Unit tests for StepImporter path checks, model ownership and cleanup."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import gmsh
import pytest

from cad.geometry.geometry_checker import GeometryCheckReport, SolidInfo
from cad.geometry.step_importer import (
    GeometryImportError,
    ImportedGeometry,
    StepImporter,
)


class SyntheticGmshFailure(Exception):
    """Distinct failure used to exercise the import error boundary."""


def _report(model_name: str, *, with_solid: bool = True) -> GeometryCheckReport:
    if with_solid:
        solid = SolidInfo(
            tag=4,
            bounding_box=(0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
            volume=1.0,
            boundary_surface_count=6,
        )
        return GeometryCheckReport(
            model_name=model_name,
            solids=(solid,),
            bounding_box=solid.bounding_box,
            extents=(1.0, 1.0, 1.0),
            passes_basic_checks=True,
            errors=(),
            warnings=("source units preserved",),
        )
    return GeometryCheckReport(
        model_name=model_name,
        solids=(),
        bounding_box=None,
        extents=None,
        passes_basic_checks=False,
        errors=("The STEP file contains no 3D solid entities.",),
        warnings=("source units preserved",),
    )


def _mock_gmsh(
    monkeypatch: pytest.MonkeyPatch,
    *,
    initially_initialized: bool = False,
    initial_models: tuple[str, ...] = (),
    import_failure: Exception | None = None,
    initialize_failure: Exception | None = None,
) -> tuple[dict[str, object], dict[str, Mock]]:
    state: dict[str, object] = {
        "initialized": initially_initialized,
        "models": list(initial_models),
        "current": None,
    }

    def initialize(*_args: object, **_kwargs: object) -> None:
        if initialize_failure is not None:
            raise initialize_failure
        state["initialized"] = True

    def add_model(name: str) -> None:
        state["models"].append(name)  # type: ignore[union-attr]

    def set_current(name: str) -> None:
        state["current"] = name

    def remove_model() -> None:
        models = state["models"]
        current = state["current"]
        if current in models:  # type: ignore[operator]
            models.remove(current)  # type: ignore[union-attr]
        state["current"] = None

    def finalize() -> None:
        state["initialized"] = False
        state["models"].clear()  # type: ignore[union-attr]
        state["current"] = None

    def import_shapes(*_args: object, **_kwargs: object) -> list[tuple[int, int]]:
        if import_failure is not None:
            raise import_failure
        return [(3, 4)]

    actions = {
        "initialize": Mock(side_effect=initialize),
        "add": Mock(side_effect=add_model),
        "set_current": Mock(side_effect=set_current),
        "remove": Mock(side_effect=remove_model),
        "finalize": Mock(side_effect=finalize),
        "import_shapes": Mock(side_effect=import_shapes),
    }
    monkeypatch.setattr(gmsh, "isInitialized", lambda: state["initialized"])
    monkeypatch.setattr(gmsh, "initialize", actions["initialize"])
    monkeypatch.setattr(gmsh, "finalize", actions["finalize"])
    monkeypatch.setattr(gmsh.model, "add", actions["add"])
    monkeypatch.setattr(gmsh.model, "list", lambda: list(state["models"]))
    monkeypatch.setattr(gmsh.model, "setCurrent", actions["set_current"])
    monkeypatch.setattr(gmsh.model, "remove", actions["remove"])
    monkeypatch.setattr(gmsh.option, "setNumber", Mock())
    monkeypatch.setattr(gmsh.model.occ, "importShapes", actions["import_shapes"])
    monkeypatch.setattr(gmsh.model.occ, "synchronize", Mock())
    return state, actions


def _fake_checker_report(monkeypatch: pytest.MonkeyPatch, *, with_solid: bool = True) -> None:
    monkeypatch.setattr(
        "cad.geometry.step_importer.GeometryChecker.inspect",
        lambda model_name: _report(model_name, with_solid=with_solid),
    )


def test_import_returns_expected_geometry_and_context_manager_cleans_owned_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state, actions = _mock_gmsh(monkeypatch)
    _fake_checker_report(monkeypatch)
    step_path = tmp_path / "part.step"
    step_path.write_text("synthetic STEP payload", encoding="ascii")
    importer = StepImporter()

    with importer as active_importer:
        assert active_importer is importer
        geometry = active_importer.import_step(step_path)
        assert isinstance(geometry, ImportedGeometry)
        assert geometry.source_path == step_path.resolve()
        assert geometry.model_name.startswith("STEP_part_")
        assert geometry.volume_tags == (4,)
        assert geometry.report.passes_basic_checks
        assert importer.active_model_name == geometry.model_name
        assert geometry.model_name in state["models"]

    assert importer.active_model_name is None
    assert state["initialized"] is False
    assert state["models"] == []
    actions["initialize"].assert_called_once()
    actions["remove"].assert_called_once()
    actions["finalize"].assert_called_once()


@pytest.mark.parametrize(
    ("filename", "content", "error_text"),
    [
        ("missing.step", None, "does not exist"),
        ("part.iges", "payload", "Only STEP files"),
        ("empty.stp", "", "file is empty"),
    ],
    ids=["missing-file", "unsupported-extension", "empty-file"],
)
def test_rejects_invalid_step_paths_before_initializing_gmsh(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    filename: str,
    content: str | None,
    error_text: str,
) -> None:
    state, actions = _mock_gmsh(monkeypatch)
    path = tmp_path / filename
    if content is not None:
        path.write_text(content, encoding="ascii")

    with pytest.raises(GeometryImportError, match=error_text):
        StepImporter().import_step(path)

    assert state["initialized"] is False
    actions["initialize"].assert_not_called()


def test_wraps_inaccessible_step_path_as_geometry_import_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state, actions = _mock_gmsh(monkeypatch)
    path = tmp_path / "inaccessible.step"
    path.write_text("payload", encoding="ascii")
    monkeypatch.setattr(Path, "is_file", lambda _path: True)

    def deny_stat(_path: Path) -> None:
        raise PermissionError("synthetic access denial")

    monkeypatch.setattr(Path, "stat", deny_stat)

    with pytest.raises(GeometryImportError, match="Cannot access STEP file"):
        StepImporter().import_step(path)

    assert state["initialized"] is False
    actions["initialize"].assert_not_called()


def test_gmsh_initialization_failure_is_wrapped_without_model_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    failure = SyntheticGmshFailure("synthetic initialization failure")
    state, actions = _mock_gmsh(monkeypatch, initialize_failure=failure)
    step_path = tmp_path / "part.step"
    step_path.write_text("payload", encoding="ascii")

    with pytest.raises(GeometryImportError, match="Could not initialize Gmsh") as raised:
        StepImporter().import_step(step_path)

    assert raised.value.__cause__ is failure
    assert state["models"] == []
    actions["add"].assert_not_called()
    actions["finalize"].assert_not_called()


def test_gmsh_import_failure_removes_model_and_finalizes_owned_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    failure = SyntheticGmshFailure("synthetic STEP parser failure")
    state, actions = _mock_gmsh(monkeypatch, import_failure=failure)
    step_path = tmp_path / "invalid.step"
    step_path.write_text("invalid STEP payload", encoding="ascii")

    with pytest.raises(GeometryImportError, match="Failed to import STEP file") as raised:
        StepImporter().import_step(step_path)

    assert raised.value.__cause__ is failure
    assert state["initialized"] is False
    assert state["models"] == []
    actions["add"].assert_called_once()
    actions["remove"].assert_called_once()
    actions["finalize"].assert_called_once()


def test_no_solid_geometry_is_returned_with_checker_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state, actions = _mock_gmsh(monkeypatch)
    _fake_checker_report(monkeypatch, with_solid=False)
    step_path = tmp_path / "surface-only.step"
    step_path.write_text("synthetic surface payload", encoding="ascii")

    importer = StepImporter()
    geometry = importer.import_step(step_path)

    assert geometry.volume_tags == ()
    assert not geometry.report.passes_basic_checks
    assert geometry.report.solid_count == 0
    assert "The STEP file contains no 3D solid entities." in geometry.report.errors
    importer.close()
    assert state["initialized"] is False
    actions["finalize"].assert_called_once()


def test_repeated_import_on_same_instance_requires_close_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state, actions = _mock_gmsh(monkeypatch)
    _fake_checker_report(monkeypatch)
    first_path = tmp_path / "first.step"
    second_path = tmp_path / "second.step"
    first_path.write_text("first", encoding="ascii")
    second_path.write_text("second", encoding="ascii")
    importer = StepImporter()

    first = importer.import_step(first_path)
    with pytest.raises(RuntimeError, match="A STEP model is already loaded"):
        importer.import_step(second_path)
    assert actions["import_shapes"].call_count == 1
    assert state["models"] == [first.model_name]

    importer.close()
    assert state["models"] == []
    assert state["initialized"] is False


def test_importers_share_external_gmsh_without_removing_each_others_models(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state, actions = _mock_gmsh(monkeypatch, initially_initialized=True)
    _fake_checker_report(monkeypatch)
    step_path = tmp_path / "part.step"
    step_path.write_text("payload", encoding="ascii")
    first_importer, second_importer = StepImporter(), StepImporter()

    first = first_importer.import_step(step_path)
    second = second_importer.import_step(step_path)
    assert first.model_name != second.model_name
    assert set(state["models"]) == {first.model_name, second.model_name}

    first_importer.close()
    assert state["initialized"] is True
    assert state["models"] == [second.model_name]
    second_importer.close()
    assert state["initialized"] is True
    assert state["models"] == []
    actions["initialize"].assert_not_called()
    actions["finalize"].assert_not_called()


def test_context_manager_cleans_up_when_body_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state, actions = _mock_gmsh(monkeypatch)
    _fake_checker_report(monkeypatch)
    step_path = tmp_path / "part.step"
    step_path.write_text("payload", encoding="ascii")
    importer = StepImporter()

    with pytest.raises(ValueError, match="body failure"), importer:
        importer.import_step(step_path)
        raise ValueError("body failure")

    assert importer.active_model_name is None
    assert state["initialized"] is False
    assert state["models"] == []
    actions["remove"].assert_called_once()
    actions["finalize"].assert_called_once()
