"""Check the reader-facing contract without importing or running Jupyter."""

import ast
import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from model_test.run_paths import create_run_directory


MODEL_TEST = Path(__file__).resolve().parents[1] / "src" / "model_test"
CATEGORIES = ("neural_forecast", "llm_forecast", "tpp_forecast", "lifecycle_forecast")
STAGES = ("train", "test", "model_analysis")
MODEL_DIRS = sorted(path for category in CATEGORIES for path in (MODEL_TEST / category).iterdir()
                    if path.is_dir() and not path.name.startswith((".", "_")))


def _source(cell: dict) -> str:
    source = cell["source"]
    return source if isinstance(source, str) else "".join(source)


def test_model_folders_are_grouped_and_have_all_three_notebooks() -> None:
    assert {path.name for path in MODEL_TEST.iterdir() if path.is_dir()
            and not path.name.startswith((".", "_"))} == set(CATEGORIES)
    assert {path.parent.name for path in MODEL_DIRS} == set(CATEGORIES)
    assert len({path.name for path in MODEL_DIRS}) == len(MODEL_DIRS)
    for model_dir in MODEL_DIRS:
        assert {path.stem for path in model_dir.glob("*.ipynb")} == set(STAGES), model_dir


@pytest.mark.parametrize("model_dir", MODEL_DIRS, ids=lambda p: p.relative_to(MODEL_TEST).as_posix())
@pytest.mark.parametrize("stage", STAGES)
def test_notebook_has_markdown_before_each_python_cell(model_dir: Path, stage: str) -> None:
    model_key = model_dir.name
    path = model_dir / f"{stage}.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    cells = notebook["cells"]
    assert cells[0]["cell_type"] == "markdown" and _source(cells[0]).lstrip().startswith("# ")

    # Execution and saved outputs are optional; the layout and valid code are not.
    code_cells = [index for index, cell in enumerate(cells) if cell["cell_type"] == "code"]
    assert code_cells, f"{path.name} contains no executable steps"
    for index in code_cells:
        preceding = cells[index - 1]
        assert preceding["cell_type"] == "markdown" and _source(preceding).strip(), (
            f"{model_key}/{stage}: code cell {index + 1} needs its own Markdown explanation"
        )
        cell = cells[index]
        assert _source(cell).strip(), f"{model_key}/{stage}: empty code cell {index + 1}"
        ast.parse(_source(cell), filename=f"{model_key}/{stage}:cell{index + 1}")
        assert not any(output["output_type"] == "error" for output in cell.get("outputs", [])), (
            f"{model_key}/{stage}: code cell {index + 1} contains a saved execution error"
        )


@pytest.mark.parametrize("model_dir", MODEL_DIRS, ids=lambda p: p.relative_to(MODEL_TEST).as_posix())
@pytest.mark.parametrize("stage", ("train", "test"))
@pytest.mark.parametrize("override", (None, "custom/checkpoints"))
def test_notebook_resolves_checkpoint_directory(
    model_dir: Path, stage: str, override: str | None, tmp_path: Path, monkeypatch
) -> None:
    path = model_dir / f"{stage}.ipynb"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    # Execute only path configuration, not model imports or training.
    names = {"model_key", "configured_dir", "override", "artifact_dir", "checkpoints"}
    assignments = [
        node
        for cell in cells if cell["cell_type"] == "code"
        for node in ast.parse(_source(cell)).body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id in names for target in node.targets)
    ]
    assert assignments
    if override is None:
        monkeypatch.delenv("MODEL_TEST_ARTIFACT_DIR", raising=False)
    else:
        monkeypatch.setenv("MODEL_TEST_ARTIFACT_DIR", override)
    scope = {"Path": Path, "os": os, "repo_root": tmp_path, "repo": tmp_path, "root": tmp_path,
             "src_dir": tmp_path / "src", "src": tmp_path / "src"}
    exec(compile(ast.Module(body=assignments, type_ignores=[]), f"<{model_dir.name}/{stage} paths>", "exec"), scope)
    expected = tmp_path / (override or f"src/model_test/{model_dir.parent.name}/{model_dir.name}/checkpoints")
    assert scope.get("artifact_dir", scope.get("checkpoints")) == expected.resolve()


def test_run_directory_uses_start_time_and_preserves_earlier_checkpoints(tmp_path: Path) -> None:
    checkpoints = tmp_path / "checkpoints"
    legacy_run = checkpoints / "run-abc123"
    legacy_run.mkdir(parents=True)
    (legacy_run / "weights.pt").write_text("original", encoding="utf-8")
    time = datetime(2026, 11, 30, 10, 30, 0)

    first = create_run_directory(checkpoints, started_at=time)
    (first / "weights.pt").write_text("first", encoding="utf-8")
    second = create_run_directory(checkpoints, started_at=time)
    third = create_run_directory(checkpoints, started_at=time)
    next_second = create_run_directory(checkpoints, started_at=time + timedelta(seconds=1))

    assert [first.name, second.name, third.name, next_second.name] == [
        "2026-11-30_10-30-00",
        "2026-11-30_10-30-00_02",
        "2026-11-30_10-30-00_03",
        "2026-11-30_10-30-01",
    ]
    assert all(path.parent == checkpoints and path.is_dir() for path in (first, second, third, next_second))
    assert (first / "weights.pt").read_text(encoding="utf-8") == "first"
    assert (legacy_run / "weights.pt").read_text(encoding="utf-8") == "original"
