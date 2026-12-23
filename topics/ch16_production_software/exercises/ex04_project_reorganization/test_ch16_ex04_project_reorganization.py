"""Tests for Chapter 16, Exercise 4: Project Reorganization."""

import pytest
import yaml


@pytest.fixture(scope="module")
def project(solution, tmp_path_factory):
    root = tmp_path_factory.mktemp("ex04") / "project"
    solution.create_project(root)
    return root


def test_every_concern_has_its_own_folder(solution, project) -> None:
    for directory in solution.DIRECTORIES:
        assert (project / directory).is_dir()
    for pattern in ("data/raw/*.csv", "src/models/*.py", "configs/*.yaml", "tests/test_*.py"):
        assert any(project.glob(pattern)), pattern


def test_training_from_the_command_line(solution, project) -> None:
    raw_before = (project / "data/raw/heart.csv").read_bytes()
    metrics = solution.train(project, "configs/train.yaml")
    # Same rows, split and settings as the pipeline of Chapter 15.
    assert (metrics["n_train"], metrics["n_test"]) == (242, 60)
    assert metrics["accuracy"] == pytest.approx(52 / 60)
    assert metrics["recall"] == pytest.approx(29 / 37)
    assert (project / "data/raw/heart.csv").read_bytes() == raw_before
    assert len((project / "data/processed/heart_clean.csv").read_text().splitlines()) == 303


def test_one_changed_line_switches_the_model(solution, project) -> None:
    config = solution.switch_implementation(project)
    old = (project / "configs/train.yaml").read_text().splitlines()
    new = (project / config).read_text().splitlines()
    assert sum(a != b for a, b in zip(old, new)) == 1 and len(old) == len(new)
    assert yaml.safe_load("\n".join(new))["model"]["implementation"] == "sklearn"
    assert solution.train(project, config)["accuracy"] == pytest.approx(52 / 60, abs=2.5 / 60)


def test_unknown_implementation_gives_a_clear_error(solution, project) -> None:
    text = (project / "configs/train.yaml").read_text()
    (project / "configs/bad.yaml").write_text(text.replace("from_scratch", "abacus"))
    with pytest.raises(RuntimeError, match="unknown implementation 'abacus'"):
        solution.train(project, "configs/bad.yaml")


def test_creating_twice_keeps_your_edits(solution, tmp_path) -> None:
    solution.create_project(tmp_path)
    config = tmp_path / "configs" / "train.yaml"
    config.write_text("edited: true\n")
    assert solution.create_project(tmp_path) == []
    assert config.read_text() == "edited: true\n"


def test_starter_lists_what_is_missing(starter, project, tmp_path) -> None:
    starter.create_folders(tmp_path)
    assert len(starter.missing_files(tmp_path)) == len(starter.REQUIRED)
    assert starter.missing_files(project) == []  # the solution satisfies the checklist


@pytest.mark.slow
def test_the_project_passes_its_own_tests(solution, project) -> None:
    result = solution.run_in_project(project, "-m", "pytest", "-q")
    assert result.returncode == 0, result.stdout
    assert "3 passed" in result.stdout
