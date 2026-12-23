"""Tests for Chapter 16, Exercise 7: CI/CD Integration."""

import numpy as np
import pytest
import yaml


@pytest.fixture(scope="module")
def trained(solution):
    context = {}
    solution.train(context)
    return context


def test_run_stops_at_the_first_failure(solution) -> None:
    calls = []

    def ok(context):
        calls.append("ok")
        context["value"] = 1
        return "fine"

    def crash(context):
        calls.append(context["value"])
        raise ZeroDivisionError("broken check")

    results = solution.run_stages([("a", ok), ("b", crash), ("c", ok)], {})
    assert calls == ["ok", 1]
    assert [(r.name, r.passed) for r in results] == [("a", True), ("b", False)]
    assert "broken check" in results[-1].message


def test_model_stages_pass_on_the_heart_data(solution, trained, tmp_path) -> None:
    stages = [s for s in solution.STAGES if s[0] in ("quality", "save_and_load", "unusual_inputs")]
    results = solution.run_stages(stages, {**trained, "output_dir": tmp_path})
    assert [r.passed for r in results] == [True] * 3, results
    assert (tmp_path / "model.pkl").is_file()


def test_quality_gate_rejects_a_bad_model(solution, trained) -> None:
    with pytest.raises(solution.CheckFailed, match="below 0.99"):
        solution.quality({**trained, "min_cv_accuracy": 0.99})
    shuffled = np.random.default_rng(0).permutation(trained["y_train"])
    with pytest.raises(solution.CheckFailed, match="below 0.75"):
        solution.quality({**trained, "y_train": shuffled})


def test_unusual_inputs_catches_a_model_that_returns_nan(solution, trained) -> None:
    class Broken:
        def predict_proba(self, X):
            return np.full((len(X), 2), 0.5) + 0 * X[:, :2] + 0 * X[:, 4:5]  # nan spreads

    with pytest.raises(solution.CheckFailed, match="missing value"):
        solution.unusual_inputs({**trained, "model": Broken()})


def test_stage_order(solution) -> None:
    assert [name for name, _ in solution.STAGES] == [
        "style", "tests", "train", "quality", "save_and_load", "unusual_inputs",
    ]  # fmt: skip


def test_workflow_file_runs_this_script(solution, tmp_path) -> None:
    loaded = yaml.safe_load(solution.write_workflow(tmp_path / "w" / "ci.yaml").read_text())
    assert set(loaded["on"]) == {"push", "pull_request"}
    commands = [step.get("run", "") for step in loaded["jobs"]["checks"]["steps"]]
    script = commands[-1].removeprefix("python ")
    assert (solution.REPO_ROOT / script).is_file()
    assert any("pip install" in command for command in commands)


def test_main_exits_with_1_after_a_failure(solution, monkeypatch, capsys) -> None:
    def bad(context):
        raise solution.CheckFailed("no")

    monkeypatch.setattr(solution, "STAGES", (("bad", bad), ("never", bad)))
    with pytest.raises(SystemExit) as error:
        solution.main()
    assert error.value.code == 1
    assert "not run: never" in capsys.readouterr().out


def test_starter_is_importable(starter) -> None:
    with pytest.raises(NotImplementedError, match="TODO"):
        starter.run_stages(starter.STAGES, {})


@pytest.mark.slow
def test_main_runs_end_to_end(solution, capsys) -> None:
    solution.main()
    out = capsys.readouterr().out
    assert out.count("passed") >= len(solution.STAGES)
    assert "FAILED" not in out
