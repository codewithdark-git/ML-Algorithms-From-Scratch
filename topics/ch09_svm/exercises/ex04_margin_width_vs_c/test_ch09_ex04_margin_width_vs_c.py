"""Tests for Chapter 9, Exercise 4: Margin Width vs C."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def sweep(solution):
    X, y = solution.make_overlapping_data()
    return X, y, solution.margin_sweep(X, y)


def test_margin_narrows_as_C_grows(sweep) -> None:
    _, _, results = sweep
    assert [r["C"] for r in results] == [0.01, 0.1, 1.0, 10.0, 100.0]
    assert np.all(np.diff([r["width"] for r in results]) < 0)


def test_width_matches_sklearn_and_the_primal_solver(sweep) -> None:
    svm = pytest.importorskip("sklearn.svm")
    X, y, results = sweep
    for r in results:
        ref = svm.SVC(kernel="linear", C=r["C"]).fit(X, y)
        assert r["width"] == pytest.approx(2 / np.linalg.norm(ref.coef_), rel=1e-2)
        assert r["width_primal"] == pytest.approx(r["width"], rel=0.08)


def test_weight_vector_reproduces_the_decision_function(solution) -> None:
    X, y = solution.make_overlapping_data(60, seed=1)
    model = solution.MarginSVM(kernel="linear", C=1.0, selection="max_violation").fit(X, y)
    np.testing.assert_allclose(
        X @ model.weight_vector() + model.intercept_[0], model.decision_function(X), atol=1e-10
    )


def test_nonlinear_kernel_and_unfitted_model_are_rejected(solution) -> None:
    X, y = solution.make_overlapping_data(40)
    model = solution.MarginSVM(kernel="rbf", selection="max_violation").fit(X, y)
    with pytest.raises(ValueError, match="linear"):
        model.margin_width()
    with pytest.raises(RuntimeError, match="fit"):
        solution.MarginSVM(kernel="linear").margin_width()


def test_starter_shows_its_todos(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out


def test_main_runs_end_to_end(solution) -> None:
    solution.main()
    assert Path(solution.FIGURE_PATH).is_file()
