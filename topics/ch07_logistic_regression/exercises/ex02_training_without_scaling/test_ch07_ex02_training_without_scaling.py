"""Tests for Chapter 7, Exercise 2: Training Without Scaling."""

import numpy as np
import pytest

from ml_from_scratch import LogisticRegression


@pytest.fixture(scope="module")
def result(solution):
    return solution.compare_scaling(*solution.load_heart_split(), n_iters=1500)


def test_scaled_model_converges_and_raw_model_does_not(result) -> None:
    assert result["scaled"]["iterations"] < 100
    assert result["raw"]["iterations"] is None
    assert result["raw"]["cost_history"][-1] > result["optimum"] + 0.1
    # 0.351 is the converged training loss reported in the chapter.
    assert result["optimum"] == pytest.approx(0.351, abs=0.002)


def test_raw_model_is_less_accurate(result) -> None:
    assert result["scaled"]["test_accuracy"] == pytest.approx(0.824, abs=0.015)
    assert result["raw"]["test_accuracy"] < result["scaled"]["test_accuracy"] - 0.05


def test_raw_features_are_badly_conditioned(result) -> None:
    assert result["raw"]["condition"] > 1e6
    assert result["scaled"]["condition"] < 100


def test_step_bound_separates_smooth_from_oscillating_descent(solution) -> None:
    X_train, _, y_train, _ = solution.load_heart_split()
    bound = solution.largest_safe_step(X_train)
    safe = LogisticRegression(learning_rate=0.9 * bound, n_iters=100, penalty=None)
    assert np.all(np.diff(safe.fit(X_train, y_train).cost_history_) <= 0)
    wild = LogisticRegression(learning_rate=3 * bound, n_iters=100, penalty=None)
    assert np.any(np.diff(wild.fit(X_train, y_train).cost_history_) > 0)


def test_scaled_coefficients_in_raw_units_describe_the_same_model(solution, result) -> None:
    X_train, *_ = solution.load_heart_split()
    z = (X_train - X_train.mean(axis=0)) / X_train.std(axis=0)
    difference = X_train @ result["scaled"]["coef_raw_units"] - z @ result["scaled"]["coef"]
    assert np.ptp(difference) < 1e-9  # only a constant, which the intercept absorbs


def test_iterations_to_converge_edge_cases(solution) -> None:
    assert solution.iterations_to_converge([0.7, 0.5, 0.4, 0.39], 0.39, tol=0.02) == 3
    assert solution.iterations_to_converge([0.3], 0.3) == 1
    assert solution.iterations_to_converge([0.7, 0.6], 0.3) is None


def test_starter_runs_to_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out


def test_main_runs_end_to_end(solution, capsys) -> None:
    solution.main(n_iters=1000)
    out = capsys.readouterr().out
    assert "more than 1000" in out and "chol" in out
