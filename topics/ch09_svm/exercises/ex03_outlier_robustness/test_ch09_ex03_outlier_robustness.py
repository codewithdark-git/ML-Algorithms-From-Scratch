"""Tests for Chapter 9, Exercise 3: Outlier Robustness."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def runs(solution):
    return [solution.outlier_experiment(seed) for seed in range(3)]


def test_large_C_loses_clean_accuracy(runs) -> None:
    accuracy = np.array([[r["clean_test_acc"] for r in run] for run in runs]).mean(axis=0)
    # The Bayes accuracy of the two clusters is Phi(2.5) = 0.994.
    assert accuracy[0] > 0.98 and accuracy[1] > 0.98
    assert accuracy[2] < min(accuracy[0], accuracy[1]) - 0.005


def test_only_large_C_bends_to_reach_outliers(runs) -> None:
    fitted = np.array([[r["outliers_fitted"] for r in run] for run in runs]).sum(axis=0)
    assert fitted[0] == 0
    assert fitted[2] > fitted[1]


def test_outliers_are_five_percent_of_one_class(solution) -> None:
    X, y = solution.make_clusters(200, seed=3)
    X_new, mask = solution.add_outliers(X, y, fraction=0.05, seed=3)
    assert mask.sum() == 10
    assert np.all(y[mask] == 0)
    assert np.all(X_new[mask, 0] >= 1.0)  # inside the region of class 1
    np.testing.assert_array_equal(X_new[~mask], X[~mask])


def test_zero_outliers_changes_nothing(solution) -> None:
    X, y = solution.make_clusters(40)
    X_new, mask = solution.add_outliers(X, y, fraction=0.0)
    np.testing.assert_array_equal(X_new, X)
    assert not mask.any()


def test_starter_shows_its_todos(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out


def test_main_runs_end_to_end(solution) -> None:
    solution.main(n_repeats=1)
    assert Path(solution.FIGURE_PATH).is_file()
