"""Tests for Chapter 10, Exercise 6: Nonlinear Boundary."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def results(solution):
    X, y = solution.make_circle_data(n_samples=400, seed=0)
    X_te, y_te = solution.make_circle_data(n_samples=300, seed=1)
    return solution.fit_depths(X, y, X_te, y_te, depths=(3, 8)), X, y


def test_labels_follow_the_circle(solution) -> None:
    X, y = solution.make_circle_data(n_samples=500, seed=0)
    np.testing.assert_array_equal(y, (np.hypot(X[:, 0], X[:, 1]) < 1.0).astype(int))
    # Circle area / square area = pi / (2 * 1.6)^2 ~= 0.307.
    assert y.mean() == pytest.approx(np.pi / 3.2**2, abs=0.06)


def test_deep_tree_approximates_circle_better(results) -> None:
    (shallow, deep), _, _ = results
    assert deep["area_error"] < shallow["area_error"]
    assert deep["test_acc"] > shallow["test_acc"]
    assert deep["test_acc"] >= 0.9
    assert deep["splits"] > shallow["splits"]


def test_split_counts_are_consistent(results) -> None:
    (shallow, deep), _, _ = results
    for r in (shallow, deep):
        assert r["leaves"] == r["splits"] + 1
        assert r["splits"] <= 2 ** r["depth"] - 1
    assert shallow["splits"] >= 3  # one stump cannot bound a disc from both sides


def test_plot_is_written(solution, results) -> None:
    res, X, y = results
    assert Path(solution.plot_boundaries(res, X, y)).is_file()


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__
    X, y = starter.make_circle_data(n_samples=20)
    assert X.shape == (20, 2)
    with pytest.raises(NotImplementedError):
        starter.count_splits(None)


@pytest.mark.slow
def test_main_runs_end_to_end(solution) -> None:
    results = solution.main()
    assert [r["depth"] for r in results] == [1, 2, 3, 4, 5, 6, 8, 10]
    assert Path("figures/generated/circle_boundary_depths.png").is_file()
