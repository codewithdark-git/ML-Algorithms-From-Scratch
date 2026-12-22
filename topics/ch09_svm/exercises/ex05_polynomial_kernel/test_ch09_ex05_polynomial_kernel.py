"""Tests for Chapter 9, Exercise 5: Polynomial Kernel Comparison."""

from pathlib import Path

import numpy as np
import pytest


def test_labels_follow_the_circle(solution) -> None:
    X, y = solution.make_circle_labels(500, seed=1)
    assert set(np.unique(y)) == {-1, 1}
    np.testing.assert_array_equal(y == 1, np.hypot(X[:, 0], X[:, 1]) > 1.0)


def test_degree_two_matches_the_boundary_and_degree_one_cannot(solution) -> None:
    one, two, four = solution.compare_degrees(200, n_repeats=2)
    majority = 1 - np.pi / 16  # share of the square outside the unit circle
    assert one["test_acc"] < majority + 0.03
    assert two["test_acc"] > 0.96
    # Degree 4 also contains the circle, so it stays close on the test points.
    assert four["test_acc"] == pytest.approx(two["test_acc"], abs=0.02)
    assert four["train_acc"] >= two["train_acc"]


def test_degree_two_boundary_radius_is_about_one(solution) -> None:
    model = solution.fit_degree(*solution.make_circle_labels(200, seed=0), degree=2)
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    direction = np.c_[np.cos(angles), np.sin(angles)]
    assert np.all(model.predict(0.8 * direction) == -1)
    assert np.all(model.predict(1.2 * direction) == 1)


def test_matches_sklearn(solution) -> None:
    svm = pytest.importorskip("sklearn.svm")
    X, y = solution.make_circle_labels(80, seed=2)
    X_test, _ = solution.make_circle_labels(1000, seed=3)
    ref = svm.SVC(C=solution.C, kernel="poly", degree=2, gamma=1.0, coef0=1.0).fit(X, y)
    assert np.mean(solution.fit_degree(X, y, 2).predict(X_test) == ref.predict(X_test)) > 0.99


def test_starter_shows_its_todos(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out


def test_main_runs_end_to_end(solution) -> None:
    solution.main(n_repeats=1)
    assert Path(solution.FIGURE_PATH).is_file()
