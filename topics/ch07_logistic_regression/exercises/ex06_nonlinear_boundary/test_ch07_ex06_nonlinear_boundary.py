"""Tests for Chapter 7, Exercise 6: Nonlinear Decision Boundary."""

from pathlib import Path

import numpy as np
import pytest


def test_make_circles(solution) -> None:
    X, y = solution.make_circles(n_samples=1000, noise=0.05, seed=3)
    radius = np.linalg.norm(X, axis=1)
    assert np.bincount(y).tolist() == [500, 500]
    assert radius[y == 1].mean() == pytest.approx(0.5, abs=0.02)
    assert radius[y == 0].mean() == pytest.approx(1.0, abs=0.02)
    np.testing.assert_array_equal(X, solution.make_circles(1000, 0.05, seed=3)[0])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_only_quadratic_features_separate_the_rings(solution, seed) -> None:
    X, y = solution.make_circles(seed=seed)
    X_new, y_new = solution.make_circles(seed=seed + 100)
    raw = solution.PolynomialLogisticRegression(degree=1, n_iters=500).fit(X, y)
    poly = solution.PolynomialLogisticRegression(degree=2, n_iters=500).fit(X, y)
    assert raw.score(X_new, y_new) < 0.7
    assert poly.score(X_new, y_new) > 0.95


def test_boundary_is_close_to_a_circle_between_the_rings(solution) -> None:
    X, y = solution.make_circles(n_samples=1000, seed=0)
    poly = solution.PolynomialLogisticRegression(degree=2).fit(X, y)
    radii = np.linspace(0, 1.5, 1501)
    for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        ray = radii[:, None] * np.array([[np.cos(angle), np.sin(angle)]])
        inside = poly.predict_proba(ray) >= 0.5
        assert inside[0] and not inside[-1]
        crossing = radii[np.argmin(inside)]
        assert crossing == pytest.approx(0.75, abs=0.08)  # midway between 0.5 and 1


def test_zero_noise_edge_case(solution) -> None:
    X, y = solution.make_circles(n_samples=100, noise=0.0)
    np.testing.assert_allclose(np.linalg.norm(X, axis=1), np.where(y == 1, 0.5, 1.0))
    model = solution.PolynomialLogisticRegression(degree=2, n_iters=300).fit(X, y)
    assert model.score(X, y) == 1.0


def test_main_runs_end_to_end(solution) -> None:
    accuracy = solution.main()
    assert accuracy["poly"] > accuracy["raw"] + 0.25
    assert Path(solution.FIGURE_PATH).stat().st_size > 1000


def test_starter_runs_to_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out
