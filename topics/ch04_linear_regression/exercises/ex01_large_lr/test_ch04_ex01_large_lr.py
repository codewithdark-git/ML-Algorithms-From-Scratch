"""Tests for Chapter 4, Exercise 1: Large Learning Rate."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def data(solution):
    return solution.make_house_data()


def test_data_is_the_book_listing(data) -> None:
    np.random.seed(42)
    X = np.random.rand(100, 1) * 3000 + 500
    noise = np.random.randn(100, 1) * 30000
    y = (50000 + 200 * X + noise).ravel()
    np.testing.assert_allclose(data[0], X)
    np.testing.assert_allclose(data[1], y)


def test_rate_0_001_diverges_at_the_predicted_speed(solution, data) -> None:
    X, y = data
    costs = solution.cost_curve(X, y, 1e-3, 10_000)
    assert solution.classify(costs) == "diverged"
    assert len(costs) < 100  # overflows long before 10,000 iterations
    growth = (1 - 1e-3 * 2 / solution.stability_limit(X)) ** 2
    assert costs[5] / costs[4] == pytest.approx(growth, rel=1e-3)


def test_stability_limit_separates_the_two_regimes(solution, data) -> None:
    X, y = data
    limit = solution.stability_limit(X)
    assert 4e-7 < limit < 5e-7  # the book gives about 4.5e-7
    assert solution.classify(solution.cost_curve(X, y, 0.9 * limit, 200)) == "decreasing"
    assert solution.classify(solution.cost_curve(X, y, 1.1 * limit, 200)) == "diverged"


def test_same_rate_is_safe_on_the_standardized_feature(solution, data) -> None:
    X, y = data
    X_scaled = (X - X.mean()) / X.std()
    costs = solution.cost_curve(X_scaled, y, 1e-3, 500)
    assert len(costs) == 501
    assert costs[0] == pytest.approx(np.mean(y**2) / 2)  # half the mean squared error at w = 0
    assert solution.classify(costs) == "decreasing"


def test_classify_edge_cases(solution) -> None:
    assert solution.classify(np.array([1.0, 5.0, np.nan])) == "diverged"
    assert solution.classify(np.array([1.0, 2.0])) == "diverged"
    assert solution.classify(np.array([4.0, 1.0, 2.0, 1.0])) == "oscillating"
    assert solution.classify(np.array([4.0, 1.0, 1.0])) == "decreasing"


def test_starter_runs_to_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out


@pytest.mark.slow
def test_main_runs_end_to_end(solution, capsys) -> None:
    solution.main()
    assert "diverged" in capsys.readouterr().out
    assert Path(solution.FIGURE_PATH).is_file()
