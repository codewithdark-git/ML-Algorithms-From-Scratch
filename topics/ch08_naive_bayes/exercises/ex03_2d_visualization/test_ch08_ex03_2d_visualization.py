"""Tests for Chapter 8, Exercise 3: 2D Visualization."""

from pathlib import Path

import numpy as np
import pytest

from ml_from_scratch import GaussianNB


def _log_odds(model, points: np.ndarray) -> np.ndarray:
    proba = model.predict_proba(points)
    return np.log(proba[:, 1]) - np.log(proba[:, 0])


@pytest.fixture(scope="module")
def split(solution):
    return solution.load_two_feature_split()


def test_naive_bayes_log_odds_are_quadratic(solution, split) -> None:
    X_train, _, y_train, _ = split
    nb = GaussianNB().fit(X_train, y_train)
    for i, step in enumerate((10.0, 0.5)):
        center = X_train.mean(axis=0)
        points = np.array([center - step * np.eye(2)[i], center, center + step * np.eye(2)[i]])
        # The second difference of a x^2 + b x + c is 2 a step^2.
        second = np.diff(_log_odds(nb, points), n=2)[0]
        assert solution.quadratic_coefficients(nb)[i] == pytest.approx(second / (2 * step**2))


def test_logistic_regression_log_odds_are_linear(solution, split) -> None:
    X_train, _, y_train, _ = split
    lr = solution.ScaledLogisticRegression().fit(X_train, y_train)
    line = np.linspace([100.0, 0.0], [190.0, 4.0], 9)
    np.testing.assert_allclose(np.diff(_log_odds(lr, line), n=2), 0, atol=1e-9)


def test_equal_variances_give_a_straight_boundary(solution) -> None:
    """Edge case: with the same spread in both classes the quadratic terms vanish."""
    base = np.array([[0.0, 0.0], [1.0, 3.0], [2.0, 1.0]])
    X = np.vstack([base, base + [4.0, 2.0]])
    nb = GaussianNB().fit(X, np.repeat([0, 1], 3))
    np.testing.assert_allclose(solution.quadratic_coefficients(nb), 0, atol=1e-12)


def test_disease_has_lower_heart_rate_and_more_st_depression(split) -> None:
    X_train, _, y_train, _ = split
    nb = GaussianNB().fit(X_train, y_train)
    assert nb.theta_[1, 0] < nb.theta_[0, 0]
    assert nb.theta_[1, 1] > nb.theta_[0, 1]


def test_main_writes_the_figure(solution) -> None:
    accuracy = solution.main()
    assert accuracy["Naive Bayes"] == pytest.approx(0.717, abs=0.02)
    assert accuracy["Logistic regression"] == pytest.approx(0.737, abs=0.02)
    assert Path(solution.FIGURE_PATH).stat().st_size > 1000


def test_starter_runs_to_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out
