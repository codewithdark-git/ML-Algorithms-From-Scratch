"""Tests for Chapter 8, Exercise 6: Correlated Features."""

from pathlib import Path

import numpy as np
import pytest

from ml_from_scratch import GaussianNB


@pytest.fixture(scope="module")
def rows(solution):
    return {r["noise"]: r for r in solution.noise_sweep((0.1, 2.0, 10.0), seeds=(0, 1, 2))}


def test_data_follows_the_recipe(solution) -> None:
    X, y = solution.make_correlated_data(20_000, noise=0.5, seed=0)
    rest = X[:, 1] - 2 * X[:, 0]
    assert rest.std() == pytest.approx(0.5, abs=0.02)
    assert X[y == 1, 0].mean() == pytest.approx(1, abs=0.05)
    assert X[y == 0, 0].mean() == pytest.approx(-1, abs=0.05)


def test_zero_noise_copies_the_feature(solution) -> None:
    """Edge case: x2 = 2 x1 exactly doubles the log-odds and keeps every prediction."""
    X, y = solution.make_correlated_data(400, noise=0.0, seed=1)
    one = GaussianNB().fit(X[:, :1], y)
    two = GaussianNB().fit(X, y)
    prior = np.log(one.class_prior_[1] / one.class_prior_[0])

    def log_odds(model, data):
        log_proba = model.predict_log_proba(data)
        return log_proba[:, 1] - log_proba[:, 0] - prior

    np.testing.assert_allclose(log_odds(two, X), 2 * log_odds(one, X[:, :1]), rtol=1e-5, atol=1e-5)


def test_logistic_regression_reaches_the_best_accuracy(rows) -> None:
    for r in rows.values():
        assert r["lr_accuracy"] == pytest.approx(0.8413, abs=0.01)  # Phi(1)


def test_correlation_inside_a_class_matches_the_formula(rows) -> None:
    for noise, r in rows.items():
        assert r["correlation"] == pytest.approx(2 / np.sqrt(4 + noise**2), abs=0.015)


def test_accuracy_cost_is_small_and_largest_at_medium_noise(rows) -> None:
    cost = {noise: r["lr_accuracy"] - r["nb_accuracy"] for noise, r in rows.items()}
    assert abs(cost[0.1]) < 0.005
    assert 0.005 < cost[2.0] < 0.03
    assert cost[2.0] > cost[0.1] and cost[2.0] > cost[10.0]


def test_probabilities_suffer_most_when_the_copy_is_exact(rows) -> None:
    excess = [rows[noise]["nb_loss"] - rows[noise]["lr_loss"] for noise in (0.1, 2.0, 10.0)]
    assert excess[0] > 0.04
    assert excess[0] > excess[1] > excess[2]


def test_evaluate_by_hand(solution) -> None:
    class Fixed:
        def predict_proba(self, X):
            return np.array([[0.2, 0.8], [0.4, 0.6]])

    accuracy, loss = solution.evaluate(Fixed(), np.zeros((2, 2)), np.array([1, 0]))
    assert accuracy == 0.5
    assert loss == pytest.approx(-(np.log(0.8) + np.log(0.4)) / 2)


def test_main_runs_end_to_end(solution) -> None:
    assert len(solution.main()) == len(solution.NOISES)
    assert Path(solution.FIGURE_PATH).stat().st_size > 1000


def test_starter_runs_to_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out
