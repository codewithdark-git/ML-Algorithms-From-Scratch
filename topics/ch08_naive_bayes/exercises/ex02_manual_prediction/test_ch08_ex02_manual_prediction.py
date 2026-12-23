"""Tests for Chapter 8, Exercise 2: Manual Prediction."""

import math

import numpy as np
import pytest

from ml_from_scratch import GaussianNB


@pytest.fixture(scope="module")
def heart(solution):
    return solution.load_heart_split()


def test_priors_match_the_model(solution, heart) -> None:
    X_train, _, y_train, _ = heart
    priors = solution.manual_priors(y_train)
    assert priors == {0: 421 / 820, 1: 399 / 820}  # 399 training patients have the disease
    model = GaussianNB().fit(X_train, y_train)
    np.testing.assert_allclose(list(priors.values()), model.class_prior_)


def test_log_gaussian_known_values(solution) -> None:
    assert solution.log_gaussian(0, 0, 1) == pytest.approx(-0.9189385332)
    # One standard deviation from the mean costs exactly 1/2.
    assert solution.log_gaussian(7, 5, 4) == pytest.approx(solution.log_gaussian(5, 5, 4) - 0.5)


def test_hand_worked_example(solution) -> None:
    """Class 0: mean 1, variance 1. Class 1: mean 5, variance 1. x = 3 is in the middle."""
    X = np.array([[0.0], [2.0], [4.0], [6.0]])
    scores = solution.manual_log_posteriors(X, np.array([0, 0, 1, 1]), np.array([3.0]), epsilon=0)
    expected = math.log(0.5) - 0.5 * math.log(2 * math.pi) - 2
    assert scores == pytest.approx({0: expected, 1: expected})


def test_matches_predict_and_predict_proba(solution, heart) -> None:
    X_train, X_test, y_train, _ = heart
    model = GaussianNB().fit(X_train, y_train)
    for x in X_test[:8]:
        scores = solution.manual_log_posteriors(X_train, y_train, x)
        assert max(scores, key=scores.get) == model.predict(x[None, :])[0]
        probability = 1 / (1 + math.exp(scores[0] - scores[1]))
        assert probability == pytest.approx(model.predict_proba(x[None, :])[0, 1], abs=1e-5)


def test_priors_of_a_single_class(solution) -> None:
    assert solution.manual_priors(np.array([1, 1, 1])) == {1: 1.0}


def test_main_agrees_with_the_model(solution) -> None:
    result = solution.main()
    assert result["by_hand"] == result["predicted"]


def test_starter_runs_to_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out
