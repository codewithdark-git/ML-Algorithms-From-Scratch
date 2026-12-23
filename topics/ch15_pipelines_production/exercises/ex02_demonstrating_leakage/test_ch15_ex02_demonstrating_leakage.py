"""Tests for Chapter 15, Exercise 2: Demonstrating Leakage."""

import numpy as np
import pytest
from ml_from_scratch import train_test_split


@pytest.fixture(scope="module")
def heart(solution):
    return solution.load_heart_unique()


def test_data_has_no_repeats_and_one_means_disease(heart) -> None:
    X, y = heart
    assert X.shape == (302, 13)
    assert y.sum() == 138
    assert len(np.unique(np.column_stack([X, y]), axis=0)) == len(y)


def test_scalers_see_the_right_rows(solution, heart) -> None:
    X, y = heart
    _, scaler_ok = solution.correct_accuracy(X, y, seed=5)
    _, scaler_leak = solution.leaky_accuracy(X, y, seed=5)
    X_train, _, _, _ = train_test_split(X, y, test_size=0.2, random_state=5)
    np.testing.assert_allclose(scaler_ok.mean_, X_train.mean(axis=0))
    np.testing.assert_allclose(scaler_ok.scale_, X_train.std(axis=0))
    np.testing.assert_allclose(scaler_leak.mean_, X.mean(axis=0))
    assert not np.allclose(scaler_ok.mean_, scaler_leak.mean_)


def test_leak_moves_the_average_by_less_than_one_patient(solution, heart) -> None:
    res = solution.compare_over_splits(*heart, n_splits=4)
    np.testing.assert_allclose(res["difference"], res["leaky"] - res["correct"])
    assert res["correct"].mean() > 0.75  # well above the 0.54 of "everyone is healthy"
    assert abs(res["difference"].mean()) < 1 / 60


def test_no_difference_when_both_scalers_learn_the_same_numbers(solution) -> None:
    # Edge case: a constant column has the same mean and spread in every subset.
    X = np.full((20, 1), 3.0)
    y = np.array([0, 1] * 10)
    acc_ok, scaler_ok = solution.correct_accuracy(X, y, seed=0, test_size=0.5)
    acc_leak, scaler_leak = solution.leaky_accuracy(X, y, seed=0, test_size=0.5)
    np.testing.assert_allclose(scaler_ok.mean_, scaler_leak.mean_)
    assert acc_ok == acc_leak


def test_starter_is_importable(starter) -> None:
    assert starter.EXPECTED_DIFFERENCE is None
    with pytest.raises(NotImplementedError, match="TODO"):
        starter.leaky_accuracy(np.zeros((4, 1)), np.array([0, 1, 0, 1]), seed=0)


@pytest.mark.slow
def test_leaked_version_is_not_always_higher(solution, heart) -> None:
    diff = solution.compare_over_splits(*heart)["difference"]
    assert len(diff) == 20
    assert abs(diff.mean()) < 0.01
    assert diff.min() < 0 < diff.max()


@pytest.mark.slow
def test_main_runs_end_to_end(solution, capsys) -> None:
    solution.main()
    assert "Average difference" in capsys.readouterr().out
