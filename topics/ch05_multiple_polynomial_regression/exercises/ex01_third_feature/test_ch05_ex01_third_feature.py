"""Tests for Chapter 5, Exercise 1: Third Feature."""

import numpy as np
import pytest


def test_noise_free_data_gives_back_the_true_coefficients(solution) -> None:
    X, y = solution.make_house_data(noise=0.0)
    coef, intercept, r2 = solution.fit_original_units(X, y)
    np.testing.assert_allclose(coef, [150.0, 20_000.0, -2_000.0], rtol=1e-6)
    assert np.isclose(intercept, 50_000.0, rtol=1e-6)
    assert np.isclose(r2, 1.0)


def test_noisy_fit_is_the_least_squares_solution_and_near_the_truth(solution) -> None:
    X, y = solution.make_house_data(n_samples=2000, random_state=1)
    coef, intercept, _ = solution.fit_original_units(X, y)
    exact, *_ = np.linalg.lstsq(np.column_stack((np.ones(len(y)), X)), y, rcond=None)
    np.testing.assert_allclose([intercept, *coef], exact, rtol=1e-6)
    assert abs(coef[0] - 150) < 5 and abs(coef[1] - 20_000) < 3_000
    assert -2_300 < coef[2] < -1_700


def test_constant_feature_gets_no_weight(solution) -> None:
    """If every house has the same age, age cannot explain any price difference."""
    X, y = solution.make_house_data(noise=0.0)
    y = y + 2_000 * X[:, 2]  # remove the effect of age, then make age constant
    X[:, 2] = 10.0
    coef, intercept, _ = solution.fit_original_units(X, y)
    np.testing.assert_allclose(coef, [150.0, 20_000.0, 0.0], atol=1e-2)
    assert np.isclose(intercept, 50_000.0, rtol=1e-6)


def test_main_reports_a_negative_age_effect(solution, capsys) -> None:
    results = solution.main()
    assert results["coef"][2] < 0
    np.testing.assert_allclose(results["coef"], results["exact"].coef_, rtol=1e-6)
    assert "age" in capsys.readouterr().out


def test_starter_shows_the_first_todo(starter) -> None:
    with pytest.raises(NotImplementedError, match="TODO 1"):
        starter.main()
