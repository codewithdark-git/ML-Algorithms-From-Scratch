"""Tests for Chapter 5, Exercise 3: Back-Transform Coefficients."""

import numpy as np
import pytest
from ml_from_scratch import LinearRegression, StandardScaler


def test_main_reproduces_the_values_printed_in_the_chapter(solution) -> None:
    results = solution.main()
    assert results["coef"][0] == pytest.approx(143.2, abs=0.1)
    assert results["coef"][1] == pytest.approx(20_105, abs=1)
    assert results["intercept"] == pytest.approx(63_901, abs=1)
    assert results["r2_original"] == pytest.approx(results["r2_scaled"], abs=1e-10)


def test_back_transform_equals_a_fit_on_raw_features(solution) -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4)) * [1.0, 50.0, 1e-3, 1e4] + [0.0, 500.0, 7.0, -3e4]
    y = rng.normal(size=60)
    scaler = StandardScaler().fit(X)
    model = LinearRegression().fit_normal_equation(scaler.transform(X), y)
    coef, intercept = solution.back_transform_coefficients(model, scaler)
    np.testing.assert_allclose(X @ coef + intercept, model.predict(scaler.transform(X)), atol=1e-9)
    raw, *_ = np.linalg.lstsq(np.column_stack((np.ones(60), X)), y, rcond=1e-15)
    np.testing.assert_allclose([intercept, *coef], raw, rtol=1e-6)


def test_already_standardized_features_are_unchanged(solution) -> None:
    X = np.array([[-1.0], [1.0], [-1.0], [1.0]])  # mean 0, standard deviation 1
    scaler = StandardScaler().fit(X)
    model = LinearRegression().fit_normal_equation(scaler.transform(X), 4 + 3 * X[:, 0])
    coef, intercept = solution.back_transform_coefficients(model, scaler)
    np.testing.assert_allclose([intercept, *coef], [4.0, 3.0])


def test_noise_explains_the_gap_to_the_true_values(solution) -> None:
    """Every estimate lies within 2.5 standard errors of the value that made the data."""
    results = solution.main()
    gap = np.abs([results["intercept"] - 50_000, results["coef"][0] - 150,
                  results["coef"][1] - 20_000])
    assert np.all(gap < 2.5 * results["errors"])


def test_standard_errors_by_hand(solution) -> None:
    # Line through x = -1, 0, 1 with residuals 1, -2, 1: s^2 = 6 / (3 - 2) = 6,
    # so the errors are sqrt(s^2 / n) for the intercept and sqrt(s^2 / sum(x^2)) for the slope.
    X, y = np.array([[-1.0], [0.0], [1.0]]), np.array([5.0, 2.0, 5.0])
    errors = solution.standard_errors(X, y, y_pred=np.full(3, 4.0))
    np.testing.assert_allclose(errors, [np.sqrt(6 / 3), np.sqrt(6 / 2)])


def test_starter_shows_the_first_todo(starter) -> None:
    with pytest.raises(NotImplementedError, match="TODO 1"):
        starter.main()
