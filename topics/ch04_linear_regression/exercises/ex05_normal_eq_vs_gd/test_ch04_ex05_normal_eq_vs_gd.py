"""Tests for Chapter 4, Exercise 5: Normal Equation vs Gradient Descent.

Wall times are printed by the solution but only checked loosely here, because the machine
may be busy while the tests run.
"""

import numpy as np
import pytest


@pytest.fixture(scope="module")
def data(solution):
    return solution.make_house_data()


def test_exact_fit_reproduces_the_book(solution, data) -> None:
    X, y = data
    slope, intercept = solution.fit_exact(X, y)
    assert slope == pytest.approx(195.40, abs=0.005)
    assert intercept == pytest.approx(58_751.75, abs=0.05)
    np.testing.assert_allclose([slope, intercept], np.polyfit(X.ravel(), y, 1), rtol=1e-8)


@pytest.mark.parametrize("n_samples", [100, 10_000])
def test_standardized_gradient_descent_reaches_the_exact_fit(solution, n_samples) -> None:
    X, y = solution.make_house_data(n_samples)
    np.testing.assert_allclose(
        solution.fit_gd_scaled(X, y, 500), solution.fit_exact(X, y), rtol=1e-8
    )


def test_raw_gradient_descent_has_not_learned_the_intercept(solution, data) -> None:
    slope, intercept = solution.fit_gd_raw(*data)
    assert slope == pytest.approx(220.69, abs=0.005)  # both values as printed in the book
    assert intercept == pytest.approx(10.53, abs=0.005)


def test_gap_shrinks_with_more_iterations(solution, data) -> None:
    exact = solution.fit_exact(*data)[0]
    gaps = [abs(solution.fit_gd_scaled(*data, n)[0] - exact) for n in (10, 25, 50, 100)]
    assert np.all(np.diff(gaps) < 0)


def test_noise_free_data_gives_the_true_parameters(solution) -> None:
    X, y = solution.make_house_data(20, noise=0.0)
    np.testing.assert_allclose(solution.fit_exact(X, y), (200.0, 50_000.0), rtol=1e-9)
    np.testing.assert_allclose(solution.fit_gd_scaled(X, y), (200.0, 50_000.0), rtol=1e-9)


def test_timed_returns_the_fit_and_a_positive_time(solution, data) -> None:
    params, exact_seconds = solution.timed(solution.fit_exact, *data, repeats=5)
    assert params == solution.fit_exact(*data)
    # 1,000 Python iterations against one solve: a gap of hundreds, so 5x is a safe check.
    _, gd_seconds = solution.timed(solution.fit_gd_scaled, *data, repeats=5)
    assert 0 < 5 * exact_seconds < gd_seconds


def test_starter_runs_to_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out


@pytest.mark.slow
def test_main_runs_end_to_end(solution, capsys) -> None:
    solution.main()
    assert "100,000 examples" in capsys.readouterr().out
