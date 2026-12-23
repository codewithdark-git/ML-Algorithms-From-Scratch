"""Tests for Chapter 5, Exercise 6: Interaction Terms."""

from pathlib import Path

import numpy as np
import pytest


def test_add_interaction_appends_the_product(solution) -> None:
    X = np.array([[2.0, 3.0], [-1.0, 4.0], [0.0, 5.0]])
    np.testing.assert_array_equal(solution.add_interaction(X)[:, 2], [6.0, -4.0, 0.0])
    np.testing.assert_array_equal(solution.add_interaction(X)[:, :2], X)


@pytest.mark.parametrize("mean", [0.0, 2.0])
def test_noise_free_rule_is_recovered_with_the_interaction(solution, mean) -> None:
    X, y = solution.make_interaction_data(feature_mean=mean, noise=0.0)
    results = solution.compare_models(X, y)
    np.testing.assert_allclose(results["with"]["coef"], [5.0, 3.0, 2.0], atol=0.02)
    assert results["with"]["r2"] > 0.9999 > results["without"]["r2"]


def test_without_the_term_the_main_effects_are_average_slopes(solution) -> None:
    """Near x2 = m the slope in x1 is 5 + 2m, and near x1 = m the slope in x2 is 3 + 2m."""
    for mean, slopes in ((0.0, [5.0, 3.0]), (2.0, [9.0, 7.0])):
        X, y = solution.make_interaction_data(n_samples=4000, feature_mean=mean)
        coef = solution.compare_models(X, y, n_iters=2000)["without"]["coef"]
        np.testing.assert_allclose(coef, slopes, atol=0.3)


def test_the_term_does_not_help_when_there_is_no_interaction(solution) -> None:
    X, _ = solution.make_interaction_data()
    results = solution.compare_models(X, 5 * X[:, 0] + 3 * X[:, 1])
    np.testing.assert_allclose(results["with"]["coef"], [5.0, 3.0, 0.0], atol=1e-6)
    assert results["with"]["r2"] == pytest.approx(results["without"]["r2"], abs=1e-9)


def test_main_compares_fits_and_residuals(solution) -> None:
    results = solution.main()[0.0]
    assert results["with"]["r2"] > results["without"]["r2"] + 0.05
    assert results["with"]["residuals"].std() == pytest.approx(1.0, abs=0.15)
    assert results["without"]["residuals"].std() > 1.8
    assert Path(solution.FIGURE_PATH).stat().st_size > 5_000


def test_starter_shows_the_first_todo(starter) -> None:
    with pytest.raises(NotImplementedError, match="TODO 1"):
        starter.main()
