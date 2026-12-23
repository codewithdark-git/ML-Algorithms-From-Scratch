"""Tests for Chapter 5, Exercise 4: Residual Analysis."""

from pathlib import Path

import numpy as np
import pytest


def test_main_shows_a_u_for_the_line_and_scatter_for_the_quadratic(solution) -> None:
    results = solution.main()
    linear, quadratic = results["Linear"], results["Quadratic"]
    # R^2 values printed in the chapter.
    assert linear["r2"] == pytest.approx(0.1430, abs=5e-4)
    assert quadratic["r2"] == pytest.approx(0.9367, abs=5e-4)
    # U shape: both ends positive, the middle negative, by far more than the noise.
    assert linear["bin_means"][0] > 10 and linear["bin_means"][-1] > 10
    assert linear["bin_means"][2] < -10
    # Twenty points with noise 5 average to within about 1.1 of zero.
    assert np.all(np.abs(quadratic["bin_means"]) < 3.4)
    assert quadratic["residuals"].std() == pytest.approx(5.0, abs=1.0)
    assert Path(solution.FIGURE_PATH).stat().st_size > 5_000


def test_residuals_of_a_fit_with_intercept_average_zero(solution) -> None:
    x, y = solution.make_curved_data()
    for degree in (1, 2):
        assert abs(np.mean(y - solution.fit_polynomial(x, y, degree))) < 1e-8


def test_quadratic_fits_noise_free_curve_exactly(solution) -> None:
    x = np.linspace(-5, 5, 50)
    y = 2 * x**2 + 3 * x + 10
    np.testing.assert_allclose(solution.fit_polynomial(x, y, 2), y, atol=1e-8)


def test_bin_means_follow_the_prediction_order_and_accept_uneven_groups(solution) -> None:
    y_pred = np.array([3.0, 1.0, 2.0, 5.0, 4.0])
    residuals = np.array([30.0, 10.0, 20.0, 50.0, 40.0])
    np.testing.assert_allclose(solution.binned_residual_means(y_pred, residuals, 2), [20.0, 45.0])


def test_starter_shows_the_first_todo(starter) -> None:
    with pytest.raises(NotImplementedError, match="TODO 1"):
        starter.main()
