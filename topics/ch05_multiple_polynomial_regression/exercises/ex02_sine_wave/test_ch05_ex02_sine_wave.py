"""Tests for Chapter 5, Exercise 2: Sine Wave."""

from pathlib import Path

import numpy as np
import pytest


def test_polynomial_features_are_the_powers(solution) -> None:
    X = solution.polynomial_features(np.array([0.0, 2.0, -3.0]), 3)
    np.testing.assert_array_equal(X, [[0, 0, 0], [2, 4, 8], [-3, 9, -27]])


@pytest.mark.parametrize("degree", [1, 3, 5])
def test_noise_free_polynomial_is_recovered(solution, degree) -> None:
    x = np.linspace(-1, 2, 30)
    x_new = np.array([-0.5, 0.3, 1.7])
    predicted = solution.fit_and_predict(x, 1 + 2 * x**degree, x_new, degree)
    np.testing.assert_allclose(predicted, 1 + 2 * x_new**degree, atol=1e-8)


def test_two_points_and_a_line(solution) -> None:
    """The smallest possible fit: a line through two points passes through both."""
    x, y = np.array([0.0, 1.0]), np.array([3.0, 5.0])
    np.testing.assert_allclose(solution.fit_and_predict(x, y, np.array([2.0]), 1), [7.0])


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_training_error_always_falls_but_held_out_error_does_not(solution, seed) -> None:
    rows = solution.compare_degrees(*solution.make_sine_data(random_state=seed))
    train = [row["train_rmse"] for row in rows]
    held_out = {row["degree"]: row["cv_rmse"] for row in rows}
    to_sine = {row["degree"]: row["true_rmse"] for row in rows}
    assert np.all(np.diff(train) <= 1e-10)
    assert min(held_out, key=held_out.get) == 5
    assert to_sine[5] < 0.5 * to_sine[3] and to_sine[3] < 0.5 * to_sine[1]


def test_main_draws_all_fits(solution) -> None:
    rows = solution.main()
    assert [row["degree"] for row in rows] == [1, 3, 5, 7, 9]
    assert Path(solution.FIGURE_PATH).stat().st_size > 5_000


def test_starter_shows_the_first_todo(starter) -> None:
    with pytest.raises(NotImplementedError, match="TODO 1"):
        starter.main()
