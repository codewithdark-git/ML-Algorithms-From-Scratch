"""Tests for Chapter 14, Exercise 1: Different Forcing Function."""

import numpy as np
import pytest


class _Quadratic:
    """Stand-in 'network' whose output is 3 x^2, so u'' = 6 everywhere."""

    def forward(self, x):
        return 3.0 * x**2


def test_second_derivative_of_known_function(solution) -> None:
    x = np.linspace(0.0, 1.0, 11).reshape(-1, 1)
    np.testing.assert_allclose(solution.second_derivative(_Quadratic(), x), 6.0, atol=1e-4)


def test_backprop_gradient_matches_numerical_gradient(solution) -> None:
    rng = np.random.default_rng(0)
    nn = solution.SimpleNN([1, 4, 4, 1], random_state=0)
    x_data = np.array([[0.0], [1.0]])
    u_data = np.zeros((2, 1))
    x_col = rng.uniform(0, 1, (6, 1))

    def f(x):
        return -2.0 + 0.0 * x

    _, _, grad_w, grad_b = solution.loss_and_gradients(nn, x_data, u_data, x_col, f)
    num_w, num_b = solution.numerical_gradient(
        nn, lambda: solution.data_loss(nn, x_data, u_data) + solution.physics_loss(nn, x_col, f)
    )
    for analytic, numeric in zip(grad_w + grad_b, num_w + num_b):
        scale = np.max(np.abs(numeric)) + 1e-8
        assert np.max(np.abs(analytic - numeric)) / scale < 1e-2


def test_pinn_recovers_x_times_one_minus_x(solution) -> None:
    result = solution.solve_poisson(
        lambda x: -2.0 + 0.0 * x, lambda x: x * (1 - x), (0.0, 0.0), seed=42
    )
    # Observed MSE is about 1e-5; u itself peaks at 0.25.
    assert result["mse"] < 1e-3
    assert result["max_error"] < 0.05
    assert result["history"]["total"][-1] < result["history"]["total"][0]


def test_nonzero_boundary_values_are_respected(solution) -> None:
    result = solution.solve_poisson(lambda x: 0.0 * x, lambda x: 1.0 + x, (1.0, 2.0), seed=42)
    u_ends = result["nn"].forward(np.array([[0.0], [1.0]])).ravel()
    np.testing.assert_allclose(u_ends, [1.0, 2.0], atol=0.05)
    assert result["mse"] < 1e-3


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__


@pytest.mark.slow
def test_main_runs_end_to_end(solution) -> None:
    results = solution.main()
    assert len(results) == 4
    assert all(r["mse"] < 1e-2 for r in results.values())
