"""Tests for Chapter 14, Exercise 3: First Derivative Extension."""

import numpy as np
import pytest


class _Cubic:
    """Stand-in 'network' with output x^3, so u' = 3 x^2 and u'' = 6 x."""

    def forward(self, x):
        return x**3


def test_first_derivative_of_known_function(solution) -> None:
    x = np.linspace(-1.0, 1.0, 9).reshape(-1, 1)
    np.testing.assert_allclose(solution.first_derivative(_Cubic(), x), 3 * x**2, atol=1e-6)
    np.testing.assert_allclose(solution.derivative(_Cubic(), x, order=2), 6 * x, atol=1e-4)


def test_derivative_rejects_other_orders(solution) -> None:
    with pytest.raises(ValueError):
        solution.derivative(_Cubic(), np.zeros((1, 1)), order=3)


def test_first_order_gradient_matches_numerical_gradient(solution) -> None:
    rng = np.random.default_rng(1)
    nn = solution.SimpleNN([1, 4, 4, 1], random_state=1)
    x_data, u_data = np.array([[0.0]]), np.array([[1.0]])
    x_col = rng.uniform(0, 1, (6, 1))

    def a(x):
        return 2.0 * x

    def b(x):
        return 0.0 * x

    _, _, grad_w, grad_b = solution.first_order_loss_and_gradients(
        nn, x_data, u_data, x_col, a, b
    )

    def loss():
        res = solution.first_order_residual(nn, x_col, a, b)
        return solution.data_loss(nn, x_data, u_data) + float(np.mean(res**2))

    num_w, num_b = solution.numerical_gradient(nn, loss)
    for analytic, numeric in zip(grad_w + grad_b, num_w + num_b):
        scale = np.max(np.abs(numeric)) + 1e-8
        assert np.max(np.abs(analytic - numeric)) / scale < 1e-3


def test_pinn_solves_exponential_decay(solution) -> None:
    result = solution.solve_first_order(
        lambda x: 1.0 + 0.0 * x, lambda x: 0.0 * x, lambda x: np.exp(-x), 1.0, seed=42
    )
    # Observed MSE about 1e-5.
    assert result["mse"] < 1e-3
    assert result["max_error"] < 0.05
    u0 = result["nn"].forward(np.array([[0.0]])).item()
    assert u0 == pytest.approx(1.0, abs=0.02)


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__


@pytest.mark.slow
def test_main_runs_end_to_end(solution) -> None:
    results = solution.main()
    assert len(results) == 3
    assert all(r["mse"] < 1e-3 for r in results.values())
