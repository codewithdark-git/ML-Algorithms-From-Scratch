"""Tests for Chapter 14, Exercise 5: Heat Equation."""

import numpy as np
import pytest


class _ExactHeat:
    """Stand-in 'network' that returns the exact heat solution for alpha = 0.1."""

    def __init__(self, solution):
        self.solution = solution

    def forward(self, xt):
        return self.solution.heat_exact(xt[:, :1], xt[:, 1:], 0.1)


def test_residual_vanishes_for_exact_solution(solution) -> None:
    rng = np.random.default_rng(0)
    xt = rng.uniform(0.0, 1.0, (50, 2))
    residual = solution.heat_residual(_ExactHeat(solution), xt, alpha=0.1)
    assert np.max(np.abs(residual)) < 1e-4


def test_heat_gradient_matches_numerical_gradient(solution) -> None:
    xt_data, u_data, xt_col = solution.make_heat_data(
        n_initial=4, n_boundary=2, n_collocation=6, seed=1
    )
    nn = solution.SimpleNN([2, 3, 3, 1], random_state=1)
    _, _, grad_w, grad_b = solution.heat_loss_and_gradients(nn, xt_data, u_data, xt_col)

    def loss():
        res = solution.heat_residual(nn, xt_col)
        return float(np.mean((nn.forward(xt_data) - u_data) ** 2) + np.mean(res**2))

    num_w, num_b = solution.numerical_gradient(nn, loss)
    for analytic, numeric in zip(grad_w + grad_b, num_w + num_b):
        scale = np.max(np.abs(numeric)) + 1e-8
        assert np.max(np.abs(analytic - numeric)) / scale < 1e-3


def test_make_heat_data_shapes_and_values(solution) -> None:
    xt_data, u_data, xt_col = solution.make_heat_data(20, 10, 100, seed=0)
    assert xt_data.shape == (40, 2) and u_data.shape == (40, 1) and xt_col.shape == (100, 2)
    # First 20 rows: initial condition at t = 0; the rest: cold ends x = 0 and x = 1.
    np.testing.assert_array_equal(xt_data[:20, 1], 0.0)
    np.testing.assert_allclose(u_data[:20, 0], np.sin(np.pi * xt_data[:20, 0]))
    assert set(xt_data[20:, 0]) == {0.0, 1.0}
    np.testing.assert_array_equal(u_data[20:], 0.0)
    assert np.all((xt_col >= 0) & (xt_col <= 1))


def test_pinn_matches_exact_heat_solution(solution) -> None:
    r = solution.solve_heat(epochs=2000, seed=42)
    # Observed with Adam: MSE about 4e-6, max error about 1e-2.
    assert r["mse"] < 1e-3
    assert r["max_error"] < 0.1
    mid = r["nn"].forward(np.array([[0.5, 0.0], [0.5, 1.0]])).ravel()
    assert mid[1] == pytest.approx(np.exp(-0.1 * np.pi**2), abs=0.05)
    assert mid[1] < mid[0]


def test_unknown_optimizer_is_rejected(solution) -> None:
    with pytest.raises(ValueError):
        solution.solve_heat(epochs=1, optimizer="sgd")


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__


@pytest.mark.slow
def test_main_runs_end_to_end(solution) -> None:
    results = solution.main()
    assert results["adam"]["mse"] < results["gd"]["mse"]
