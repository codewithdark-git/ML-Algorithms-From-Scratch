"""Tests for Chapter 14, Exercise 7 (extra): Inverse Problem."""

import numpy as np
import pytest


def test_exact_solution_satisfies_the_equation(solution) -> None:
    class Exact:
        def forward(self, x):
            return solution.exact_solution(x, 2.0)

    x = np.linspace(0.05, 0.95, 19).reshape(-1, 1)
    np.testing.assert_allclose(2.0 * solution.second_derivative(Exact(), x), solution.f(x), atol=1e-5)


def test_observations_have_noise_only_inside_the_interval(solution) -> None:
    x, u = solution.make_observations(k_true=2.0, n_observations=8, noise_std=0.1, seed=0)
    assert x.shape == u.shape == (10, 1)
    np.testing.assert_array_equal(x[[0, -1]], [[0.0], [1.0]])
    np.testing.assert_array_equal(u[[0, -1]], 0.0)
    assert np.all(u[1:-1] != solution.exact_solution(x[1:-1], 2.0))
    x, u = solution.make_observations(n_observations=0)  # boundary values only
    np.testing.assert_array_equal(x, [[0.0], [1.0]])


def test_gradients_match_central_differences(solution) -> None:
    x_data, u_data = solution.make_observations(n_observations=3)
    x_col = np.random.default_rng(0).uniform(0, 1, (6, 1))
    nn, k, lam, eps = solution.SimpleNN([1, 4, 4, 1], random_state=0), 1.5, 0.3, 1e-5

    def total(k_value):
        d, p, *_ = solution.inverse_loss_and_gradients(nn, k_value, x_data, u_data, x_col, lam)
        return d + lam * p

    _, _, grad_w, grad_b, grad_k = solution.inverse_loss_and_gradients(
        nn, k, x_data, u_data, x_col, lam
    )
    assert grad_k == pytest.approx((total(k + eps) - total(k - eps)) / (2 * eps), rel=1e-5)
    for param, grad in zip(nn.weights + nn.biases, grad_w + grad_b):
        numeric = np.zeros_like(param)
        for idx in np.ndindex(param.shape):
            original = param[idx]
            param[idx] = original + eps
            plus = total(k)
            param[idx] = original - eps
            minus = total(k)
            param[idx] = original
            numeric[idx] = (plus - minus) / (2 * eps)
        np.testing.assert_allclose(grad, numeric, atol=1e-2 * np.max(np.abs(numeric)) + 1e-8)


@pytest.mark.parametrize("k_init", [1.0, 3.0])
def test_k_is_recovered_from_either_side(solution, k_init) -> None:
    result = solution.solve_inverse(k_init=k_init)
    assert result["k"] == pytest.approx(2.0, abs=0.02)  # observed: within 0.001
    assert result["mse"] < 1e-4


def test_noise_moves_the_estimate_only_a_little(solution) -> None:
    result = solution.solve_inverse(noise_std=0.01)
    assert result["k"] == pytest.approx(2.0, abs=0.08)  # observed: 2.02


def test_boundary_values_alone_do_not_determine_k(solution) -> None:
    low, high = (solution.solve_inverse(n_observations=0, k_init=k) for k in (1.0, 3.0))
    assert high["k"] - low["k"] > 1.0  # observed: 1.35 and 3.26
    assert max(low["history"]["data"][-1], high["history"]["data"][-1]) < 1e-3


def test_first_guess_must_be_positive(solution) -> None:
    with pytest.raises(ValueError, match="k_init"):
        solution.solve_inverse(k_init=0.0)


def test_starter_stops_at_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO 1" in capsys.readouterr().out


@pytest.mark.slow
def test_main_runs_end_to_end(solution) -> None:
    results = solution.main()
    assert len(results) == 6
