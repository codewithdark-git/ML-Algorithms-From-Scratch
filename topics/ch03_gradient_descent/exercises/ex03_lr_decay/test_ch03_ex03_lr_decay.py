"""Tests for Chapter 3, Exercise 3: Learning Rate Decay."""

from pathlib import Path

import numpy as np
import pytest

from ml_from_scratch import stochastic_gradient_descent


@pytest.fixture(scope="module")
def data(solution):
    return solution.make_data(n_samples=100, seed=5)


def test_zero_decay_is_plain_sgd(solution, data) -> None:
    X, y = data
    ours, costs, _ = solution.sgd_with_decay(X, y, 0.05, 0.0, n_epochs=5, random_state=3)
    reference, reference_costs = stochastic_gradient_descent(
        X, y, learning_rate=0.05, n_epochs=5, random_state=3
    )
    np.testing.assert_allclose(ours, reference, rtol=0, atol=1e-10)
    np.testing.assert_allclose(costs, reference_costs, rtol=1e-10)


def test_schedule_is_applied_per_epoch(solution) -> None:
    # One example with x = 0 and y = 1: each update moves the intercept by
    # alpha * (1 - intercept), so the error is a product of (1 - alpha_t).
    X, y = np.zeros((1, 1)), np.ones(1)
    _, _, path = solution.sgd_with_decay(X, y, 0.5, 1.0, n_epochs=3, random_state=0)
    alphas = 0.5 / (1 + 1.0 * np.arange(3))
    np.testing.assert_allclose(1 - path[1:, 0], np.cumprod(1 - alphas))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_decay_settles_closer_to_the_minimum(solution, data, seed) -> None:
    X, y = data
    w_star = solution.least_squares_weights(X, y)
    late = {}
    for d in (0.0, 1.0):
        _, _, path = solution.sgd_with_decay(X, y, 0.1, d, n_epochs=60, random_state=seed)
        late[d] = solution.distances(path, w_star)[-20:].mean()
    assert late[1.0] < 0.25 * late[0.0]


def test_path_starts_at_zero_and_ends_at_the_final_weights(solution, data) -> None:
    X, y = data
    w, costs, path = solution.sgd_with_decay(X, y, n_epochs=4, random_state=0)
    assert path.shape == (5, 3)
    assert len(costs) == 4
    np.testing.assert_array_equal(path[0], np.zeros(3))
    np.testing.assert_array_equal(path[-1], w)


def test_negative_decay_is_rejected(solution, data) -> None:
    with pytest.raises(ValueError, match="decay_rate"):
        solution.sgd_with_decay(*data, decay_rate=-0.1)


def test_starter_runs_to_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out


@pytest.mark.slow
def test_main_runs_end_to_end(solution, capsys) -> None:
    solution.main()
    assert "final distance" in capsys.readouterr().out
    assert Path(solution.FIGURE_PATH).is_file()
