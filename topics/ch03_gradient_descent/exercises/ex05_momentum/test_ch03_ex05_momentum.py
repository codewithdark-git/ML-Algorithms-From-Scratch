"""Tests for Chapter 3, Exercise 5: Momentum."""

from pathlib import Path

import numpy as np
import pytest

from ml_from_scratch import MomentumOptimizer, minibatch_gradient_descent


@pytest.fixture(scope="module")
def data(solution):
    return solution.make_elongated_data()


def test_matches_the_maintained_momentum_optimizer(solution, data) -> None:
    X, y = data
    ours, _ = solution.minibatch_momentum(X, y, 0.005, 0.9, n_epochs=3, random_state=1)
    reference = MomentumOptimizer(
        learning_rate=0.005, momentum=0.9, n_epochs=3, batch_size=32, random_state=1
    ).fit(X, y)
    np.testing.assert_allclose(ours, reference.weights, rtol=0, atol=1e-10)


def test_zero_momentum_is_plain_minibatch_descent(solution, data) -> None:
    X, y = data
    ours, _ = solution.minibatch_momentum(X, y, 0.005, 0.0, n_epochs=3, random_state=1)
    reference, _ = minibatch_gradient_descent(
        X, y, learning_rate=0.005, n_epochs=3, batch_size=32, random_state=1
    )
    np.testing.assert_allclose(ours, reference, rtol=0, atol=1e-10)


def test_scaling_one_feature_makes_the_problem_badly_conditioned(solution) -> None:
    stretched, _ = solution.make_elongated_data(stretch=10.0)
    round_bowl, _ = solution.make_elongated_data(stretch=1.0)
    assert 80 < solution.condition_number(stretched) < 130  # about 10**2
    assert solution.condition_number(round_bowl) < 1.5


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_momentum_is_faster_in_the_valley(solution, data, seed) -> None:
    X, y = data
    results = solution.sweep(X, y, tol=0.05, seed=seed)
    # At the same learning rate the gain is close to 1 / (1 - beta) = 10.
    assert results[0.0][0.005] > 5 * results[0.9][0.005]
    # With the best rate for each it is smaller, but still there.
    best = {beta: min(u for u in runs.values() if u) for beta, runs in results.items()}
    assert best[0.0] > 2 * best[0.9]


def test_updates_to_reach_edge_cases(solution) -> None:
    assert solution.updates_to_reach(np.array([3.0, 1.0, 0.5, 2.0]), 1.0) == 1
    assert solution.updates_to_reach(np.array([0.5, 0.1]), 1.0) == 0
    assert solution.updates_to_reach(np.array([3.0, 2.0]), 1.0) is None


@pytest.mark.parametrize("momentum", [-0.1, 1.0])
def test_momentum_outside_the_valid_range_is_rejected(solution, data, momentum) -> None:
    with pytest.raises(ValueError, match="momentum"):
        solution.minibatch_momentum(*data, momentum=momentum)


def test_starter_runs_to_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO" in capsys.readouterr().out


@pytest.mark.slow
def test_main_runs_end_to_end(solution, capsys) -> None:
    solution.main()
    assert "Best learning rate" in capsys.readouterr().out
    assert Path(solution.FIGURE_PATH).is_file()
