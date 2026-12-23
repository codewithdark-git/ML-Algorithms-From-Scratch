"""Tests for Chapter 14, Exercise 4: Depth and Width Sweep."""

import numpy as np
import pytest


def test_count_parameters_matches_network(solution) -> None:
    for sizes in [(1, 5, 1), (1, 10, 10, 1), (1, 20, 20, 20, 1)]:
        nn = solution.SimpleNN(sizes, random_state=0)
        n = sum(w.size + b.size for w, b in zip(nn.weights, nn.biases))
        assert solution.count_parameters(sizes) == n
    assert solution.count_parameters((1, 10, 10, 1)) == 141


@pytest.fixture(scope="module")
def small_sweep(solution):
    sizes = ((1, 5, 1), (1, 8, 1), (1, 10, 10, 10, 10, 1))
    return dict(zip(sizes, solution.sweep(architectures=sizes)))


def test_chapter_network_reproduces_the_book(small_sweep) -> None:
    chapter = small_sweep[(1, 8, 1)]
    assert chapter["n_parameters"] == 25
    # Experiment 1 in Chapter 14 prints an MSE of 0.000071.
    assert chapter["mse"] == pytest.approx(7.1e-5, rel=0.05)


def test_more_layers_can_hurt(small_sweep) -> None:
    # Observed: 1.2e-2 with four hidden layers of 10 units against 7e-5 with one of 8.
    deep, chapter = small_sweep[(1, 10, 10, 10, 10, 1)], small_sweep[(1, 8, 1)]
    assert deep["mse"] > 10 * chapter["mse"]
    assert deep["physics_loss"] > chapter["physics_loss"]


def test_numerical_gradient_cost_grows_with_parameters(small_sweep) -> None:
    tiny, deep = small_sweep[(1, 5, 1)], small_sweep[(1, 10, 10, 10, 10, 1)]
    assert deep["n_parameters"] == 361 and tiny["n_parameters"] == 16
    assert deep["numerical_epoch_seconds"] > 5 * tiny["numerical_epoch_seconds"]


def test_timed_loss_is_the_trained_loss(solution) -> None:
    """The numerical-gradient timing must use the same loss that training uses."""
    nn = solution.SimpleNN([1, 4, 4, 1], random_state=0)
    x_data, u_data = np.array([[0.0], [1.0]]), np.zeros((2, 1))
    x_col = np.linspace(0.1, 0.9, 6).reshape(-1, 1)

    def f(x):
        return -2.0 + 0.0 * x

    d_loss, p_loss, *_ = solution.loss_and_gradients(nn, x_data, u_data, x_col, f)
    assert solution.data_loss(nn, x_data, u_data) == pytest.approx(d_loss)
    assert solution.physics_loss(nn, x_col, f) == pytest.approx(p_loss)


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__


@pytest.mark.slow
def test_main_runs_end_to_end(solution) -> None:
    results = solution.main()
    assert len(results) == len(solution.DEFAULT_ARCHITECTURES)
    assert min(r["mse"] for r in results) < 1e-3
