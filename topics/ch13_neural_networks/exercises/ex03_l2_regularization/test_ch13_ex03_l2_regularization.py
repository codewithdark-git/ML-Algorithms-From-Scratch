"""Tests for Chapter 13, Exercise 3: L2 Regularization."""

import numpy as np
import pytest


@pytest.fixture(scope="module")
def results(solution):
    return solution.sweep(lambdas=(0.0, 0.03, 1.0))


def check_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    return rng.standard_normal((20, 13)), rng.integers(0, 2, 20).astype(float).reshape(-1, 1)


def test_gradient_matches_the_penalized_loss(solution) -> None:
    X, y = check_data()
    net = solution.L2Network([13, 16, 8, 1], 0.1, random_state=42)
    assert solution.largest_error(net, X, y) < 1e-7


def test_penalty_adds_lam_times_w_and_leaves_the_biases_alone(solution) -> None:
    X, y = check_data()
    plain = solution.L2Network([13, 16, 8, 1], 0.0, random_state=42)
    penalized = solution.L2Network([13, 16, 8, 1], 0.5, random_state=42)
    dW0, db0 = plain.backward(y, plain.forward(X))
    dW1, db1 = penalized.backward(y, penalized.forward(X))
    for g0, g1, W in zip(dW0, dW1, plain.weights):
        np.testing.assert_allclose(g1 - g0, 0.5 * W, atol=1e-12)
    for g0, g1 in zip(db0, db1):
        np.testing.assert_array_equal(g0, g1)
    extra = penalized.loss(y, penalized.forward(X)) - plain.loss(y, plain.forward(X))
    assert extra == pytest.approx(0.25 * sum(np.sum(W**2) for W in plain.weights))


def test_lambda_zero_is_the_chapter_network(solution) -> None:
    X_train, _, y_train, _ = solution.load_heart_split()
    settings = {"epochs": 50, "random_state": 42}
    ours = solution.L2Network(solution.LAYER_SIZES, 0.0, **settings).fit(X_train, y_train)
    plain = solution.NeuralNetwork(solution.LAYER_SIZES, **settings).fit(X_train, y_train)
    np.testing.assert_allclose(ours, plain)


def test_moderate_penalty_shrinks_the_gap(results) -> None:
    # Observed: gap 0.213 without a penalty and 0.064 with lambda = 0.03.
    assert results[0.0]["train_acc"] == 1.0
    assert results[0.03]["gap"] < results[0.0]["gap"] - 0.08
    assert results[0.03]["test_acc"] > results[0.0]["test_acc"]
    assert results[0.03]["sum_sq"] < 0.2 * results[0.0]["sum_sq"]


def test_too_strong_penalty_leaves_only_the_bias(results) -> None:
    # The weights go to 0, so every patient gets the majority class (131 of 241 healthy).
    assert results[1.0]["sum_sq"] < 1e-10
    assert results[1.0]["train_acc"] == pytest.approx(131 / 241)


def test_negative_lambda_is_rejected(solution) -> None:
    with pytest.raises(ValueError, match="lam"):
        solution.L2Network([2, 2, 1], -0.1)


def test_starter_stops_at_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO 1" in capsys.readouterr().out


@pytest.mark.slow
def test_main_sweeps_every_lambda(solution, tmp_path) -> None:
    assert tuple(solution.main()) == solution.LAMBDAS
    assert (tmp_path / solution.FIGURE).stat().st_size > 0
