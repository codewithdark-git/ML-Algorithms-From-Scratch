"""Tests for Chapter 13, Exercise 2: Tanh Activation."""

import numpy as np
import pytest


@pytest.fixture(scope="module")
def results(solution):
    return solution.compare_activations()


def test_tanh_matches_numpy_including_large_inputs(solution) -> None:
    z = np.concatenate([np.linspace(-5, 5, 101), [-800.0, 800.0, 0.0]])
    with np.errstate(all="raise", under="ignore"):
        ours = solution.tanh(z)
    np.testing.assert_allclose(ours, np.tanh(z), atol=1e-12)


def test_tanh_derivative_matches_central_difference(solution) -> None:
    z = np.linspace(-4, 4, 81)
    h = 1e-5
    numeric = (solution.tanh(z + h) - solution.tanh(z - h)) / (2 * h)
    np.testing.assert_allclose(solution.tanh_derivative(z), numeric, atol=1e-8)
    assert solution.tanh_derivative(np.array([0.0]))[0] == 1.0


def test_backward_uses_the_tanh_derivative(solution) -> None:
    rng = np.random.default_rng(0)
    X, y = rng.standard_normal((20, 13)), rng.integers(0, 2, 20)
    net = solution.TanhNetwork([13, 16, 8, 1], random_state=42)
    assert solution.largest_error(net, X, y) < 1e-7

    class WrongDerivative(solution.TanhNetwork):
        hidden_derivative = solution.NeuralNetwork.hidden_derivative  # still ReLU's

    assert solution.largest_error(WrongDerivative([13, 16, 8, 1], random_state=42), X, y) > 1e-3


def test_both_networks_start_from_the_same_weights(solution) -> None:
    relu = solution.NeuralNetwork(solution.LAYER_SIZES, random_state=42)
    tanh = solution.TanhNetwork(solution.LAYER_SIZES, random_state=42)
    for a, b in zip(relu.weights, tanh.weights):
        np.testing.assert_array_equal(a, b)


def test_relu_converges_a_little_faster(solution, results) -> None:
    # Observed: loss below 0.3 at epoch 183 (ReLU) and 214 (tanh), below 0.1 at 861 and 1001.
    for threshold in (0.3, 0.1):
        relu, tanh = (
            solution.epochs_to_threshold(results[name]["losses"], threshold)
            for name in ("relu", "tanh")
        )
        assert relu < tanh < 1.5 * relu


def test_both_reach_a_similar_accuracy(results) -> None:
    for r in results.values():
        assert r["train_acc"] > 0.97
        assert r["test_acc"] > 0.7  # always predicting "healthy" scores 0.54
    assert abs(results["relu"]["test_acc"] - results["tanh"]["test_acc"]) < 0.1


def test_epochs_to_threshold(solution) -> None:
    assert solution.epochs_to_threshold([0.9, 0.5, 0.29, 0.1], 0.3) == 3
    assert solution.epochs_to_threshold([0.9, 0.5], 0.3) is None


def test_starter_stops_at_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO 1" in capsys.readouterr().out


@pytest.mark.slow
def test_main_writes_the_figure(solution, tmp_path) -> None:
    solution.main()
    assert (tmp_path / solution.FIGURE).stat().st_size > 0
