"""Tests for Chapter 13, Exercise 5: Regression Output."""

import numpy as np
import pytest


@pytest.fixture(scope="module")
def result(solution):
    return solution.run_experiment()


def test_gradient_matches_the_mean_squared_error(solution) -> None:
    rng = np.random.default_rng(0)
    net = solution.RegressionNetwork([3, 5, 4, 1], random_state=42)
    error = solution.largest_error(net, rng.standard_normal((20, 3)), rng.standard_normal(20))
    assert error < 1e-7


def test_loss_and_output_error_by_hand(solution) -> None:
    net = solution.RegressionNetwork([1, 1, 1], random_state=0)
    y, output = np.array([[1.0], [5.0]]), np.array([[2.0], [2.0]])
    assert net.loss(y, output) == pytest.approx((1 + 9) / 2)
    np.testing.assert_array_equal(net.output_error(y, output), [[2.0], [-6.0]])


def test_network_without_hidden_layers_is_least_squares(solution) -> None:
    rng = np.random.default_rng(1)
    X = rng.standard_normal((50, 2))
    y = X @ [2.0, -3.0] + 4.0 + 0.1 * rng.standard_normal(50)
    net = solution.RegressionNetwork([2, 1], learning_rate=0.1, epochs=500, random_state=0)
    net.fit(X, y)
    exact, *_ = np.linalg.lstsq(np.column_stack([X, np.ones(50)]), y, rcond=None)
    np.testing.assert_allclose([*net.weights[0].ravel(), net.biases[0].item()], exact, atol=1e-6)


def test_network_fits_the_curve_and_the_line_does_not(result) -> None:
    scores = result["scores"]
    # Observed: network 0.963 / 0.135, line -0.002 / 3.66. The noise variance is 0.09.
    assert scores["our network"]["r2"] > 0.93
    assert scores["our network"]["mse"] < 0.25
    assert scores["straight line"]["r2"] < 0.2
    assert result["losses"][-1] < 0.1 * result["losses"][0]


def test_predictions_leave_the_range_of_a_sigmoid(result) -> None:
    X_test, _ = result["test"]
    predicted = result["predict"](X_test)
    assert predicted.shape == (len(X_test),)
    assert predicted.min() < -1 and predicted.max() > 2
    _, y_test = result["test"]  # the scored predictions and the returned function agree
    mse = np.mean((y_test - predicted) ** 2)
    assert mse == pytest.approx(result["scores"]["our network"]["mse"])


def test_predictions_use_the_training_mean_and_scale(solution, result) -> None:
    X, y = solution.make_regression_data()
    X_train, _, y_train, _ = solution.train_test_split(
        X, y, test_size=0.25, random_state=solution.SEED
    )
    x = np.array([[-2.0], [0.0], [2.0]])
    standardized = (x - X_train.mean()) / X_train.std()
    expected = result["net"].predict(standardized) * y_train.std() + y_train.mean()
    np.testing.assert_allclose(result["predict"](x), expected)


def test_plot_is_written(solution, result, tmp_path) -> None:
    assert solution.plot_fit(result, tmp_path / "fit.png").stat().st_size > 0


def test_starter_stops_at_its_first_todo(starter, capsys) -> None:
    starter.main()
    assert "TODO 1" in capsys.readouterr().out


@pytest.mark.slow
def test_main_runs_end_to_end(solution, capsys) -> None:
    solution.main()
    assert "straight line" in capsys.readouterr().out
