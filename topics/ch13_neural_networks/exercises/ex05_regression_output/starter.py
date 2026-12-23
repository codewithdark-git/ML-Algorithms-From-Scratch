"""Chapter 13, Exercise 5 (Hard): Regression Output -- starter.

Turn the chapter's classifier into a regressor with a linear output and mean squared error,
then test it on ``y = 3 sin(2x) + 0.5x + noise``. The classifier is provided by
``ch13_network.py``; fill in the TODOs.

Run: python scripts/run_exercise.py --chapter 13 --exercise 5 --variant starter
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from ml_from_scratch import r2_score, train_test_split  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch13_network import NeuralNetwork, largest_error

SEED = 42
NOISE = 0.3


class RegressionNetwork(NeuralNetwork):
    """The chapter's network with an identity output and the mean squared error."""

    def output_activation(self, z: np.ndarray) -> np.ndarray:
        # TODO 1: the linear output layer.
        raise NotImplementedError("TODO 1: make the output linear")

    def loss(self, y: np.ndarray, output: np.ndarray) -> float:
        # TODO 2: mean squared error over the rows.
        raise NotImplementedError("TODO 2: implement the mean squared error")

    def output_error(self, y: np.ndarray, output: np.ndarray) -> np.ndarray:
        # TODO 3: the derivative of one row's squared error with respect to the last z.
        #         ``backward`` divides by the number of rows, so do not divide here.
        raise NotImplementedError("TODO 3: derive the output error")

    def predict(self, X: np.ndarray) -> np.ndarray:  # type: ignore[override]
        """Predicted values, shape (n,). There is no threshold in regression."""
        return self.forward(np.asarray(X, dtype=float)).ravel()


def make_regression_data(n_samples: int = 400, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """``X`` uniform on [-3, 3], shape (n, 1), and ``y = 3 sin(2x) + 0.5x + noise`` (provided)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3.0, 3.0, n_samples)
    y = 3.0 * np.sin(2.0 * x) + 0.5 * x + NOISE * rng.standard_normal(n_samples)
    return x.reshape(-1, 1), y


def run_experiment(epochs: int = 5000, seed: int = SEED) -> dict:
    """Fit a ``[1, 32, 32, 1]`` network and a straight line; return their test scores."""
    # TODO 4: split the data, standardize X and y with the training rows, train with
    #         learning_rate=0.05, map the predictions back to the original scale and compute
    #         R^2 and MSE. Compare with np.polyfit(x, y, deg=1).
    raise NotImplementedError("TODO 4: train and evaluate the regression network")


def main() -> None:
    X, y = make_regression_data()
    print(f"{len(X)} points, y runs from {y.min():.2f} to {y.max():.2f}")
    rng = np.random.default_rng(0)
    X_check, y_check = rng.standard_normal((20, 3)), rng.standard_normal(20)
    try:
        net = RegressionNetwork([3, 5, 4, 1], random_state=SEED)
        # Below about 1e-7 the loss and its gradient agree.
        print(f"Gradient check, largest error: {largest_error(net, X_check, y_check):.1e}")
        print(run_experiment())
    except NotImplementedError as exc:
        print(f"Starter stops here: {exc}")


if __name__ == "__main__":
    main()
