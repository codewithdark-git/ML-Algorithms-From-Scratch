"""Chapter 13, Exercise 5 (Hard): Regression Output.

Turn the chapter's classifier into a regressor: a linear output layer in place of the
sigmoid and mean squared error in place of binary cross-entropy. Nothing else in the
backward pass changes.

The data is ``y = 3 sin(2x) + 0.5x + noise`` on [-3, 3]. A straight line cannot follow
it, and most of its values lie outside [0, 1], where a sigmoid output cannot reach. The
baselines are the least-squares line and the maintained ``MLPRegressor``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from ml_from_scratch import MLPRegressor, r2_score, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch13_network import NeuralNetwork, largest_error

SEED = 42
NOISE = 0.3
FIGURE = "figures/generated/ch13_ex05_regression_fit.png"


class RegressionNetwork(NeuralNetwork):
    """The chapter's network with an identity output and the mean squared error."""

    def output_activation(self, z: np.ndarray) -> np.ndarray:
        return z

    def loss(self, y: np.ndarray, output: np.ndarray) -> float:
        return float(np.mean((output - y) ** 2))

    def output_error(self, y: np.ndarray, output: np.ndarray) -> np.ndarray:
        # Derivative of (output - y)^2 with respect to z; the identity has derivative 1.
        return 2.0 * (output - y)

    def predict(self, X: np.ndarray) -> np.ndarray:  # type: ignore[override]
        """Predicted values, shape (n,). There is no threshold in regression."""
        return self.forward(np.asarray(X, dtype=float)).ravel()

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """R^2 instead of accuracy."""
        return float(r2_score(y, self.predict(X)))


def make_regression_data(n_samples: int = 400, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """``X`` uniform on [-3, 3], shape (n, 1), and ``y = 3 sin(2x) + 0.5x + noise``."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3.0, 3.0, n_samples)
    y = 3.0 * np.sin(2.0 * x) + 0.5 * x + NOISE * rng.standard_normal(n_samples)
    return x.reshape(-1, 1), y


def run_experiment(epochs: int = 5000, seed: int = SEED) -> dict:
    """Fit the network and both baselines on one split; return test R^2 and test MSE.

    Features and target are standardized with the training rows. The errors are measured
    after mapping the predictions back to the original scale.
    """
    X, y = make_regression_data(seed=seed)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=seed)
    x_mean, x_std = X_train.mean(axis=0), X_train.std(axis=0)
    y_mean, y_std = y_train.mean(), y_train.std()
    Z_train, target = (X_train - x_mean) / x_std, (y_train - y_mean) / y_std

    net = RegressionNetwork([1, 32, 32, 1], learning_rate=0.05, epochs=epochs, random_state=seed)
    losses = net.fit(Z_train, target)
    library = MLPRegressor((32, 32), learning_rate_init=0.01, max_iter=500, random_state=seed)
    library.fit(Z_train, target)
    slope, intercept = np.polyfit(X_train.ravel(), y_train, deg=1)

    def predict(model, X_new: np.ndarray) -> np.ndarray:
        """Predictions on the original scale."""
        return np.ravel(model.predict((X_new - x_mean) / x_std)) * y_std + y_mean

    predictions = {
        "our network": predict(net, X_test),
        "MLPRegressor": predict(library, X_test),
        "straight line": slope * X_test.ravel() + intercept,
    }
    scores = {}
    for name, predicted in predictions.items():
        scores[name] = {
            "r2": float(r2_score(y_test, predicted)),
            "mse": float(np.mean((y_test - predicted) ** 2)),
        }
    return {
        "scores": scores,
        "losses": losses,
        "net": net,
        "predict": lambda X_new: predict(net, X_new),
        "test": (X_test, y_test),
    }


def plot_fit(result: dict, path: str = FIGURE) -> Path:
    """Save the test points with the fitted curve."""
    import matplotlib.pyplot as plt

    X_test, y_test = result["test"]
    grid = np.linspace(-3, 3, 300).reshape(-1, 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(X_test, y_test, s=12, alpha=0.6, label="test points")
    ax.plot(grid, result["predict"](grid), color="tab:red", label="network, linear output")
    ax.axhspan(0, 1, color="gray", alpha=0.2, label="range of a sigmoid output")
    ax.set(xlabel="x", ylabel="y", title="A network for regression")
    ax.legend()
    fig.tight_layout()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def main() -> dict:
    print("Chapter 13, Exercise 5: Regression Output ([1, 32, 32, 1], 5000 epochs)")
    rng = np.random.default_rng(0)
    check = RegressionNetwork([3, 5, 4, 1], random_state=SEED)
    error = largest_error(check, rng.standard_normal((20, 3)), rng.standard_normal(20))
    print(f"Gradient check, largest error: {error:.1e}")
    result = run_experiment()
    print(f"{'Model':<15}{'Test R^2':>9}{'Test MSE':>10}")
    for name, s in result["scores"].items():
        print(f"{name:<15}{s['r2']:>9.4f}{s['mse']:>10.4f}")
    print(f"The noise has variance {NOISE**2:.4f}; an MSE near that value is as good as it gets.")
    print(f"Saved {plot_fit(result)}")
    return result


if __name__ == "__main__":
    main()
