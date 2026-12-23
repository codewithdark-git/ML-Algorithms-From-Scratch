"""Solution for Chapter 3, Exercise 3: Learning Rate Decay (Medium).

Stochastic gradient descent with the 1/t schedule ``alpha(t) = alpha_0 / (1 + d * t)``,
where ``t`` counts epochs from 0. The run with decay and the run without it start from
the same learning rate, the same zero weights and the same row order.

With a constant rate, SGD does not stop at the minimum. Every update follows the error
of one example, so the weights keep moving in a cloud around the minimum whose size
grows with the learning rate. Shrinking the rate shrinks the cloud. The minimum meant
here is the least-squares solution for this data set, not the weights that generated
the data: the noise in the sample separates the two, and no learning rate removes that
gap.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ml_from_scratch import learning_rate_schedule

FIGURE_PATH = "figures/generated/lr_decay_comparison.png"
TRUE_WEIGHTS = np.array([1.0, 2.0, -1.0])  # intercept, w1, w2


def make_data(
    n_samples: int = 200, noise: float = 0.5, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """``y = 1 + 2 x1 - x2 + noise`` with standard normal features."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, 2))
    y = TRUE_WEIGHTS[0] + X @ TRUE_WEIGHTS[1:] + noise * rng.standard_normal(n_samples)
    return X, y


def least_squares_weights(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The exact minimum of the cost, intercept first."""
    A = np.column_stack((np.ones(len(y)), X))
    return np.linalg.lstsq(A, y, rcond=None)[0]


def sgd_with_decay(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.1,
    decay_rate: float = 0.0,
    n_epochs: int = 100,
    random_state: int | None = None,
) -> tuple[np.ndarray, list[float], np.ndarray]:
    """SGD with ``alpha(t) = learning_rate / (1 + decay_rate * t)``, t = epoch.

    ``decay_rate=0`` is plain SGD. Returns the final weights, the average cost seen in
    each epoch, and the weight path of shape ``(n_epochs + 1, n_weights)``: the starting
    point followed by the weights at the end of every epoch.
    """
    if decay_rate < 0:
        raise ValueError(f"decay_rate must not be negative, got {decay_rate}")
    X = np.column_stack((np.ones(len(y)), X))
    rng = np.random.default_rng(random_state)
    weights = np.zeros(X.shape[1])
    cost_history: list[float] = []
    path = [weights.copy()]
    for epoch in range(n_epochs):
        alpha = learning_rate_schedule(
            learning_rate, "inverse_time", epoch=epoch, decay_rate=decay_rate
        )
        squared_error = 0.0
        for i in rng.permutation(len(y)):
            error = X[i] @ weights - y[i]
            weights -= alpha * error * X[i]
            squared_error += error**2
        cost_history.append(float(squared_error / (2 * len(y))))
        path.append(weights.copy())
    return weights, cost_history, np.array(path)


def distances(path: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Euclidean distance from every point of a weight path to ``target``."""
    return np.linalg.norm(path - target, axis=1)


def plot_runs(paths: dict[str, np.ndarray], w_star: np.ndarray, path: str = FIGURE_PATH) -> str:
    """Weight paths in the (w1, w2) plane, a zoom on the minimum, and the distances."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for (name, weights), color in zip(paths.items(), ("tab:blue", "tab:red")):
        axes[0].plot(weights[:, 1], weights[:, 2], "o-", color=color, ms=3, lw=1, label=name)
        axes[1].plot(weights[-30:, 1], weights[-30:, 2], "o-", color=color, ms=3, lw=1)
        axes[2].plot(distances(weights, w_star), color=color)
    axes[0].set_title("Weight path, one point per epoch")
    axes[1].set_title("Last 30 epochs, zoomed in")
    for ax in axes[:2]:
        ax.plot(w_star[1], w_star[2], "k*", ms=13, label="minimum (least squares)")
        ax.set_xlabel("w1")
        ax.set_ylabel("w2")
    axes[0].legend()
    axes[2].set_yscale("log")
    axes[2].set_title("Distance to the minimum")
    axes[2].set_xlabel("epoch")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    X, y = make_data()
    w_star = least_squares_weights(X, y)
    alpha_0, n_epochs = 0.1, 100

    print("Chapter 3, Exercise 3: Learning Rate Decay")
    print(f"{len(y)} examples, SGD for {n_epochs} epochs, alpha_0 = {alpha_0}")
    print(f"True weights: {TRUE_WEIGHTS}, least-squares minimum: {np.round(w_star, 4)}\n")
    print(f"{'d':>5} {'last alpha':>11} {'final distance':>15} {'mean, last 20':>14}")
    paths = {}
    for d in (0.0, 0.01, 0.1, 1.0):
        _, _, weight_path = sgd_with_decay(X, y, alpha_0, d, n_epochs, random_state=0)
        dist = distances(weight_path, w_star)
        last_alpha = alpha_0 / (1 + d * (n_epochs - 1))
        print(f"{d:>5} {last_alpha:>11.5f} {dist[-1]:>15.4f} {dist[-20:].mean():>14.4f}")
        if d in (0.0, 0.1):
            paths["constant rate" if d == 0 else f"1/t decay, d={d}"] = weight_path

    print(
        "\nDistances are measured to the least-squares minimum. The constant rate (d=0)"
        "\nkeeps the weights bouncing around it; the decayed runs settle closer."
        f"\nThe minimum itself is {np.linalg.norm(w_star - TRUE_WEIGHTS):.4f} away from the true "
        "weights because of the noise\nin the sample, and decay cannot reduce that."
    )
    print(f"Figure saved to {plot_runs(paths, w_star)}")


if __name__ == "__main__":
    main()
