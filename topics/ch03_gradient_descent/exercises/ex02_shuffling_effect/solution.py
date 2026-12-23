"""Solution for Chapter 3, Exercise 2: Effect of Shuffling (Easy).

The rows of a regression data set are sorted by their target value, and the maintained
``stochastic_gradient_descent`` is run once with ``shuffle=True`` and once with
``shuffle=False``.

Two cost curves are worth looking at:

* the *running* cost that ``stochastic_gradient_descent`` returns, the average of the
  per-example costs seen during each epoch, and
* the *full-data* cost of the weights at the end of each epoch.

Without shuffling, the running cost looks fine (it can even be lower than with
shuffling), because the weights keep chasing the examples they have just seen. The
full-data cost tells the truth: each epoch ends with the weights pulled toward the
largest targets, so the model is biased for the data set as a whole.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ml_from_scratch import stochastic_gradient_descent  # noqa: E402

FIGURE_PATH = "figures/generated/shuffling_effect.png"


def make_sorted_data(
    n_samples: int = 500, noise: float = 0.5, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Two-feature linear data, ``y = 1 + 2 x1 - x2 + noise``, with the rows sorted by y.

    The rows of ``X`` and ``y`` are reordered with the same index, so every example
    keeps its own target.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, 2))
    y = 1.0 + X @ np.array([2.0, -1.0]) + noise * rng.standard_normal(n_samples)
    order = np.argsort(y)
    return X[order], y[order]


def full_cost(weights: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    """``J = MSE / 2`` of intercept-first ``weights`` on the whole data set."""
    errors = weights[0] + X @ weights[1:] - y
    return float(errors @ errors / (2 * len(y)))


def optimal_cost(X: np.ndarray, y: np.ndarray) -> float:
    """Lowest achievable cost, from the least-squares weights."""
    A = np.column_stack((np.ones(len(y)), X))
    return full_cost(np.linalg.lstsq(A, y, rcond=None)[0], X, y)


def sgd_cost_curves(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.05,
    n_epochs: int = 15,
    seed: int = 0,
) -> dict[str, dict[str, np.ndarray]]:
    """Run maintained SGD with and without shuffling.

    Returns, for ``"shuffled"`` and ``"sorted"``, the running cost per epoch, the
    full-data cost at the end of each epoch and the final weights.

    The maintained function always starts from zero weights, so the full-data cost
    after epoch k comes from a run of k epochs. With the same seed those runs draw the
    same permutations, so run k is exactly the first k epochs of the longest run.
    """
    curves: dict[str, dict[str, np.ndarray]] = {}
    for name, shuffle in (("shuffled", True), ("sorted", False)):
        full = []
        for k in range(1, n_epochs + 1):
            w_k, _ = stochastic_gradient_descent(
                X, y, learning_rate=learning_rate, n_epochs=k, shuffle=shuffle, random_state=seed
            )
            full.append(full_cost(w_k, X, y))
        weights, running = stochastic_gradient_descent(
            X, y, learning_rate=learning_rate, n_epochs=n_epochs, shuffle=shuffle, random_state=seed
        )
        curves[name] = {
            "running": np.asarray(running),
            "full": np.asarray(full),
            "weights": weights,
        }
    return curves


def plot_cost_curves(
    curves: dict[str, dict[str, np.ndarray]], j_star: float, path: str = FIGURE_PATH
) -> str:
    """Plot running and full-data cost for both runs and save the figure."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    styles = {"shuffled": ("tab:blue", "with shuffling"), "sorted": ("tab:red", "sorted order")}
    for ax, key, title in (
        (axes[0], "running", "Running cost returned by SGD"),
        (axes[1], "full", "Full-data cost after each epoch"),
    ):
        for name, (color, label) in styles.items():
            values = curves[name][key]
            ax.plot(np.arange(1, len(values) + 1), values, "o-", color=color, ms=3, label=label)
        ax.axhline(j_star, color="k", ls="--", lw=1, label="least-squares optimum")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("J = MSE / 2")
    axes[1].legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    X, y = make_sorted_data()
    j_star = optimal_cost(X, y)
    curves = sgd_cost_curves(X, y)
    path = plot_cost_curves(curves, j_star)

    print("Chapter 3, Exercise 2: Effect of Shuffling")
    print(f"{len(y)} examples sorted by target; SGD with lr=0.05 for 15 epochs")
    print(f"Least-squares cost J* = {j_star:.4f}\n")
    print(
        f"{'run':<10} {'running J, ep 1':>16} {'running J, last':>16} {'full J, last':>13}  weights"
    )
    for name, c in curves.items():
        print(
            f"{name:<10} {c['running'][0]:>16.4f} {c['running'][-1]:>16.4f} "
            f"{c['full'][-1]:>13.4f}  {np.round(c['weights'], 3)}"
        )
    ratio = curves["sorted"]["full"][-1] / curves["shuffled"]["full"][-1]
    print(f"\nFull-data cost without shuffling is {ratio:.1f}x the cost with shuffling.")
    print(
        "Without shuffling each epoch ends on the largest targets, so the weights (and\n"
        "above all the intercept) are pulled toward them. The running cost hides this,\n"
        "because it only measures how well the model fits the examples it just saw."
    )
    print(f"Figure saved to {path}")


if __name__ == "__main__":
    main()
