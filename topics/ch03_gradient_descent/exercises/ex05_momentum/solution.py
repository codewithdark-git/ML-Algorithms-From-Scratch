"""Solution for Chapter 3, Exercise 5: Momentum (Hard).

Mini-batch gradient descent with the chapter's momentum update,

    v <- beta * v + gradient,    w <- w - alpha * v,

runs with ``beta = 0`` (no momentum) and ``beta = 0.9`` on data whose first feature is
scaled by 10. The cost surface is then about 100 times steeper along ``w1`` than along
``w2``. The steep direction limits the learning rate (batch descent diverges above
about 2 / 100 = 0.02), and at such a rate the shallow direction, the floor of the
valley, is slow.

Two comparisons answer "by how much":

* the same learning rate for both, and
* the best learning rate from one grid for each. This one is fairer, because momentum
  also multiplies the long-run step along the valley by ``1 / (1 - beta) = 10``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGURE_PATH = "figures/generated/momentum_comparison.png"
LEARNING_RATES = (0.0025, 0.005, 0.01, 0.015, 0.02)  # plain descent fails from 0.0225 on


def make_elongated_data(
    n_samples: int = 1000, stretch: float = 10.0, noise: float = 0.5, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """``y = 1 + 2 x1 - 1.5 x2 + noise``, where x1 has ``stretch`` times the scale of x2.

    The features are not standardized: that would remove the narrow valley.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, 2))
    X[:, 0] *= stretch
    y = 1.0 + X @ np.array([2.0, -1.5]) + noise * rng.standard_normal(n_samples)
    return X, y


def minibatch_momentum(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.01,
    momentum: float = 0.9,
    n_epochs: int = 20,
    batch_size: int = 32,
    random_state: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Mini-batch gradient descent with momentum.

    Returns the final weights (intercept first) and the weight path, which holds the
    zero starting point and the weights after every update.
    """
    if not 0 <= momentum < 1:
        raise ValueError(f"momentum must be in [0, 1), got {momentum}")
    A = np.column_stack((np.ones(len(y)), X))
    rng = np.random.default_rng(random_state)
    weights = np.zeros(A.shape[1])
    velocity = np.zeros_like(weights)
    path = [weights.copy()]
    for _ in range(n_epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(y), batch_size):
            idx = order[start : start + batch_size]
            gradient = A[idx].T @ (A[idx] @ weights - y[idx]) / len(idx)
            velocity = momentum * velocity + gradient
            weights = weights - learning_rate * velocity
            path.append(weights)
    return weights, np.array(path)


def least_squares_weights(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The exact minimum, intercept first."""
    A = np.column_stack((np.ones(len(y)), X))
    return np.linalg.lstsq(A, y, rcond=None)[0]


def condition_number(X: np.ndarray) -> float:
    """Ratio of the largest to the smallest curvature of the cost surface."""
    A = np.column_stack((np.ones(len(X)), X))
    return float(np.linalg.cond(A.T @ A / len(X)))


def excess_cost(path: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Full-data cost above the minimum for every point of a weight path."""
    A = np.column_stack((np.ones(len(y)), X))
    costs = np.mean((A @ path.T - y[:, None]) ** 2, axis=0) / 2
    best = np.mean((A @ least_squares_weights(X, y) - y) ** 2) / 2
    return costs - best


def updates_to_reach(excess: np.ndarray, tol: float) -> int | None:
    """First update whose excess cost is at most ``tol``, or None if there is none."""
    hits = np.flatnonzero(excess <= tol)
    return int(hits[0]) if len(hits) else None


def sweep(
    X: np.ndarray, y: np.ndarray, tol: float = 0.05, n_epochs: int = 40, seed: int = 0
) -> dict[float, dict[float, int | None]]:
    """``{beta: {learning_rate: updates to reach tol}}`` for beta 0 and 0.9."""
    return {
        beta: {
            lr: updates_to_reach(
                excess_cost(
                    minibatch_momentum(X, y, lr, beta, n_epochs, random_state=seed)[1], X, y
                ),
                tol,
            )
            for lr in LEARNING_RATES
        }
        for beta in (0.0, 0.9)
    }


def plot_runs(
    paths: dict[str, np.ndarray], X: np.ndarray, y: np.ndarray, path: str = FIGURE_PATH
) -> str:
    """Weight paths over the cost contours, and the excess cost after every update."""
    w_star = least_squares_weights(X, y)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    w1, w2 = np.meshgrid(np.linspace(-0.5, 4.5, 200), np.linspace(-3.2, 0.4, 200))
    hessian = np.cov(X.T, bias=True)
    d1, d2 = w1 - w_star[1], w2 - w_star[2]
    surface = 0.5 * (hessian[0, 0] * d1**2 + 2 * hessian[0, 1] * d1 * d2 + hessian[1, 1] * d2**2)
    axes[0].contour(w1, w2, surface, levels=np.geomspace(0.05, 200, 10), colors="0.75")
    for (name, weights), color in zip(paths.items(), ("tab:blue", "tab:red")):
        axes[0].plot(weights[:, 1], weights[:, 2], ".-", color=color, ms=3, lw=0.8, label=name)
        axes[1].plot(excess_cost(weights, X, y), color=color, lw=1, label=name)
    axes[0].plot(w_star[1], w_star[2], "k*", ms=13, label="minimum")
    axes[0].set(xlabel="w1 (steep)", ylabel="w2 (shallow)", title="Weight path, every update")
    axes[1].set(xlabel="update", ylabel="excess cost J - J*", yscale="log", title="Convergence")
    axes[0].legend()
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    X, y = make_elongated_data()
    tol, batch_size = 0.05, 32
    print("Chapter 3, Exercise 5: Momentum")
    print(f"{len(y)} examples, batch size {batch_size}; first feature scaled by 10")
    print(f"Condition number of the cost surface: {condition_number(X):.0f}\n")

    results = sweep(X, y, tol)
    print(f"Updates until the cost is within {tol} of the minimum:")
    print(f"{'learning rate':>14} {'no momentum':>12} {'beta = 0.9':>11} {'speed-up':>9}")
    for lr in LEARNING_RATES:
        plain, fast = results[0.0][lr], results[0.9][lr]
        ratio = f"{plain / fast:.1f}x" if plain and fast else "-"
        print(f"{lr:>14} {plain or 'never':>12} {fast or 'never':>11} {ratio:>9}")
    best = {beta: min(u for u in runs.values() if u) for beta, runs in results.items()}
    print(
        f"\nBest learning rate for each: {best[0.0]} updates without momentum, {best[0.9]} with "
        f"momentum\n({best[0.0] / best[0.9]:.1f}x faster)."
    )

    paths = {
        name: minibatch_momentum(X, y, 0.005, beta, n_epochs=10, random_state=0)[1]
        for name, beta in (("no momentum", 0.0), ("momentum, beta=0.9", 0.9))
    }
    last = {name: excess_cost(p, X, y)[-100:].mean() for name, p in paths.items()}
    print("\nMean excess cost over the last 100 of 320 updates at learning rate 0.005:")
    for name, value in last.items():
        print(f"  {name:<20} {value:.4f}")
    print(f"Figure saved to {plot_runs(paths, X, y)}")


if __name__ == "__main__":
    main()
