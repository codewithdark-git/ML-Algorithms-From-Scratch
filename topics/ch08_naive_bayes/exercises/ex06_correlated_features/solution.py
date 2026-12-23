"""Solution for Chapter 8, Exercise 6: Correlated Features (Hard).

Generate two strongly correlated features, ``x2 = 2 x1 + noise``, train Naive Bayes and
logistic regression, and compare test accuracy, boundaries and probabilities while the
noise grows.

Here ``x1`` is normal around -1 or +1 depending on the class, and ``x2`` is a noisy copy of
it. All the information about the class is in ``x1``, so the best possible boundary is the
vertical line ``x1 = 0`` with accuracy ``Phi(1) = 0.8413``. Naive Bayes treats ``x2`` as
independent evidence, counts it on top of ``x1``, and tilts its boundary.

Accuracies are measured on 50,000 fresh points, so differences of half a point are real.

Run from the repository root:
    python topics/ch08_naive_bayes/exercises/ex06_correlated_features/solution.py
"""

from __future__ import annotations

import os

import numpy as np

from ml_from_scratch import GaussianNB, LogisticRegression, StandardScaler

NOISES = (0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0)
FIGURE_PATH = "figures/generated/naive_bayes_correlated_features.png"


def make_correlated_data(
    n_samples: int, noise: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """``x1 ~ N(-1 or +1, 1)`` by class and ``x2 = 2 x1 + noise * N(0, 1)``."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n_samples)
    x1 = 2.0 * y - 1 + rng.standard_normal(n_samples)
    return np.column_stack([x1, 2 * x1 + noise * rng.standard_normal(n_samples)]), y


class ScaledLogisticRegression:
    """Logistic regression that standardizes its inputs."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> ScaledLogisticRegression:
        self.scaler = StandardScaler().fit(X)
        self.model = LogisticRegression(learning_rate=1.0, n_iters=1000, penalty=None)
        self.model.fit(self.scaler.transform(X), y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(self.scaler.transform(X))


def evaluate(model, X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Accuracy and mean log loss, ``-mean(log P(true class))``."""
    proba = model.predict_proba(X)
    likelihood = np.clip(proba[np.arange(len(y)), y], 1e-15, 1)
    return float(np.mean((proba[:, 1] >= 0.5) == (y == 1))), float(-np.mean(np.log(likelihood)))


def noise_sweep(noises=NOISES, n_train: int = 500, seeds=(0, 1, 2, 3, 4)) -> list[dict]:
    """Average results over several training sets for every noise level."""
    rows = []
    for noise in noises:
        X_test, y_test = make_correlated_data(50_000, noise, seed=1000)
        runs = []
        for seed in seeds:
            X, y = make_correlated_data(n_train, noise, seed)
            nb = evaluate(GaussianNB().fit(X, y), X_test, y_test)
            lr = evaluate(ScaledLogisticRegression().fit(X, y), X_test, y_test)
            runs.append([*nb, *lr])
        nb_acc, nb_loss, lr_acc, lr_loss = np.mean(runs, axis=0)
        within = X_test - 2 * y_test[:, None] * np.array([1, 2])  # remove the class means
        rows.append(
            {
                "noise": noise,
                "correlation": float(np.corrcoef(within.T)[0, 1]),
                "nb_accuracy": float(nb_acc),
                "lr_accuracy": float(lr_acc),
                "nb_loss": float(nb_loss),
                "lr_loss": float(lr_loss),
            }
        )
    return rows


def plot_boundaries(noises=(0.5, 2.0), path: str = FIGURE_PATH) -> str:
    """Both decision boundaries on one training set per noise level."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(noises), figsize=(5.5 * len(noises), 4.8), squeeze=False)
    for ax, noise in zip(axes[0], noises):
        X, y = make_correlated_data(500, noise, seed=0)
        lo, hi = X.min(axis=0) - 0.5, X.max(axis=0) + 0.5
        xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], 200), np.linspace(lo[1], hi[1], 200))
        grid = np.column_stack([xx.ravel(), yy.ravel()])
        ax.scatter(*X[y == 0].T, c="C0", marker="o", s=12, alpha=0.5, label="class 0")
        ax.scatter(*X[y == 1].T, c="C3", marker="^", s=12, alpha=0.5, label="class 1")
        for model, style, name in (
            (GaussianNB(), "-", "Naive Bayes"),
            (ScaledLogisticRegression(), "--", "logistic regression"),
        ):
            proba = model.fit(X, y).predict_proba(grid)[:, 1].reshape(xx.shape)
            ax.contour(xx, yy, proba, levels=[0.5], colors="k", linestyles=style, linewidths=2)
            ax.plot([], [], "k" + style, lw=2, label=name)
        ax.set(xlabel="$x_1$", ylabel="$x_2$", title=f"$x_2 = 2 x_1$ + noise, noise {noise:g}")
        ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> list[dict]:
    rows = noise_sweep()
    print("      | correlation  | accuracy           | log loss")
    print("noise | inside class | Naive B.  logistic | Naive B.  logistic")
    for r in rows:
        print(
            f"{r['noise']:>5g} | {r['correlation']:>12.3f} | {r['nb_accuracy']:>8.4f}  "
            f"{r['lr_accuracy']:>8.4f} | {r['nb_loss']:>8.4f}  {r['lr_loss']:>8.4f}"
        )
    worst = max(rows, key=lambda r: r["lr_accuracy"] - r["nb_accuracy"])
    gap = 100 * (worst["lr_accuracy"] - worst["nb_accuracy"])
    print(f"\nLargest accuracy cost for Naive Bayes: {gap:.1f} points at noise {worst['noise']:g}.")
    print("With almost no noise, x2 repeats x1: counting it twice doubles the confidence but")
    print("keeps the same winner, so the accuracy survives and only the probabilities suffer")
    print("(see the log loss). The Naive Bayes boundary is tilted, but a thin cloud has almost no")
    print("points between the two boundaries. Medium noise puts points there, which costs a")
    print("little accuracy. With a lot of noise, x2 gets little weight and does little harm.")
    print(f"Figure saved to {plot_boundaries()}")
    return rows


if __name__ == "__main__":
    main()
