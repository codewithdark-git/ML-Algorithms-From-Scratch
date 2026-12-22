"""
Solution for Exercise 2: Gamma Sweep
Chapter 9 - Support Vector Machines
Difficulty: Easy

Train RBF SVMs with gamma in {0.1, 1, 10} and C = 1 on the chapter's moons data
(100 points, noise 0.1). Plot the three boundaries and compare training
accuracy, accuracy on fresh moons and the number of support vectors.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons

from ml_from_scratch import KernelSVM

FIGURE_PATH = "figures/generated/gamma_sweep.png"
GAMMAS = (0.1, 1.0, 10.0)


def load_moons() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The chapter's 100 training points, plus 1,000 fresh points for testing."""
    X_train, y_train = make_moons(n_samples=100, noise=0.1, random_state=42)
    X_test, y_test = make_moons(n_samples=1000, noise=0.1, random_state=0)
    return X_train, y_train, X_test, y_test


def grid_points(X: np.ndarray, n: int = 150, pad: float = 0.5):
    """Regular grid that covers ``X``; returns xx, yy and the stacked points."""
    (x0, y0), (x1, y1) = X.min(axis=0) - pad, X.max(axis=0) + pad
    xx, yy = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    return xx, yy, np.c_[xx.ravel(), yy.ravel()]


def gamma_sweep(X_train, y_train, X_test, y_test, gammas=GAMMAS, C: float = 1.0) -> list[dict]:
    """Fit one RBF SVM per gamma and record accuracy and support vectors."""
    results = []
    for gamma in gammas:
        model = KernelSVM(C=C, kernel="rbf", gamma=gamma, selection="max_violation")
        model.fit(X_train, y_train)
        results.append({
            "gamma": gamma,
            "model": model,
            "train_acc": model.score(X_train, y_train),
            "test_acc": model.score(X_test, y_test),
            "n_sv": len(model.support_),
            # Multipliers stuck at C belong to points inside the margin or misclassified.
            "n_at_bound": int(np.sum(model.alpha_ > C * (1 - 1e-6))),
        })
    return results


def plot_sweep(
    results: list[dict], X: np.ndarray, y: np.ndarray, path: str = FIGURE_PATH
) -> str:
    """One panel per gamma: regions, boundary, points and circled support vectors."""
    xx, yy, points = grid_points(X)
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4))
    for ax, r in zip(np.atleast_1d(axes), results):
        zz = r["model"].decision_function(points).reshape(xx.shape)
        ax.contourf(xx, yy, zz > 0, alpha=0.2, cmap="coolwarm")
        ax.contour(xx, yy, zz, levels=[0], colors="k")
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", s=15)
        sv = r["model"].support_vectors_
        ax.scatter(sv[:, 0], sv[:, 1], s=70, facecolors="none", edgecolors="k", linewidths=0.7)
        ax.set_title(f"gamma = {r['gamma']:g}: {r['n_sv']} SVs, test acc {r['test_acc']:.3f}")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> list[dict]:
    X_train, y_train, X_test, y_test = load_moons()
    results = gamma_sweep(X_train, y_train, X_test, y_test)
    print("RBF SVM, C = 1, moons with 100 training and 1,000 fresh test points")
    print(f"{'gamma':>6} {'train acc':>9} {'test acc':>9} {'SVs':>4} {'alpha = C':>9}")
    for r in results:
        print(f"{r['gamma']:>6g} {r['train_acc']:>9.3f} {r['test_acc']:>9.3f} {r['n_sv']:>4} "
              f"{r['n_at_bound']:>9}")
    print("\nA larger gamma shortens each point's reach, so the boundary goes from almost")
    print("straight to one that follows single points. The support-vector count does not")
    print("simply rise with gamma: at 0.1 the stiff boundary leaves many points inside its")
    print("margin (alpha = C), and at 10 each region needs its own nearby support vectors.")
    print(f"Saved {plot_sweep(results, X_train, y_train)}")
    return results


if __name__ == "__main__":
    main()
