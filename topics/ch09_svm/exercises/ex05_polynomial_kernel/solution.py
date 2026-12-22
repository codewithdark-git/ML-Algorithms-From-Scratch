"""
Solution for Exercise 5: Polynomial Kernel Comparison
Chapter 9 - Support Vector Machines
Difficulty: Hard

Labels follow y = sign(x1^2 + x2^2 - 1), so the true boundary is the unit
circle. Train SVMs with polynomial kernels of degree 1, 2 and 4 and compare
their boundaries. To judge overfitting, compare training and test accuracy,
averaged over several datasets, for a small and a larger training set.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np

from ml_from_scratch import KernelSVM

FIGURE_PATH = "figures/generated/polynomial_kernel_comparison.png"
DEGREES = (1, 2, 4)
C = 10.0


def make_circle_labels(n_samples: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Uniform points in [-2, 2]^2 with y = sign(x1^2 + x2^2 - 1), in {-1, +1}."""
    X = np.random.default_rng(seed).uniform(-2, 2, size=(n_samples, 2))
    return X, np.where(np.sum(X**2, axis=1) > 1.0, 1, -1)


def fit_degree(X: np.ndarray, y: np.ndarray, degree: int, C: float = C) -> KernelSVM:
    """SVM with kernel (x . z + 1)^degree.

    ``coef0=1`` matters: with ``coef0=0`` the degree-2 kernel has no linear
    terms, so it could not follow a circle whose center is off the origin.
    """
    model = KernelSVM(
        C=C, kernel="poly", degree=degree, gamma=1.0, coef0=1.0, selection="max_violation"
    )
    return model.fit(X, y)


def compare_degrees(n_train: int, n_repeats: int = 5, degrees=DEGREES) -> list[dict]:
    """Mean training accuracy, test accuracy and support vectors per degree."""
    rows = []
    for degree in degrees:
        scores = []
        for seed in range(n_repeats):
            X, y = make_circle_labels(n_train, seed=seed)
            X_test, y_test = make_circle_labels(4000, seed=seed + 1000)
            model = fit_degree(X, y, degree)
            scores.append((model.score(X, y), model.score(X_test, y_test), len(model.support_)))
        train_acc, test_acc, n_sv = np.mean(scores, axis=0)
        rows.append({"degree": degree, "n_train": n_train, "train_acc": float(train_acc),
                     "test_acc": float(test_acc), "n_sv": float(n_sv)})
    return rows


def plot_boundaries(
    X: np.ndarray, y: np.ndarray, degrees=DEGREES, path: str = FIGURE_PATH
) -> str:
    """One panel per degree with the true circle dashed."""
    axis = np.linspace(-2, 2, 160)
    xx, yy = np.meshgrid(axis, axis)
    points = np.c_[xx.ravel(), yy.ravel()]
    theta = np.linspace(0, 2 * np.pi, 200)
    fig, axes = plt.subplots(1, len(degrees), figsize=(5 * len(degrees), 5))
    for ax, degree in zip(np.atleast_1d(axes), degrees):
        model = fit_degree(X, y, degree)
        zz = model.decision_function(points).reshape(xx.shape)
        ax.contourf(xx, yy, np.sign(zz), levels=[-2, 0, 2], alpha=0.2, cmap="coolwarm")
        if zz.min() < 0 < zz.max():  # degree 1 can put the whole square in one class
            ax.contour(xx, yy, zz, levels=[0], colors="k")
        ax.plot(np.cos(theta), np.sin(theta), "g--", label="true boundary")
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", s=12)
        ax.set_title(f"degree {degree}: train acc {model.score(X, y):.3f}")
        ax.set_aspect("equal")
        ax.legend(loc="upper right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main(n_repeats: int = 5) -> list[dict]:
    share_outside = np.mean(make_circle_labels(4000, seed=1000)[1] == 1)
    print(f"Always answering 'outside the circle' scores {share_outside:.3f}")
    rows = compare_degrees(40, n_repeats) + compare_degrees(200, n_repeats)
    print(f"{'n_train':>7} {'degree':>6} {'train acc':>9} {'test acc':>9} {'SVs':>6}")
    for r in rows:
        print(f"{r['n_train']:>7} {r['degree']:>6} {r['train_acc']:>9.3f} {r['test_acc']:>9.3f} "
              f"{r['n_sv']:>6.1f}")
    gap = {(r["n_train"], r["degree"]): r["train_acc"] - r["test_acc"] for r in rows}
    print("\nTrain-test gap, degree 2 against degree 4: "
          f"{gap[40, 2]:.3f} and {gap[40, 4]:.3f} with 40 points, "
          f"{gap[200, 2]:.3f} and {gap[200, 4]:.3f} with 200.")
    print("Degree 1 only has straight lines and scores about the same as the constant answer.")
    print("Degree 2 contains the circle exactly, so it matches the boundary. Degree 4 contains the circle too, plus shapes nobody asked for.")
    print(f"Saved {plot_boundaries(*make_circle_labels(200, seed=0))}")
    return rows


if __name__ == "__main__":
    main()
