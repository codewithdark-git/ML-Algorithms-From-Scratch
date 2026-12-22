"""
Solution for Exercise 1: Hard vs Soft Margin
Chapter 9 - Support Vector Machines
Difficulty: Easy

Train a linear SVM with C = 1e6 (hard margin) and C = 1 (soft margin) on data
that a straight line separates perfectly. Compare the margin width 2 / ||w||
and the number of support vectors.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np

from ml_from_scratch import KernelSVM

FIGURE_PATH = "figures/generated/hard_vs_soft_margin.png"


def make_separable_data(
    n_samples: int = 140, gap: float = 0.25, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Uniform points labeled by the line x1 + x2 = 0, with an empty band around it.

    Every point closer than ``gap`` to the line is removed, so the classes are
    separable with a margin of at least ``2 * gap`` and no label is noisy.
    """
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3, 3, size=(n_samples, 2))
    distance = (X[:, 0] + X[:, 1]) / np.sqrt(2)
    keep = np.abs(distance) > gap
    return X[keep], (distance[keep] > 0).astype(int)


def weight_vector(model: KernelSVM) -> np.ndarray:
    """w = sum_i alpha_i y_i x_i; ``dual_coef_`` already stores alpha_i * y_i."""
    return model.dual_coef_.ravel() @ model.support_vectors_


def margin_width(model: KernelSVM) -> float:
    """Distance between the lines f(x) = -1 and f(x) = +1."""
    return float(2.0 / np.linalg.norm(weight_vector(model)))


def fit_margins(X: np.ndarray, y: np.ndarray, C_values=(1e6, 1.0)) -> list[dict]:
    """Fit one linear SVM per C and record its margin and support vectors."""
    results = []
    for C in C_values:
        # The maximal-violating-pair rule is deterministic and still converges at C = 1e6.
        model = KernelSVM(C=C, kernel="linear", selection="max_violation").fit(X, y)
        signs = np.where(y == model.classes_[1], 1, -1)
        functional_margin = signs * model.decision_function(X)
        results.append({
            "C": C,
            "model": model,
            "train_acc": model.score(X, y),
            "n_sv": len(model.support_),
            "width": margin_width(model),
            "n_inside": int(np.sum(functional_margin < 1 - 0.01)),
        })
    return results


def plot_margins(
    results: list[dict], X: np.ndarray, y: np.ndarray, path: str = FIGURE_PATH
) -> str:
    """Boundary (solid), margin lines (dashed) and support vectors (circled) per C."""
    axis = np.linspace(-3.2, 3.2, 200)
    xx, yy = np.meshgrid(axis, axis)
    points = np.c_[xx.ravel(), yy.ravel()]
    fig, axes = plt.subplots(1, len(results), figsize=(5.5 * len(results), 5))
    for ax, r in zip(np.atleast_1d(axes), results):
        zz = r["model"].decision_function(points).reshape(xx.shape)
        ax.contour(xx, yy, zz, levels=[-1, 0, 1], colors="k", linestyles=["--", "-", "--"])
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", s=20)
        sv = r["model"].support_vectors_
        ax.scatter(sv[:, 0], sv[:, 1], s=110, facecolors="none", edgecolors="k")
        ax.set_title(f"C = {r['C']:g}: width {r['width']:.2f}, {r['n_sv']} support vectors")
        ax.set_aspect("equal")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> list[dict]:
    X, y = make_separable_data()
    print(f"Separable data: {len(X)} points, class counts {np.bincount(y)}")
    results = fit_margins(X, y)
    print(f"{'C':>9} {'train acc':>9} {'width':>7} {'SVs':>4} {'inside margin':>13}")
    for r in results:
        print(f"{r['C']:>9g} {r['train_acc']:>9.3f} {r['width']:>7.3f} {r['n_sv']:>4} "
              f"{r['n_inside']:>13}")
    wider = max(results, key=lambda r: r["width"])
    fewer = min(results, key=lambda r: r["n_sv"])
    print(f"\nWider margin: C = {wider['C']:g}. Fewer support vectors: C = {fewer['C']:g}.")
    print("The soft margin pays C per unit of slack and lets a few points sit inside a wider")
    print("band; each of those points is a support vector. The hard margin allows none.")
    print(f"Saved {plot_margins(results, X, y)}")
    return results


if __name__ == "__main__":
    main()
