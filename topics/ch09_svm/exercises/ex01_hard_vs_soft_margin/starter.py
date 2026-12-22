"""
Starter for Exercise 1: Hard vs Soft Margin
Chapter 9 - Support Vector Machines
Difficulty: Easy

Train a linear SVM with C = 1e6 (hard margin) and C = 1 (soft margin) on
separable data. Which has the wider margin? Which has fewer support vectors?
Fill in the TODOs, then run this file.
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import KernelSVM


def make_separable_data(
    n_samples: int = 140, gap: float = 0.25, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Uniform points labeled by the line x1 + x2 = 0, with an empty band around it (provided)."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3, 3, size=(n_samples, 2))
    distance = (X[:, 0] + X[:, 1]) / np.sqrt(2)
    keep = np.abs(distance) > gap
    return X[keep], (distance[keep] > 0).astype(int)


def weight_vector(model: KernelSVM) -> np.ndarray:
    """Return w = sum_i alpha_i y_i x_i for a linear-kernel model."""
    # TODO: model.dual_coef_ (shape (1, n_sv)) already holds alpha_i * y_i,
    # and model.support_vectors_ holds the matching x_i.
    raise NotImplementedError("TODO: implement weight_vector")


def margin_width(model: KernelSVM) -> float:
    """Return 2 / ||w||."""
    # TODO
    raise NotImplementedError("TODO: implement margin_width")


def fit_margins(X: np.ndarray, y: np.ndarray, C_values=(1e6, 1.0)) -> list[dict]:
    """Fit one linear SVM per C.

    Return one dict per C with keys ``C``, ``model``, ``train_acc``, ``n_sv``,
    ``width`` and ``n_inside`` (points with y_i f(x_i) clearly below 1).
    """
    # TODO: KernelSVM(C=C, kernel="linear", selection="max_violation").fit(X, y)
    raise NotImplementedError("TODO: implement fit_margins")


def main() -> None:
    X, y = make_separable_data()
    print(f"Separable data: {len(X)} points, class counts {np.bincount(y)}")
    try:
        for r in fit_margins(X, y):
            print(f"C={r['C']:g}: width {r['width']:.3f}, {r['n_sv']} support vectors")
        # TODO: plot both boundaries with the lines f(x) = -1 and f(x) = +1.
    except NotImplementedError as exc:
        print(f"Not done yet: {exc}")


if __name__ == "__main__":
    main()
