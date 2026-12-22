"""
Starter for Exercise 5: Polynomial Kernel Comparison
Chapter 9 - Support Vector Machines
Difficulty: Hard

Labels follow y = sign(x1^2 + x2^2 - 1). Train SVMs with polynomial kernels of
degree 1, 2 and 4 and plot the boundaries. Which degree matches the true
boundary? Does degree 4 overfit? Fill in the TODOs, then run this file.
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import KernelSVM

FIGURE_PATH = "figures/generated/polynomial_kernel_comparison.png"
DEGREES = (1, 2, 4)
C = 10.0


def make_circle_labels(n_samples: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Uniform points in [-2, 2]^2 with y = sign(x1^2 + x2^2 - 1), in {-1, +1}."""
    # TODO: draw X with np.random.default_rng(seed), then compute the labels.
    raise NotImplementedError("TODO: implement make_circle_labels")


def fit_degree(X: np.ndarray, y: np.ndarray, degree: int, C: float = C) -> KernelSVM:
    """SVM with kernel (x . z + 1)^degree."""
    # TODO: KernelSVM(kernel="poly", ...) with gamma=1.0, coef0=1.0 and
    # selection="max_violation". Think about what coef0=0 would leave out.
    raise NotImplementedError("TODO: implement fit_degree")


def compare_degrees(n_train: int, n_repeats: int = 5, degrees=DEGREES) -> list[dict]:
    """Mean ``train_acc``, ``test_acc`` and ``n_sv`` per degree over several datasets."""
    # TODO: use one seed per repeat and a separate, larger test set.
    raise NotImplementedError("TODO: implement compare_degrees")


def plot_boundaries(
    X: np.ndarray, y: np.ndarray, degrees=DEGREES, path: str = FIGURE_PATH
) -> str:
    """One panel per degree with the true circle drawn; save to ``path`` and return it."""
    # TODO
    raise NotImplementedError("TODO: implement plot_boundaries")


def main() -> None:
    print(f"Comparing polynomial degrees {DEGREES}")
    try:
        X, y = make_circle_labels()
        print(f"{len(X)} points, {np.mean(y == 1):.2f} of them outside the circle")
        for row in compare_degrees(200):
            print(row)
        print("Saved", plot_boundaries(X, y))
    except NotImplementedError as exc:
        print(f"Not done yet: {exc}")


if __name__ == "__main__":
    main()
