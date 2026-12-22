"""
Starter for Exercise 2: Gamma Sweep
Chapter 9 - Support Vector Machines
Difficulty: Easy

Train RBF SVMs with gamma in {0.1, 1, 10} and C = 1 on the moons data, plot the
three boundaries, and explain how gamma changes the boundary and the number of
support vectors. Fill in the TODOs, then run this file.
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_moons

from ml_from_scratch import KernelSVM  # noqa: F401

FIGURE_PATH = "figures/generated/gamma_sweep.png"
GAMMAS = (0.1, 1.0, 10.0)


def load_moons() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The chapter's 100 training points, plus 1,000 fresh points for testing (provided)."""
    X_train, y_train = make_moons(n_samples=100, noise=0.1, random_state=42)
    X_test, y_test = make_moons(n_samples=1000, noise=0.1, random_state=0)
    return X_train, y_train, X_test, y_test


def grid_points(X: np.ndarray, n: int = 150, pad: float = 0.5):
    """Regular grid that covers ``X``: xx, yy and the stacked points (provided)."""
    (x0, y0), (x1, y1) = X.min(axis=0) - pad, X.max(axis=0) + pad
    xx, yy = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    return xx, yy, np.c_[xx.ravel(), yy.ravel()]


def gamma_sweep(X_train, y_train, X_test, y_test, gammas=GAMMAS, C: float = 1.0) -> list[dict]:
    """Fit one RBF SVM per gamma.

    Return one dict per gamma with keys ``gamma``, ``model``, ``train_acc``,
    ``test_acc``, ``n_sv`` and ``n_at_bound`` (multipliers ``alpha_`` equal to C).
    """
    # TODO: KernelSVM(C=C, kernel="rbf", gamma=gamma, selection="max_violation")
    raise NotImplementedError("TODO: implement gamma_sweep")


def plot_sweep(
    results: list[dict], X: np.ndarray, y: np.ndarray, path: str = FIGURE_PATH
) -> str:
    """One panel per gamma; save to ``path`` and return it."""
    # TODO: evaluate model.decision_function on grid_points(X) and draw its zero contour.
    raise NotImplementedError("TODO: implement plot_sweep")


def main() -> None:
    X_train, y_train, X_test, y_test = load_moons()
    print(f"Moons: {len(X_train)} training points, {len(X_test)} test points")
    try:
        results = gamma_sweep(X_train, y_train, X_test, y_test)
        for r in results:
            print(f"gamma={r['gamma']:g}: test {r['test_acc']:.3f}, {r['n_sv']} support vectors")
        print("Saved", plot_sweep(results, X_train, y_train))
    except NotImplementedError as exc:
        print(f"Not done yet: {exc}")


if __name__ == "__main__":
    main()
