"""Solution for Chapter 7, Exercise 2: Training Without Scaling (Easy).

Train logistic regression on the raw heart disease features and on standardized ones, and
compare the iterations needed to converge, the test accuracy and the coefficient sizes.

Without a penalty, standardizing is only a change of units, so both models share the same
lowest possible training loss. That gives a fair convergence test: count the iterations
until the training loss is within ``tol`` of that optimum.

How large may the learning rate be? The curvature of the log loss is at most L, the
largest eigenvalue of ``X^T X / (4m)`` (with the column of ones), and the loss cannot go
up for steps below 2 / L. ``largest_safe_step`` computes that bound; each model trains at
two thirds of its own bound.

Run from the repository root:
    python topics/ch07_logistic_regression/exercises/ex02_training_without_scaling/solution.py
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from ml_from_scratch import LogisticRegression, StandardScaler, load_heart_disease
from ml_from_scratch.datasets import HEART_FEATURES


def load_heart_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The stratified 80/20 split of the chapter; labels are 1 = disease."""
    X, y = load_heart_disease()
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def _curvature(X: np.ndarray) -> np.ndarray:
    """Eigenvalues of ``X^T X / (4m)`` with an intercept column, in ascending order."""
    Xb = np.column_stack([np.ones(len(X)), X])
    return np.linalg.eigvalsh(Xb.T @ Xb / (4 * len(X)))


def largest_safe_step(X: np.ndarray) -> float:
    """2 / L: below this learning rate the log loss cannot go up."""
    return float(2 / _curvature(X)[-1])


def condition_number(X: np.ndarray) -> float:
    """Steepest over flattest curvature; large means a long, narrow valley."""
    eigenvalues = _curvature(X)
    return float(eigenvalues[-1] / eigenvalues[0])


def iterations_to_converge(cost_history, optimum: float, tol: float = 0.01) -> int | None:
    """First iteration (1-based) with a loss within ``tol`` of ``optimum``, else None."""
    hits = np.flatnonzero(np.asarray(cost_history) <= optimum + tol)
    return int(hits[0]) + 1 if hits.size else None


def compare_scaling(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    n_iters: int = 5000,
    tol: float = 0.01,
) -> dict:
    """Train on raw and on standardized features with the same iteration budget."""
    scaler = StandardScaler().fit(X_train)
    data = {
        "scaled": (scaler.transform(X_train), scaler.transform(X_test)),
        "raw": (X_train, X_test),
    }
    out: dict = {}
    for name, (Xtr, Xte) in data.items():
        lr = largest_safe_step(Xtr) * 2 / 3
        model = LogisticRegression(learning_rate=lr, n_iters=n_iters, penalty=None)
        model.fit(Xtr, y_train)
        out[name] = {
            "learning_rate": lr,
            "condition": condition_number(Xtr),
            "cost_history": model.cost_history_,
            "test_accuracy": model.score(Xte, y_test),
            "coef": model.coef_,
        }
    # The scaled run has converged, so its loss is the optimum both runs aim for.
    optimum = min(out["scaled"]["cost_history"])
    for name in data:
        out[name]["iterations"] = iterations_to_converge(out[name]["cost_history"], optimum, tol)
    # The same scaled model written for raw units: what the raw run would reach in the end.
    out["scaled"]["coef_raw_units"] = out["scaled"]["coef"] / scaler.scale_
    out["optimum"] = optimum
    return out


def main(n_iters: int = 5000) -> dict:
    res = compare_scaling(*load_heart_split(), n_iters=n_iters)
    scaled, raw = res["scaled"], res["raw"]
    print(f"Lowest training loss: {res['optimum']:.4f}\n")
    for name in ("scaled", "raw"):
        r = res[name]
        n = r["iterations"] if r["iterations"] is not None else f"more than {n_iters}"
        print(
            f"{name:>6}: learning rate {r['learning_rate']:.2g}, "
            f"condition number {r['condition']:.3g}"
        )
        print(f"        iterations to within 0.01 of the optimum: {n}")
        print(
            f"        final loss {r['cost_history'][-1]:.4f}, "
            f"test accuracy {r['test_accuracy']:.4f}"
        )
    print("\nfeature  | scaled w | same model, raw units | raw w so far")
    for i, feature in enumerate(HEART_FEATURES):
        print(
            f"{feature:<8} | {scaled['coef'][i]:>8.3f} | "
            f"{scaled['coef_raw_units'][i]:>21.4f} | {raw['coef'][i]:>12.4f}"
        )
    print("\nRaw cholesterol values near 250 make the loss very steep in one direction, so the")
    print("learning rate must be tiny, and the flat directions then hardly move. With")
    print("standardized features one learning rate suits every direction.")
    return res


if __name__ == "__main__":
    main()
