"""Starter for Chapter 6, Exercise 4: Intercept Penalty Effect.

Change Ridge so the penalty also covers the intercept and see what happens to the
predictions. The data and the comparison are provided.

``RidgeRegression`` minimizes ``||Xw - y||^2 / (2n) + (alpha / 2n) ||w||^2`` with the
intercept (index 0 of ``weights``) left out of the penalty.

Fill in the TODOs in order, then run::

    python scripts/run_exercise.py --chapter 6 --exercise 4 --variant starter
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import RidgeRegression, StandardScaler, r2_score, train_test_split


class RidgeWithInterceptPenalty(RidgeRegression):
    """Ridge whose L2 penalty includes the intercept (full-batch training only)."""

    def _compute_gradient(self, X, y, weights):
        # TODO 1. Return the gradient of the cost with every weight penalized, index 0 included.
        #         X already contains the column of ones.
        raise NotImplementedError("TODO 1: write _compute_gradient")

    def _compute_cost(self, X, y, weights):
        # TODO 2. Return the matching cost.
        raise NotImplementedError("TODO 2: write _compute_cost")


def make_offset_data(
    n_samples: int = 200, intercept: float = 50.0, noise: float = 2.0, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Three Gaussian features and a target whose mean is far from zero."""
    rng = np.random.default_rng(random_state)
    X = rng.standard_normal((n_samples, 3))
    return X, intercept + X @ [2.0, -1.5, 0.5] + rng.normal(0.0, noise, n_samples)


def compare_intercept_penalty(
    X_train, X_test, y_train, y_test, lam: float = 0.05, n_iters: int = 300
) -> dict:
    """Train both versions on standardized features with the book's strength ``lam``."""
    scaler = StandardScaler().fit(X_train)
    alpha = 2 * len(y_train) * lam
    results = {}
    for name, cls in (("unpenalized", RidgeRegression), ("penalized", RidgeWithInterceptPenalty)):
        model = cls(alpha=alpha, learning_rate=0.3, n_iters=n_iters)
        model.fit(scaler.transform(X_train), y_train)
        y_pred = model.predict(scaler.transform(X_test))
        results[name] = {
            "intercept": model.intercept_,
            "coef": model.coef_,
            "y_pred": y_pred,
            "test_r2": float(r2_score(y_test, y_pred)),
            "mean_error": float(np.mean(y_pred - y_test)),
        }
    return results


def main(lam: float = 0.05) -> None:
    X, y = make_offset_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
    print(f"{len(y)} samples, true intercept 50, mean(y_train) = {y_train.mean():.3f}")
    results = compare_intercept_penalty(X_train, X_test, y_train, y_test, lam)
    for name, res in results.items():
        print(f"{name}: intercept {res['intercept']:.3f}, coef {res['coef'].round(3)}, "
              f"test R^2 {res['test_r2']:.4f}, mean error {res['mean_error']:+.3f}")
    # TODO 3: derive the penalized intercept by hand for centered features.
    # TODO 4: why does this penalty hurt without reducing overfitting?


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        print(f"Not finished yet: {error}")
