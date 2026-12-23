"""Solution for Chapter 6, Exercise 4: Intercept Penalty Effect (Medium).

Change Ridge's gradient descent ``fit()`` so the penalty also covers the
intercept, refit, and compare with the version that leaves it alone.

``RidgeRegression.fit`` minimizes ``||Xw - y||^2 / (2n) + (alpha / 2n) ||w||^2``
and masks the intercept out of the penalty. The subclass drops that mask.
With standardized features the intercept separates from the other weights, so
the two minimizers are

    unpenalized:  b = mean(y)
    penalized:    b = mean(y) / (1 + alpha / n)

while the feature weights are identical. In the book's notation
``alpha = 2 n lambda``, so the penalized intercept is ``mean(y) / (1 + 2 lambda)``.
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import RidgeRegression, StandardScaler, r2_score, train_test_split


class RidgeWithInterceptPenalty(RidgeRegression):
    """Ridge whose L2 penalty includes the intercept (full-batch training only)."""

    def _compute_gradient(self, X, y, weights):
        n_samples = X.shape[0]
        # The parent multiplies the penalty by 0 at index 0. Here nothing is masked.
        return X.T @ (X @ weights - y) / n_samples + (self.alpha / n_samples) * weights

    def _compute_cost(self, X, y, weights):
        errors = X @ weights - y
        return float((errors @ errors + self.alpha * weights @ weights) / (2 * X.shape[0]))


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


def main(lam: float = 0.05) -> dict:
    X, y = make_offset_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
    results = compare_intercept_penalty(X_train, X_test, y_train, y_test, lam)

    print(f"True intercept 50, lambda = {lam:g}, mean(y_train) = {y_train.mean():.3f}, "
          f"mean / (1 + 2 lambda) = {y_train.mean() / (1 + 2 * lam):.3f}")
    print(f"{'intercept is':>12} | {'intercept':>9} | {'feature weights':>22} | "
          f"{'test R^2':>8} | {'mean error':>10}")
    for name, res in results.items():
        print(f"{name:>12} | {res['intercept']:>9.3f} | {str(np.round(res['coef'], 3)):>22} | "
              f"{res['test_r2']:>8.4f} | {res['mean_error']:>+10.3f}")
    shift = results["penalized"]["y_pred"] - results["unpenalized"]["y_pred"]
    print(f"\nEvery prediction moves by the same {shift.mean():.3f} (spread {np.ptp(shift):.1e}).")
    print("The intercept sets the level of the predictions, not how closely the model can")
    print("follow the data, so shrinking it adds bias without reducing overfitting.")
    return results


if __name__ == "__main__":
    main()
