"""Solution for Chapter 6, Exercise 5: Closed-Form vs Gradient Descent for Ridge (Medium).

Fit the same Ridge model with ``fit_normal_equation()`` (the book's
``fit_ridge_closed()``) and with gradient descent ``fit()``, then compare
coefficients, accuracy and run time on 100 and on 10,000 samples.

Both methods of ``RidgeRegression`` minimize the same objective, so one
``alpha`` serves both. It equals ``2 n`` times the book's lambda.

"More accurate" is measured with the gradient of the Ridge cost, which is zero
at the exact minimum.
"""

from __future__ import annotations

import time

import numpy as np

from ml_from_scratch import RidgeRegression, StandardScaler


def make_data(
    n_samples: int, n_features: int = 20, noise: float = 0.5, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Standardized Gaussian features and a linear target."""
    rng = np.random.default_rng(random_state)
    X = rng.standard_normal((n_samples, n_features))
    y = 3.0 + X @ rng.standard_normal(n_features) + rng.normal(0.0, noise, n_samples)
    return StandardScaler().fit_transform(X), y


def gradient_norm(model: RidgeRegression, X: np.ndarray, y: np.ndarray) -> float:
    """Norm of the Ridge gradient at the fitted weights; 0 at the exact minimum."""
    errors = model.predict(X) - y
    grad_w = (X.T @ errors + model.alpha * model.coef_) / len(y)
    return float(np.hypot(np.linalg.norm(grad_w), errors.mean()))


def compare_solvers(
    X: np.ndarray, y: np.ndarray, lam: float = 0.05, learning_rate: float = 0.3,
    n_iters: int = 300,
) -> dict:
    """Fit with both solvers, time them and measure how far apart they end."""
    alpha = 2 * len(y) * lam

    start = time.perf_counter()
    closed = RidgeRegression(alpha=alpha).fit_normal_equation(X, y)
    closed_time = time.perf_counter() - start

    start = time.perf_counter()
    gd = RidgeRegression(alpha=alpha, learning_rate=learning_rate, n_iters=n_iters).fit(X, y)
    gd_time = time.perf_counter() - start

    return {
        "alpha": alpha,
        "closed": closed,
        "gd": gd,
        "max_coef_diff": float(np.max(np.abs(closed.coef_ - gd.coef_))),
        "closed_gradient": gradient_norm(closed, X, y),
        "gd_gradient": gradient_norm(gd, X, y),
        "closed_time": closed_time,
        "gd_time": gd_time,
    }


def main() -> dict:
    results = {}
    for n_samples in (100, 10_000):
        X, y = make_data(n_samples)
        print(f"{n_samples} samples, {X.shape[1]} features, lambda = 0.05")
        for n_iters in (10, 50, 300):
            res = results[n_samples, n_iters] = compare_solvers(X, y, n_iters=n_iters)
            print(f"  gradient descent, {n_iters:>3} steps: {1000 * res['gd_time']:>8.2f} ms, "
                  f"largest coefficient difference {res['max_coef_diff']:.1e}, "
                  f"gradient norm {res['gd_gradient']:.1e}")
        print(f"  closed form:                 {1000 * res['closed_time']:>8.2f} ms, "
              f"gradient norm {res['closed_gradient']:.1e}")
    print("\nGradient descent reaches the closed-form answer once it has run long enough;")
    print("stopped early, it is the less accurate of the two. With 20 features the closed")
    print("form is one small linear system, while each gradient step reads all the data.")
    print("The balance changes when there are many thousands of features, because solving")
    print("the system costs on the order of d^3 operations.")
    return results


if __name__ == "__main__":
    main()
