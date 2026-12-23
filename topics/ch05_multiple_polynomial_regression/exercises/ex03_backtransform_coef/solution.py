"""Solution for Chapter 5, Exercise 3: Back-Transform Coefficients (Medium).

Standardize the chapter's house price data, fit it, and convert the
coefficients back to dollars per square foot and per bedroom.

With ``z_j = (x_j - mean_j) / scale_j`` the fitted model is

    y = b_s + sum_j w_s[j] * (x_j - mean_j) / scale_j,

and collecting the terms in ``x_j`` gives

    w[j] = w_s[j] / scale_j,        b = b_s - sum_j w[j] * mean_j.
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import LinearRegression, StandardScaler, r2_score

TRUE_INTERCEPT = 50_000.0
TRUE_COEF = np.array([150.0, 20_000.0])


def make_chapter_data(n_samples: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """The chapter's data. ``RandomState(42)`` repeats its ``np.random.seed(42)`` stream."""
    rng = np.random.RandomState(42)
    size = rng.rand(n_samples) * 3000 + 500
    bedrooms = rng.randint(1, 6, n_samples).astype(float)
    noise = rng.randn(n_samples) * 40000
    X = np.column_stack((size, bedrooms))
    return X, TRUE_INTERCEPT + X @ TRUE_COEF + noise


def back_transform_coefficients(
    model: LinearRegression, scaler: StandardScaler
) -> tuple[np.ndarray, float]:
    """Convert a model fitted on standardized features to original units."""
    coef = model.coef_ / scaler.scale_
    intercept = model.intercept_ - coef @ scaler.mean_
    return coef, float(intercept)


def standard_errors(X: np.ndarray, y: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Typical sampling error of ``[intercept, coef...]`` for a least-squares fit."""
    X_bias = np.column_stack((np.ones(len(y)), X))
    noise_variance = np.sum((y - y_pred) ** 2) / (len(y) - X_bias.shape[1])
    return np.sqrt(noise_variance * np.diag(np.linalg.inv(X_bias.T @ X_bias)))


def main() -> dict:
    X, y = make_chapter_data()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = LinearRegression(learning_rate=0.1, n_iters=1000).fit(X_scaled, y)
    coef, intercept = back_transform_coefficients(model, scaler)
    y_pred = X @ coef + intercept
    errors = standard_errors(X, y, y_pred)

    print("Standardized model (dollars per standard deviation):")
    print(f"  intercept {model.intercept_:,.0f}, size {model.coef_[0]:,.0f}, "
          f"bedrooms {model.coef_[1]:,.0f}")
    print(f"\n{'original units':>14} | {'true':>8} | {'learned':>9} | {'std. error':>10}")
    for name, true, learned, error in zip(
        ("intercept", "size", "bedrooms"),
        (TRUE_INTERCEPT, *TRUE_COEF), (intercept, *coef), errors
    ):
        print(f"{name:>14} | {true:>8,.0f} | {learned:>9,.2f} | {error:>10,.2f}")

    r2_scaled = model.score(X_scaled, y)
    r2_original = float(r2_score(y, y_pred))
    print(f"\nR^2 on scaled features {r2_scaled:.6f}, with back-transformed values "
          f"{r2_original:.6f}")
    print("These are the chapter's values: about $143 per square foot and $20,105 per bedroom.")
    print("They differ from 150 and 20,000 because the prices carry noise with a standard")
    print("deviation of $40,000 and we have only 200 houses. Standardization is not the")
    print("cause: a least-squares fit on the raw features gives the same numbers.")
    return {"coef": coef, "intercept": intercept, "errors": errors,
            "r2_scaled": r2_scaled, "r2_original": r2_original}


if __name__ == "__main__":
    main()
