"""Starter for Chapter 5, Exercise 3: Back-Transform Coefficients.

Standardize the chapter's house price data, fit it, and convert the coefficients
back to dollars per square foot and per bedroom. The data is provided.

Fill in the TODOs in order, then run::

    python scripts/run_exercise.py --chapter 5 --exercise 3 --variant starter
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import LinearRegression, StandardScaler, r2_score  # noqa: F401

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
    # TODO 1. Substitute z_j = (x_j - mean_j) / scale_j into y = b + sum_j w_j z_j and collect
    #         the terms in x_j. Use model.coef_, model.intercept_, scaler.scale_ and scaler.mean_.
    raise NotImplementedError("TODO 1: write back_transform_coefficients")


def standard_errors(X: np.ndarray, y: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Typical sampling error of ``[intercept, coef...]`` for a least-squares fit."""
    # TODO 3. Estimate the noise variance from the residuals (divide by n minus the number of
    #         weights) and return the square roots of the diagonal of variance * inv(X^T X),
    #         where X includes a column of ones.
    raise NotImplementedError("TODO 3: write standard_errors")


def main() -> None:
    X, y = make_chapter_data()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = LinearRegression(learning_rate=0.1, n_iters=1000).fit(X_scaled, y)
    print(f"Per standard deviation: {model.coef_.round(0)}, intercept {model.intercept_:,.0f}")
    coef, intercept = back_transform_coefficients(model, scaler)
    print(f"Per original unit: {coef.round(2)}, intercept {intercept:,.0f}")
    print("Chapter values:    about 143 and 20,105, intercept about 63,901")
    # TODO 2: predict with X @ coef + intercept and check that R^2 has not changed.
    y_pred = X @ coef + intercept
    print(f"Standard errors (intercept, size, bedrooms): {standard_errors(X, y, y_pred).round(1)}")
    # TODO 4: use the standard errors to explain the gap to 150 and 20,000.


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        print(f"Not finished yet: {error}")
