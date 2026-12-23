"""Starter for Chapter 5, Exercise 1: Third Feature.

Add the age of the house to the house price example, fit all three features and
convert the coefficients back to dollars per unit. The data generator is provided.

Fill in the TODOs in order, then run::

    python scripts/run_exercise.py --chapter 5 --exercise 1 --variant starter
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import LinearRegression, StandardScaler  # noqa: F401

FEATURES = ("size", "bedrooms", "age")
TRUE_INTERCEPT = 50_000.0
TRUE_COEF = np.array([150.0, 20_000.0, -2_000.0])


def make_house_data(
    n_samples: int = 200, noise: float = 40_000.0, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``X`` (size in sq ft, bedrooms, age in years) and ``y`` (price in dollars)."""
    rng = np.random.default_rng(random_state)
    size = rng.uniform(500, 3500, n_samples)
    bedrooms = rng.integers(1, 6, n_samples)  # 1 to 5
    age = rng.integers(0, 51, n_samples)  # 0 to 50
    X = np.column_stack((size, bedrooms, age)).astype(float)
    y = TRUE_INTERCEPT + X @ TRUE_COEF + rng.normal(0.0, noise, n_samples)
    return X, y


def fit_original_units(
    X: np.ndarray, y: np.ndarray, learning_rate: float = 0.1, n_iters: int = 1000
) -> tuple[np.ndarray, float, float]:
    """Fit on standardized features and return ``(coef, intercept, r2)`` in original units."""
    # TODO 1. Standardize X with StandardScaler.
    # TODO 2. Fit LinearRegression(learning_rate=..., n_iters=...) on the scaled features.
    # TODO 3. Divide each coefficient by scaler.scale_ and correct the intercept for scaler.mean_.
    # TODO 4. Return (coef, intercept, r2).
    raise NotImplementedError("TODO 1: write fit_original_units")


def main() -> None:
    X, y = make_house_data()
    print(f"{len(y)} houses with features {FEATURES}")
    print(f"True values: intercept {TRUE_INTERCEPT:,.0f}, coefficients {TRUE_COEF}")
    coef, intercept, r2 = fit_original_units(X, y)
    print(f"Learned:     intercept {intercept:,.0f}, coefficients {coef.round(1)}, R^2 {r2:.4f}")
    # TODO 5: compare with LinearRegression().fit_normal_equation(X, y).
    # TODO 6: in one sentence, what does the sign of the age coefficient mean?


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        print(f"Not finished yet: {error}")
