"""Solution for Chapter 5, Exercise 1: Third Feature (Easy).

Add the age of the house to the house price example, fit all three features and
check that the learned coefficients are close to the ones that made the data.

The features have very different ranges, so gradient descent runs on
standardized columns. The coefficients are then converted back to dollars per
square foot, per bedroom and per year. The normal equation confirms them.
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import LinearRegression, StandardScaler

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
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = LinearRegression(learning_rate=learning_rate, n_iters=n_iters).fit(X_scaled, y)
    # One standard deviation of feature j is scale_j original units.
    coef = model.coef_ / scaler.scale_
    intercept = model.intercept_ - coef @ scaler.mean_
    return coef, float(intercept), model.score(X_scaled, y)


def main() -> dict:
    X, y = make_house_data()
    coef, intercept, r2 = fit_original_units(X, y)
    exact = LinearRegression().fit_normal_equation(X, y)

    print(f"{len(y)} houses, price = 50,000 + 150 size + 20,000 bedrooms - 2,000 age + noise")
    print(f"{'':>10} | {'true':>10} | {'learned':>10} | {'normal eq.':>10}")
    print(f"{'intercept':>10} | {TRUE_INTERCEPT:>10,.0f} | {intercept:>10,.0f} | "
          f"{exact.intercept_:>10,.0f}")
    for name, true, learned, check in zip(FEATURES, TRUE_COEF, coef, exact.coef_):
        print(f"{name:>10} | {true:>10,.1f} | {learned:>10,.1f} | {check:>10,.1f}")
    print(f"R^2 = {r2:.4f}")
    print("\nThe age coefficient is negative: with size and bedrooms held fixed, each extra")
    print(f"year of age lowers the predicted price by about ${-coef[2]:,.0f}.")
    print("The learned values miss the true ones only because the prices contain noise.")
    return {"coef": coef, "intercept": intercept, "r2": r2, "exact": exact}


if __name__ == "__main__":
    main()
