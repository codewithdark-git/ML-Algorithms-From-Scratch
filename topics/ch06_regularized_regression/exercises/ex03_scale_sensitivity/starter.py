"""Starter for Chapter 6, Exercise 3: Scale Sensitivity.

Fit Ridge to one feature in [0, 1] and one in [0, 10000], raw and standardized,
and see which coefficient pays for the penalty. The data is provided.

Fill in the TODOs in order, then run::

    python scripts/run_exercise.py --chapter 6 --exercise 3 --variant starter
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import RidgeRegression, StandardScaler, r2_score, train_test_split  # noqa: F401

TRUE_COEF = np.array([2.0, 0.0003])
TRUE_INTERCEPT = 5.0


def make_two_scale_data(
    n_samples: int = 100, noise: float = 0.3, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """``x1 ~ U[0, 1]``, ``x2 ~ U[0, 10000]``, ``y = 5 + 2 x1 + 0.0003 x2 + noise``.

    Over their ranges the two features move ``y`` by similar amounts, 2 and 3.
    """
    rng = np.random.default_rng(random_state)
    X = np.column_stack((rng.uniform(0, 1, n_samples), rng.uniform(0, 10_000, n_samples)))
    return X, TRUE_INTERCEPT + X @ TRUE_COEF + rng.normal(0.0, noise, n_samples)


def compare_raw_vs_scaled(X_train, X_test, y_train, y_test, alpha: float = 1.0) -> dict:
    """Fit Ridge on raw and on standardized features.

    Coefficients are reported in original units for both fits. ``*_kept`` is the share of
    each least-squares coefficient that survives the penalty.
    """
    # TODO 1. Fit RidgeRegression with fit_normal_equation three times: alpha = 0 on raw data,
    #         alpha on raw data, and alpha on data scaled with training statistics.
    # TODO 2. Convert the scaled coefficients back to original units (divide by scaler.scale_).
    # TODO 3. Return a dict with ols_coef, raw_coef, scaled_coef, raw_kept, scaled_kept,
    #         ols_test_r2, raw_test_r2 and scaled_test_r2.
    raise NotImplementedError("TODO 1: write compare_raw_vs_scaled")


def main() -> None:
    X, y = make_two_scale_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
    print(f"Feature ranges: {np.ptp(X, axis=0).round(2)}, true coefficients {TRUE_COEF}")
    for alpha in (1.0, 2.0 * len(y_train)):  # lambda = 1 on scikit-learn's and the book's scale
        print(f"alpha = {alpha:g}")
        for key, value in compare_raw_vs_scaled(X_train, X_test, y_train, y_test, alpha).items():
            print(f"  {key}: {value}")
    # TODO 4: why does the penalty hit x1 so much harder on raw data?


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        print(f"Not finished yet: {error}")
