"""Starter for Chapter 15, Exercise 3: Regression Metrics.

Add ``mean_absolute_error`` and ``r_squared`` to the evaluation metrics,
following the pattern of ``precision_recall_f1`` (plain NumPy functions of
``y_true`` and ``y_pred``), and use them on a linear regression pipeline.

    MAE = mean(|y - y_hat|)
    R^2 = 1 - SS_res / SS_tot,  SS_res = sum((y - y_hat)^2),  SS_tot = sum((y - mean(y))^2)

Fill in the TODOs, then run::

    python scripts/run_exercise.py --chapter 15 --exercise 3 --variant starter
"""

from __future__ import annotations

import numpy as np
from ml_from_scratch import LinearRegression, Pipeline, StandardScaler, train_test_split


def _as_1d(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
    if y_true.size == 0:
        raise ValueError("metrics need at least one sample")
    return y_true, y_pred


def mean_absolute_error(y_true, y_pred) -> float:
    """Average absolute residual, in the units of the target."""
    # TODO: use _as_1d, then average the absolute residuals.
    raise NotImplementedError("TODO: implement mean_absolute_error")


def mean_squared_error(y_true, y_pred) -> float:
    """Average squared residual (kept here so the report is self-contained)."""
    y_true, y_pred = _as_1d(y_true, y_pred)
    return float(np.mean((y_true - y_pred) ** 2))


def r_squared(y_true, y_pred) -> float:
    """Coefficient of determination.

    1.0 is a perfect fit, 0.0 is no better than always predicting the mean of
    ``y_true``, and a negative value is worse than that. If ``y_true`` is
    constant, SS_tot is zero and the ratio is undefined; we return 1.0 for a
    perfect prediction and 0.0 otherwise (scikit-learn's convention).
    """
    # TODO: compute SS_res and SS_tot; handle SS_tot == 0 as described above.
    raise NotImplementedError("TODO: implement r_squared")


def regression_metrics(y_true, y_pred) -> tuple[float, float, float]:
    """Return (MAE, RMSE, R^2), mirroring ``precision_recall_f1``'s tuple return. Provided."""
    return (
        mean_absolute_error(y_true, y_pred),
        float(np.sqrt(mean_squared_error(y_true, y_pred))),
        r_squared(y_true, y_pred),
    )


def make_regression_data(
    n_samples: int = 300, noise: float = 1.0, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """y = X @ w + noise, with features on different scales. Returns X, y, w."""
    rng = np.random.default_rng(random_state)
    w = np.array([3.0, -2.0, 0.5, 0.0])
    X = rng.normal(size=(n_samples, w.size)) * np.array([1.0, 5.0, 0.2, 10.0])
    y = X @ w + 4.0 + noise * rng.normal(size=n_samples)
    return X, y, w


def evaluate_linear_regression(
    X: np.ndarray, y: np.ndarray, test_size: float = 0.25, n_iters: int = 1000, seed: int = 0
) -> dict[str, tuple[float, float, float]]:
    """Fit scaler -> LinearRegression, return metrics for train, test and a mean baseline."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LinearRegression(learning_rate=0.5, n_iters=n_iters)),
        ]
    )
    pipe.fit(X_train, y_train)
    baseline = np.full_like(y_test, y_train.mean())
    return {
        "train": regression_metrics(y_train, pipe.predict(X_train)),
        "test": regression_metrics(y_test, pipe.predict(X_test)),
        "mean_baseline": regression_metrics(y_test, baseline),
    }


def main() -> None:
    print("Chapter 15, Exercise 3 (starter): regression metrics")
    X, y, _ = make_regression_data()
    try:
        for name, (mae, rmse, r2) in evaluate_linear_regression(X, y).items():
            print(f"{name:<14} MAE {mae:.4f}  RMSE {rmse:.4f}  R^2 {r2:.4f}")
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
