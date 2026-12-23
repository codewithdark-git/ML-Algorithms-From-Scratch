"""Starter for Chapter 15, Exercise 1: Mode Imputation.

Add a ``'most_frequent'`` strategy to the chapter's ``SimpleImputer`` so that it
fills each column's gaps with the column's mode. The mean and median strategies,
the data generator and the comparison helpers are provided. Fill in the TODOs,
then run::

    python scripts/run_exercise.py --chapter 15 --exercise 1 --variant starter
"""

from __future__ import annotations

import numpy as np
from ml_from_scratch import LogisticRegression, Pipeline, StandardScaler, train_test_split

STRATEGIES = ("mean", "median", "most_frequent")


class SimpleImputer:
    """Fill missing values (NaN) column by column with 'mean', 'median' or 'most_frequent'."""

    def __init__(self, strategy: str = "mean"):
        self.strategy = strategy
        self.fill_values: np.ndarray | None = None

    @staticmethod
    def _mode(column: np.ndarray) -> float:
        """Return the most frequent non-NaN value of ``column``.

        Break ties by returning the smallest of the tied values. If the column
        has no observed values at all, return 0.0.
        """
        # TODO: drop the NaNs, count each distinct value (np.unique can return
        # counts), and return the value with the highest count.
        raise NotImplementedError("TODO: implement SimpleImputer._mode")

    def fit(self, X: np.ndarray) -> SimpleImputer:
        X = np.asarray(X, dtype=float)
        if self.strategy == "mean":
            self.fill_values = np.nanmean(X, axis=0)
        elif self.strategy == "median":
            self.fill_values = np.nanmedian(X, axis=0)
        elif self.strategy == "most_frequent":
            # TODO: one fill value per column, computed with self._mode.
            raise NotImplementedError("TODO: compute the per-column modes in fit()")
        else:
            raise ValueError(f"Unknown strategy: {self.strategy!r}; choose one of {STRATEGIES}")
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.fill_values is None:
            raise ValueError("SimpleImputer is not fitted; call fit() first")
        X_filled = np.array(X, dtype=float, copy=True)
        for col in range(X_filled.shape[1]):
            missing = np.isnan(X_filled[:, col])
            X_filled[missing, col] = self.fill_values[col]
        return X_filled

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class ColumnwiseImputer:
    """Mean for continuous columns, mode for the listed categorical columns. Provided."""

    def __init__(self, categorical_cols: tuple[int, ...] = (2, 3)):
        self.categorical_cols = categorical_cols
        self.fill_values: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> ColumnwiseImputer:
        self.fill_values = SimpleImputer("mean").fit(X).fill_values.copy()
        modes = SimpleImputer("most_frequent").fit(X).fill_values
        cols = list(self.categorical_cols)
        self.fill_values[cols] = modes[cols]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.fill_values is None:
            raise ValueError("ColumnwiseImputer is not fitted; call fit() first")
        imputer = SimpleImputer()
        imputer.fill_values = self.fill_values
        return imputer.transform(X)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def make_mixed_data(
    n_samples: int = 400, missing_rate: float = 0.15, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two continuous and two categorical (codes 0/1/2) columns with NaNs. Provided."""
    rng = np.random.default_rng(random_state)
    continuous = rng.normal(size=(n_samples, 2))
    cat_a = rng.choice([0, 1, 2], size=n_samples, p=[0.6, 0.3, 0.1])
    cat_b = rng.choice([0, 1, 2], size=n_samples, p=[0.2, 0.7, 0.1])
    X_complete = np.column_stack([continuous, cat_a, cat_b]).astype(float)
    logits = 1.5 * continuous[:, 0] - continuous[:, 1] + 1.2 * (cat_a == 2) - 0.8 * (cat_b == 0)
    y = (logits + 0.3 * rng.normal(size=n_samples) > 0).astype(int)
    X_missing = X_complete.copy()
    X_missing[rng.random(X_missing.shape) < missing_rate] = np.nan
    return X_complete, X_missing, y


def imputation_report(
    X_complete: np.ndarray, X_missing: np.ndarray, categorical_cols: tuple[int, ...] = (2, 3)
) -> dict[str, dict[str, float]]:
    """Per strategy: share of filled categorical cells that are valid codes / exact. Provided."""
    cols = list(categorical_cols)
    valid_codes = np.unique(X_complete[:, cols])
    report: dict[str, dict[str, float]] = {}
    for strategy in STRATEGIES:
        filled = SimpleImputer(strategy).fit_transform(X_missing)
        mask = np.isnan(X_missing[:, cols])
        imputed = filled[:, cols][mask]
        truth = X_complete[:, cols][mask]
        report[strategy] = {
            "valid_category_rate": float(np.mean(np.isin(imputed, valid_codes))),
            "exact_match_rate": float(np.mean(imputed == truth)),
        }
    return report


def pipeline_accuracies(
    X_missing: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.25,
    n_iters: int = 500,
    random_state: int = 42,
) -> dict[str, float]:
    """Test accuracy of imputer -> scaler -> logistic regression.

    One entry per strategy applied to every column, plus ``'mixed'``: mean for
    the continuous columns and mode for the categorical ones.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X_missing, y, test_size=test_size, random_state=random_state
    )
    imputers = {s: SimpleImputer(s) for s in STRATEGIES}
    imputers["mixed"] = ColumnwiseImputer()
    scores = {}
    for name, imputer in imputers.items():
        pipe = Pipeline(
            [
                ("imputer", imputer),
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(learning_rate=0.5, n_iters=n_iters)),
            ]
        )
        pipe.fit(X_train, y_train)
        scores[name] = float(pipe.score(X_test, y_test))
    return scores


def main() -> None:
    X_complete, X_missing, y = make_mixed_data()
    print("Chapter 15, Exercise 1 (starter): mode imputation")
    try:
        imputer = SimpleImputer("most_frequent").fit(X_missing)
        print(f"Fill values (most_frequent): {imputer.fill_values}")
        print(imputation_report(X_complete, X_missing))
        print(pipeline_accuracies(X_missing, y))
    except NotImplementedError as exc:
        print(f"Not finished yet: {exc}")


if __name__ == "__main__":
    main()
