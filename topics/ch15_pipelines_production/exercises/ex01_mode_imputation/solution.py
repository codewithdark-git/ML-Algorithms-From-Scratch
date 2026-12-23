"""Solution for Chapter 15, Exercise 1: Mode Imputation.

Add a ``'most_frequent'`` strategy to the chapter's ``SimpleImputer``. It fills
the gaps in each column with that column's mode, which is the right choice for
categorical or discrete features: the mean of the codes {0, 1, 2} is usually a
value such as 0.7 that is not a category at all.

Run from the repository root::

    python topics/ch15_pipelines_production/exercises/ex01_mode_imputation/solution.py
"""

from __future__ import annotations

import numpy as np
from ml_from_scratch import LogisticRegression, Pipeline, StandardScaler, train_test_split

STRATEGIES = ("mean", "median", "most_frequent")


class SimpleImputer:
    """Fill missing values (NaN) column by column.

    Parameters
    ----------
    strategy : {'mean', 'median', 'most_frequent'}
        Statistic used to fill each column. ``'most_frequent'`` uses the mode;
        ties are broken by taking the smallest value (the same rule as
        scikit-learn).
    """

    def __init__(self, strategy: str = "mean"):
        self.strategy = strategy
        self.fill_values: np.ndarray | None = None

    @staticmethod
    def _mode(column: np.ndarray) -> float:
        """Most frequent non-NaN value of ``column`` (smallest value on ties)."""
        observed = column[~np.isnan(column)]
        if observed.size == 0:
            # Nothing to learn from; 0.0 matches the maintained src imputer.
            return 0.0
        values, counts = np.unique(observed, return_counts=True)
        # np.unique sorts the values, and argmax returns the first maximum,
        # so ties go to the smallest value.
        return float(values[np.argmax(counts)])

    def fit(self, X: np.ndarray) -> SimpleImputer:
        X = np.asarray(X, dtype=float)
        if self.strategy == "mean":
            self.fill_values = np.nanmean(X, axis=0)
        elif self.strategy == "median":
            self.fill_values = np.nanmedian(X, axis=0)
        elif self.strategy == "most_frequent":
            self.fill_values = np.array([self._mode(X[:, j]) for j in range(X.shape[1])])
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
    """Mean for continuous columns, mode for the listed categorical columns."""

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
    """Two continuous and two categorical columns, with values knocked out at random.

    The categorical columns take codes {0, 1, 2} with probabilities
    (0.6, 0.3, 0.1) and (0.2, 0.7, 0.1), so their modes are 0 and 1.

    Returns
    -------
    X_complete, X_missing, y
        The full data, the same data with NaNs, and a binary target that
        depends on both kinds of column.
    """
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
    """For each strategy, how well do the filled categorical cells match the truth?

    Returns, per strategy, the fraction of filled cells that hold a valid
    category code and the fraction that equal the value that was removed.
    """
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
    print("Chapter 15, Exercise 1: mode imputation")
    print(f"Data: {X_missing.shape}, missing per column: {np.isnan(X_missing).sum(axis=0)}")

    mode_imputer = SimpleImputer("most_frequent").fit(X_missing)
    mean_imputer = SimpleImputer("mean").fit(X_missing)
    print(f"Fill values (most_frequent): {np.round(mode_imputer.fill_values, 3)}")
    print(f"Fill values (mean):          {np.round(mean_imputer.fill_values, 3)}")

    print("\nCategorical columns 2 and 3, filled cells only:")
    for strategy, stats in imputation_report(X_complete, X_missing).items():
        print(
            f"  {strategy:<14} valid category: {stats['valid_category_rate']:.3f}   "
            f"equals removed value: {stats['exact_match_rate']:.3f}"
        )

    print("\nTest accuracy of imputer -> scaler -> logistic regression:")
    for strategy, acc in pipeline_accuracies(X_missing, y).items():
        print(f"  {strategy:<14} {acc:.4f}")
    print(
        "\nOnly the mode (and here, by luck, the median) keeps imputed categorical cells "
        "inside the set of real codes. On a continuous column every value is unique, so "
        "the 'mode' is just the smallest value seen: use mean or median there, which is "
        "what the 'mixed' imputer does."
    )


if __name__ == "__main__":
    main()
