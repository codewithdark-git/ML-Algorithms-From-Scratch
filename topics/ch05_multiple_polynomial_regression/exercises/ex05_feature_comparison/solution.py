"""Solution for Chapter 5, Exercise 5: Feature Comparison on Heart Data (Medium).

As in the chapter, the target is each patient's cholesterol level (``chol``).
Three models use age, then age and resting blood pressure (``trestbps``), then
those two and the maximum heart rate (``thalach``).

Training R^2 cannot fall when a feature is added, because least squares could
always give the new feature a weight of zero. To see whether a feature helps on
new patients we also cross-validate. The file repeats 302 patients to fill
1,025 rows, so the repeats are removed first; otherwise copies of a held-out
patient would sit in the training folds.
"""

from __future__ import annotations

import numpy as np

from ml_from_scratch import LinearRegression, StandardScaler, load_heart_disease, r2_score
from ml_from_scratch.datasets import HEART_FEATURES

FEATURE_SETS = (("age",), ("age", "trestbps"), ("age", "trestbps", "thalach"))


def load_table() -> np.ndarray:
    """The 13 feature columns of data/raw/heart.csv, in the order of ``HEART_FEATURES``."""
    X, _ = load_heart_disease()  # the disease label is not used in this exercise
    return X


def unique_patients() -> np.ndarray:
    """The 302 distinct rows (compared on every column, including the label)."""
    X, disease = load_heart_disease()
    return np.unique(np.column_stack((X, disease)), axis=0)[:, : X.shape[1]]


def select(table: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    """Pick columns by name."""
    return table[:, [HEART_FEATURES.index(name) for name in names]]


def training_fit(X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Return training R^2 and the coefficients on standardized features."""
    X_scaled = StandardScaler().fit_transform(X)
    model = LinearRegression(learning_rate=0.1, n_iters=1000).fit(X_scaled, y)
    return model.score(X_scaled, y), model.coef_


def cross_validated_r2(
    X: np.ndarray, y: np.ndarray, n_folds: int = 5, n_repeats: int = 20, random_state: int = 0
) -> float:
    """R^2 of held-out predictions, averaged over ``n_repeats`` random fold assignments."""
    rng = np.random.default_rng(random_state)
    scores = []
    for _ in range(n_repeats):
        fold = rng.permutation(len(y)) % n_folds
        held_out = np.empty(len(y))
        for k in range(n_folds):
            test = fold == k
            model = LinearRegression().fit_normal_equation(X[~test], y[~test])
            held_out[test] = model.predict(X[test])
        scores.append(r2_score(y, held_out))
    return float(np.mean(scores))


def main() -> list[dict]:
    table, patients = load_table(), unique_patients()
    chol, chol_unique = select(table, ("chol",)).ravel(), select(patients, ("chol",)).ravel()
    print(f"{len(table)} rows, {len(patients)} unique patients, target: cholesterol")
    print(f"{'features':>24} | {'train R^2':>9} | {'cross-validated R^2':>19}")

    rows = []
    for names in FEATURE_SETS:
        r2, coef = training_fit(select(table, names), chol)
        cv_r2 = cross_validated_r2(select(patients, names), chol_unique)
        rows.append({"features": names, "train_r2": r2, "coef": coef, "cv_r2": cv_r2})
        print(f"{', '.join(names):>24} | {r2:>9.4f} | {cv_r2:>19.4f}")

    last = rows[-1]
    weights = ", ".join(f"{n} {w:.1f}" for n, w in zip(last["features"], last["coef"]))
    strongest = last["features"][int(np.argmax(np.abs(last["coef"])))]
    best = max(rows, key=lambda row: row["cv_r2"])
    print(f"\nStandardized coefficients of the full model: {weights} (largest: {strongest})")
    print("Training R^2 rises with every feature, as it must, but only slightly.")
    print(f"On held-out patients the best model uses: {', '.join(best['features'])}.")
    print("More features do not always improve performance. All three models explain")
    print("very little of the variation in cholesterol.")
    return rows


if __name__ == "__main__":
    main()
