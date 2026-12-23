"""Solution for Chapter 8, Exercise 1: Zero Variance (Easy).

Fit Gaussian Naive Bayes without the small constant that is added to every variance, on
data where one class has the same value of a feature in every row. Look at what
``predict`` and ``predict_proba`` return, then put the constant back.

The chapter's class adds a fixed 1e-9. The maintained ``GaussianNB`` adds
``var_smoothing`` times the largest feature variance, as scikit-learn does, so
``var_smoothing=0`` is the way to remove it.

Run from the repository root:
    python topics/ch08_naive_bayes/exercises/ex01_zero_variance/solution.py
"""

from __future__ import annotations

import warnings

import numpy as np

from ml_from_scratch import GaussianNB


def make_zero_variance_data(
    constant_class: int = 0, n_per_class: int = 50, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Two well separated classes; feature 0 is exactly 5.0 in ``constant_class``."""
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], n_per_class)
    X = rng.standard_normal((2 * n_per_class, 2)) + np.where(y == 0, 0.0, 3.0)[:, None]
    X[y == constant_class, 0] = 5.0
    return X, y


def fit_and_predict(X: np.ndarray, y: np.ndarray, var_smoothing: float) -> dict:
    """Fit on (X, y), predict the same rows, and record the warnings NumPy raised."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = GaussianNB(var_smoothing=var_smoothing).fit(X, y)
        predictions, proba = model.predict(X), model.predict_proba(X)
    return {
        "model": model,
        "predictions": predictions,
        "proba": proba,
        "accuracy": float(np.mean(predictions == y)),
        "warnings": sorted({str(w.message) for w in caught}),
    }


def main() -> dict:
    results = {}
    for constant_class in (0, 1):
        X, y = make_zero_variance_data(constant_class)
        print(f"Feature 0 is always 5.0 in class {constant_class}")
        for name, smoothing in (("no epsilon", 0.0), ("epsilon back", 1e-9)):
            r = fit_and_predict(X, y, smoothing)
            results[constant_class, name] = r
            print(f"  {name}: variance {r['model'].var_[constant_class, 0]:.3g}")
            print(f"    predicted classes {np.unique(r['predictions'])}, "
                  f"accuracy {r['accuracy']:.2f}")  # fmt: skip
            print(f"    NaN probabilities: {np.isnan(r['proba']).sum()} of {r['proba'].size}")
            for message in r["warnings"]:
                print(f"    RuntimeWarning: {message}")
    print("\nWithout the epsilon, the score of the constant class is NaN for every row, and")
    print("np.argmax returns the position of the first NaN. So the model always predicts the")
    print("class with zero variance, whichever that is, and normalizing spreads the NaN over")
    print("the whole row of probabilities. Nothing stops the program, only a warning appears.")
    return results


if __name__ == "__main__":
    main()
